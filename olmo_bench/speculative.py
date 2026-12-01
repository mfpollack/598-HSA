import time
from contextlib import contextmanager, nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from olmo_bench.fast_decode import GraphDecoder, StaticKV

# Greedy speculative decoding (Leviathan et al. 2023).
# Each round the draft guesses gamma tokens, the target checks them all in one forward,
# and we keep the matching prefix plus the target's own next token.
# Batch > 1 runs in lockstep: one shared position, so every row keeps the shortest accepted prefix.
#
# Rollback just moves pos back. Slots past pos hold stale K/V but the masks hide them and
# the next round overwrites them. Sliding layers get a ring of window + gamma slots, so a
# verify block (gamma + 1 writes) never evicts a key that a query at or after pos still needs.


# APE levels for the draft, least to most optimized. band only changes sliding-window prefill,
# and OLMo 2 has no sliding layers, so it is left out.
DRAFT_LEVELS = {
    "eager": "static",
    "fused": "fused,static",
    "graph": "fused,static,graph",
    "full": "fused,static,graph,mask,slots,qkv,gateup,tunable,cudnn",
}


def draft_args(opts):
    return {"use_graph": "graph" in opts, "additive_mask": "mask" in opts, "cached_slots": "slots" in opts,
            "cudnn_attention": "cudnn" in opts, "tunable": "tunable" in opts}


def apply_draft_opts(draft, opts):
    # patches are permanent (and calling again is a no-op), so apply levels in increasing order
    if "qkv" in opts:
        from olmo_bench import merge
        merge.merge_qkv(draft)
    if "gateup" in opts:
        from olmo_bench import merge
        merge.merge_gateup(draft)
    if "fused" in opts:
        from olmo_bench import kernels
        kernels.enable_draft(draft)
        kernels.warmup(draft)


@contextmanager
def tunable_off():
    from torch.cuda import tunable
    was = tunable.is_enabled()
    tunable.enable(False)
    try:
        yield
    finally:
        tunable.enable(was)


class SpecDecoder(GraphDecoder):
    def rewind(self, length):
        # forget everything at positions >= length
        self.kv.pos.fill_(length)
        self.length = length


class DraftDecoder(SpecDecoder):
    # GraphDecoder for the OLMo 2 draft: no sliding layers, one plain causal mask, and argmax
    # over the target's vocab only (the draft embedding is padded past it)
    # TunableOp is process wide (the target always has it on); tunable=False keeps the draft's GEMMs off it
    def __init__(self, model, batch_size, max_len, vocab, use_graph=True, additive_mask=False,
                 cached_slots=False, cudnn_attention=False, tunable=True):
        super().__init__(model, batch_size, max_len, use_graph, additive_mask, cached_slots, cudnn_attention)
        self.vocab = vocab
        self.tunable = tunable
        # band_attention patches the sdpa function shared with OLMo 2 and reads this
        for layer in model.model.layers:
            layer.self_attn.sliding_window = None

    @torch.no_grad()
    def _step(self):
        mask = self.kv.step_masks(False)["full_attention"]
        cuda = self.token.device.type == "cuda"
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if self.cudnn_attention else nullcontext(), \
                tunable_off() if cuda and not self.tunable else nullcontext():
            logits = self.model(input_ids=self.token, position_ids=self.kv.pos.view(1, 1),
                                attention_mask=mask, past_key_values=self.kv, use_cache=True).logits
        self.token.copy_(logits[:, -1:, :self.vocab].argmax(-1))
        self.kv.pos.add_(1)


class Verifier(SpecDecoder):
    # target forward over the block [last token, d1..d_gamma] at positions pos..pos+gamma.
    # out[i] is the target's greedy token after block[:i+1]. Does not move pos.
    # Uses the default sdpa backend even if cudnn_attention is set (that only affects _step).
    def __init__(self, model, max_len, gamma, batch_size=1, **kwargs):
        super().__init__(model, batch_size, max_len, **kwargs)
        param = next(model.parameters())
        flags = self.kv.additive_mask, self.kv.cached_slots
        self.kv = None  # free the plain cache first (b8 / 4096 would not fit twice)
        self.kv = StaticKV(model.config, batch_size, self.max_len, param.device, param.dtype, *flags, extra_slots=gamma)
        self.k = gamma + 1
        self.window = getattr(model.config, "sliding_window", None)
        self.offsets = torch.arange(self.k, device=param.device)
        self.ar = {n: torch.arange(n, device=param.device) for n in set(self.kv.sizes)}
        self.block = torch.zeros(batch_size, self.k, dtype=torch.long, device=param.device)
        self.out = torch.zeros(batch_size, self.k, dtype=torch.long, device=param.device)
        self.graph = None

    def block_masks(self, q):
        self.kv.slots = {n: q % n for n in set(self.kv.sizes)}
        masks = {}
        for t in set(self.kv.layer_types):
            n = self.kv.sizes[self.kv.layer_types.index(t)]
            s = self.ar[n]
            if t == "sliding_attention":
                # slot s holds the newest position <= q with that slot, which is d steps before q.
                # d > q means nothing was ever written there.
                d = (q[:, None] - s) % n
                visible = (d < self.window) & (d <= q[:, None])
            else:
                visible = s <= q[:, None]
            if self.kv.additive_mask:
                visible = torch.where(visible, self.kv.zero, self.kv.ninf)
            masks[t] = visible.view(1, 1, self.k, n)
        return masks

    @torch.no_grad()
    def _verify(self):
        q = self.kv.pos + self.offsets
        logits = self.model(input_ids=self.block, position_ids=q.view(1, -1), attention_mask=self.block_masks(q),
                            past_key_values=self.kv, use_cache=True).logits
        self.out.copy_(logits.argmax(-1))

    def capture(self):
        # warmup and capture only write slots at pos..pos+gamma, which the next real verify rewrites
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._verify()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._verify()

    def verify(self):
        assert self.length + self.k <= self.max_len, "static cache is full"
        if self.use_graph:
            if self.graph is None:
                self.capture()
            self.graph.replay()
        else:
            self._verify()
        return self.out


def speculative_decode(target, draft, token, max_new_tokens, propose=None, stats=None):
    # target and draft are prefilled and token (B, 1) is the target's first new token.
    # propose(new, gamma), if given, returns host guesses per row that replace the draft's; draft may then
    # be None (prompt lookup), or still run so its cost is paid (oracle).
    # Returns the new tokens per row (host ints, token included) and the accepted count per round.
    # stats, if a dict, gets per-row accepted counts, catch-up steps and host sync times.
    gamma = target.k - 1
    new = [[t] for t in token[:, 0].tolist()]
    accepted, row_accepted = [], []
    catchups, wait_s, idle_s = 0, 0.0, 0.0
    while len(new[0]) < max_new_tokens:
        start = target.length
        guess = None if propose is None else torch.tensor(propose(new, gamma), device=token.device)
        target.block[:, :1].copy_(token)
        if draft is not None:
            dstart = draft.length
            d = token
            for i in range(1, gamma + 1):
                d = draft.step(d)
                target.block[:, i:i + 1].copy_(d)
        if guess is not None:
            target.block[:, 1:].copy_(guess)
        out = target.verify()
        t0 = time.perf_counter()
        rows = torch.cat([target.block[:, 1:], out], 1).tolist()  # the one host sync per round
        t1 = time.perf_counter()
        each = []
        for r in rows:
            a = 0
            while a < gamma and r[a] == r[gamma + a]:
                a += 1
            each.append(a)
        a = min(each)
        for n, r in zip(new, rows):
            n += r[:a] + [r[gamma + a]]
        accepted.append(a)
        row_accepted.append(each)
        wait_s += t1 - t0
        # host time after the sync before the next GPU work is queued
        idle_s += time.perf_counter() - t1
        if draft is not None:
            if a == gamma:
                # the draft never saw its last guess
                draft.step(d)
                catchups += 1
            draft.rewind(dstart + a + 1)
        target.rewind(start + a + 1)
        token = out[:, a:a + 1].clone()
    if stats is not None:
        stats.update(row_accepted=row_accepted, catchups=catchups, sync_wait_s=wait_s, host_idle_s=idle_s)
    return [n[:max_new_tokens] for n in new], accepted


def speculative_generate(target, draft, input_ids, max_new_tokens, draft_ctx=None):
    # prompt + new tokens like greedy_generate, plus the accepted count per round.
    # draft_ctx: the draft only sees the last draft_ctx prompt tokens (OLMo 2 has 4096 positions)
    token = target.prefill(input_ids)
    draft.prefill(input_ids[:, -draft_ctx:] if draft_ctx else input_ids)
    new, accepted = speculative_decode(target, draft, token, max_new_tokens)
    return torch.cat([input_ids, torch.tensor(new, device=input_ids.device)], 1), accepted
