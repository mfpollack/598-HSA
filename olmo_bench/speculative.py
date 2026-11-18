import torch

from olmo_bench.fast_decode import GraphDecoder, StaticKV

# Greedy speculative decoding (Leviathan et al. 2023), batch 1 only.
# Each round the draft guesses gamma tokens, the target checks them all in one forward,
# and we keep the matching prefix plus the target's own next token.
#
# Rollback just moves pos back. Slots past pos hold stale K/V but the masks hide them and
# the next round overwrites them. Sliding layers get a ring of window + gamma slots, so a
# verify block (gamma + 1 writes) never evicts a key that a query at or after pos still needs.


class SpecDecoder(GraphDecoder):
    def rewind(self, length):
        # forget everything at positions >= length
        self.kv.pos.fill_(length)
        self.length = length


class DraftDecoder(SpecDecoder):
    # GraphDecoder for the OLMo 2 draft: no sliding layers, one plain causal mask, and argmax
    # over the target's vocab only (the draft embedding is padded past it)
    def __init__(self, model, batch_size, max_len, vocab, use_graph=True, additive_mask=False):
        super().__init__(model, batch_size, max_len, use_graph, additive_mask)
        self.vocab = vocab
        # band_attention patches the sdpa function shared with OLMo 2 and reads this
        for layer in model.model.layers:
            layer.self_attn.sliding_window = None

    @torch.no_grad()
    def _step(self):
        mask = self.kv.step_masks(False)["full_attention"]
        logits = self.model(input_ids=self.token, position_ids=self.kv.pos.view(1, 1),
                            attention_mask=mask, past_key_values=self.kv, use_cache=True).logits
        self.token.copy_(logits[:, -1:, :self.vocab].argmax(-1))
        self.kv.pos.add_(1)


class Verifier(SpecDecoder):
    # target forward over the block [last token, d1..d_gamma] at positions pos..pos+gamma.
    # out[i] is the target's greedy token after block[:i+1]. Does not move pos.
    # Uses the default sdpa backend even if cudnn_attention is set (that only affects _step).
    def __init__(self, model, max_len, gamma, **kwargs):
        super().__init__(model, 1, max_len, **kwargs)
        param = next(model.parameters())
        self.kv = StaticKV(model.config, 1, self.max_len, param.device, param.dtype, self.kv.additive_mask,
                           self.kv.cached_slots, extra_slots=gamma)
        self.k = gamma + 1
        self.window = getattr(model.config, "sliding_window", None)
        self.offsets = torch.arange(self.k, device=param.device)
        self.ar = {n: torch.arange(n, device=param.device) for n in set(self.kv.sizes)}
        self.block = torch.zeros(1, self.k, dtype=torch.long, device=param.device)
        self.out = torch.zeros(1, self.k, dtype=torch.long, device=param.device)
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


def speculative_decode(target, draft, token, max_new_tokens):
    # target and draft are prefilled with the same prompt and token is the target's first new token.
    # Returns the new tokens (host ints, token included) and the accepted draft count per round.
    gamma = target.k - 1
    new = [token[0, 0].item()]
    accepted = []
    while len(new) < max_new_tokens:
        start = target.length
        target.block[:, :1].copy_(token)
        d = token
        for i in range(1, gamma + 1):
            d = draft.step(d)
            target.block[:, i:i + 1].copy_(d)
        out = target.verify()
        both = torch.cat([target.block[:, 1:], out], 1)[0].tolist()  # the one host sync per round
        guesses, preds = both[:gamma], both[gamma:]
        a = 0
        while a < gamma and guesses[a] == preds[a]:
            a += 1
        new += guesses[:a] + [preds[a]]
        accepted.append(a)
        if a == gamma:
            # the draft never saw its last guess
            draft.step(d)
        draft.rewind(start + a + 1)
        target.rewind(start + a + 1)
        token = out[:, a:a + 1].clone()
    return new[:max_new_tokens], accepted


def speculative_generate(target, draft, input_ids, max_new_tokens):
    # prompt + new tokens like greedy_generate, plus the accepted count per round
    assert input_ids.shape[0] == 1, "batch 1 only"
    token = target.prefill(input_ids)
    draft.prefill(input_ids)
    new, accepted = speculative_decode(target, draft, token, max_new_tokens)
    return torch.cat([input_ids, torch.tensor([new], device=input_ids.device)], 1), accepted
