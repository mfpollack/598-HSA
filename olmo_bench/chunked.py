import math
import time

import torch
import torch.nn.functional as F
from transformers.models.olmo3 import modeling_olmo3 as olmo3

from olmo_bench.fast_decode import GraphDecoder

# Chunked prefill into StaticKV (Sarathi-Serve style) plus a "hybrid" forward that runs one
# prefill chunk and one decode step of another batch of requests as a single model call.


class ChunkKV:
    # past_key_values for one prefill chunk covering positions [start, start + n) of a StaticKV
    def __init__(self, kv, start, n):
        self.kv, self.start, self.n = kv, start, n

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        kv, s, n = self.kv, self.start, self.n
        size = kv.sizes[layer_idx]
        keys, values = kv.keys[layer_idx], kv.values[layer_idx]
        if s + n <= size:
            keys[:, :, s:s + n] = key_states
            values[:, :, s:s + n] = value_states
            return keys[:, :, :s + n], values[:, :, :s + n]
        # Sliding ring wraps: attend to [old ring | chunk] before writing, since the chunk would
        # overwrite keys that its own first queries still need.
        out = torch.cat([keys, key_states], 2), torch.cat([values, value_states], 2)
        keep = min(n, size)
        idx = torch.arange(s + n - keep, s + n, device=keys.device) % size
        keys.index_copy_(2, idx, key_states[:, :, n - keep:])
        values.index_copy_(2, idx, value_states[:, :, n - keep:])
        return out

    def masks(self, window, dtype):
        # additive masks matching the keys update() returns, per layer type
        s, n = self.start, self.n
        p = torch.arange(s, s + n, device=self.kv.pos.device)[:, None]
        masks = {}
        for t, size in zip(self.kv.layer_types, self.kv.sizes):
            if t in masks:
                continue
            if s + n <= size:
                kp = torch.arange(s + n, device=p.device)
            else:
                # ring slot j holds the newest position before s that is j mod size (< 0: never written)
                j = torch.arange(size, device=p.device)
                kp = torch.cat([s - 1 - (s - 1 - j) % size, p[:, 0]])
            ok = (kp >= 0) & (kp <= p)
            if t == "sliding_attention":
                ok &= kp > p - window
            masks[t] = torch.zeros(ok.shape, dtype=dtype, device=p.device).masked_fill_(~ok, float("-inf"))[None, None]
        return masks


class HybridKV:
    # first n rows are the prefill chunk, the rest are one decode token per row of dec_kv's batch.
    # update() and the masks hand pairs to attention(), which splits the query the same way.
    def __init__(self, chunk, dec_kv):
        self.chunk, self.dec_kv = chunk, dec_kv

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        n = self.chunk.n
        ck, cv = self.chunk.update(key_states[:, :, :n], value_states[:, :, :n], layer_idx)
        dk, dv = self.dec_kv.update(key_states[:, :, n:].transpose(0, 2), value_states[:, :, n:].transpose(0, 2),
                                    layer_idx)
        return (ck, dk), (cv, dv)


def _wrap(orig):
    # MHA only (OLMo 3 7B has as many kv heads as query heads)
    def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if not isinstance(key, tuple):
            return orig(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
        (ck, dk), (cv, dv), (cmask, dmask) = key, value, attention_mask
        n = query.shape[2] - dk.shape[0]
        out = F.scaled_dot_product_attention(query[:, :, :n], ck, cv, attn_mask=cmask, scale=scaling)
        dec = F.scaled_dot_product_attention(query[:, :, n:].transpose(0, 2), dk, dv, attn_mask=dmask, scale=scaling)
        return torch.cat([out, dec.transpose(0, 2)], 2).transpose(1, 2).contiguous(), None
    return attention


_saved = None  # (impl, local override it replaced, or None)


def enable(model):
    # wraps whatever sdpa function is registered, band attention included
    global _saved
    assert _saved is None, "hybrid attention is already enabled"
    impl = model.config._attn_implementation
    assert impl == "sdpa", impl
    fns = olmo3.ALL_ATTENTION_FUNCTIONS
    _saved = (impl, fns._local_mapping.get(impl))
    fns[impl] = _wrap(fns.get_interface(impl, olmo3.eager_attention_forward))


def disable(model=None):
    global _saved
    if _saved is None:
        return
    impl, saved = _saved
    fns = olmo3.ALL_ATTENTION_FUNCTIONS
    if saved is None:
        del fns[impl]
    else:
        fns[impl] = saved
    _saved = None


def enabled():
    return _saved is not None


class ChunkedDecoder(GraphDecoder):
    # GraphDecoder whose prompt can also be prefilled chunk by chunk (begin, then prefill_chunk
    # or hybrid_chunk until one of them returns the first token)
    def begin(self, input_ids, chunk):
        assert input_ids.shape[0] == self.batch_size and input_ids.shape[1] < self.max_len
        self.prompt, self.chunk, self.done = input_ids, chunk, 0

    def _next(self):
        start = self.done
        n = min(self.chunk, self.prompt.shape[1] - start)
        self.done += n
        return ChunkKV(self.kv, start, n), self.prompt[:, start:start + n], torch.arange(start, start + n,
                                                                                        device=self.prompt.device)

    def _finish(self, logits):
        length = self.prompt.shape[1]
        self.kv.pos.fill_(length)
        self.length = length
        self.sliding_full = length >= self.sliding_size
        self.token.copy_(logits[:, -1:].argmax(-1))
        self.prompt = None
        return self.token.clone()

    @torch.no_grad()
    def prefill_chunk(self):
        view, ids, pos = self._next()
        masks = view.masks(self.model.config.sliding_window, self.kv.keys[0].dtype)
        logits = self.model(input_ids=ids, position_ids=pos.view(1, -1), attention_mask=masks,
                            past_key_values=view, use_cache=True, logits_to_keep=1).logits
        return self._finish(logits) if self.done == self.prompt.shape[1] else None

    def chunked_prefill(self, input_ids, chunk):
        self.begin(input_ids, chunk)
        token = None
        while token is None:
            token = self.prefill_chunk()
        return token

    @torch.no_grad()
    def hybrid_chunk(self, dec):
        # next chunk of this (batch 1) prompt + one decode step of every row of dec, in one forward.
        # Returns dec's new tokens and this request's first token (None until the last chunk).
        assert enabled(), "call chunked.enable(model) first"
        assert self.batch_size == 1 and dec.length < dec.max_len
        b = dec.batch_size
        view, ids, pos = self._next()
        cmasks = view.masks(self.model.config.sliding_window, self.kv.keys[0].dtype)
        dmasks = dec.kv.step_masks(dec.sliding_full)
        masks = {t: (cmasks[t], dmasks[t]) for t in cmasks}
        logits = self.model(input_ids=torch.cat([ids, dec.token.view(1, b)], 1),
                            position_ids=torch.cat([pos, dec.kv.pos.expand(b)]).view(1, -1),
                            attention_mask=masks, past_key_values=HybridKV(view, dec.kv), use_cache=True,
                            logits_to_keep=b + 1).logits
        dec.token.copy_(logits[0, 1:].argmax(-1).view(b, 1))
        dec.kv.pos.add_(1)
        dec.length += 1
        first = self._finish(logits[:, :1]) if self.done == self.prompt.shape[1] else None
        return dec.token.clone(), first


# Scheduling experiment: dec is decoding when a new prompt arrives; plan() says what runs from then on.
#   mono:       whole prompt prefilled at once, decoders stall for all of it
#   interleave: one prefill chunk, one decode step, repeat (time slicing)
#   hybrid:     chunk and decode step in the same forward (Sarathi's stall-free batch)
# Every mode does the same work: the full prefill plus `steps` decode steps.

def plan(prompt_len, chunk, steps, mode):
    if mode == "mono":
        return ["prefill"] + ["step"] * steps
    n = -(-prompt_len // chunk)
    assert steps >= n, "need a decode step for every chunk"
    events = ["chunk", "step"] * n if mode == "interleave" else ["hybrid"] * n
    return events + ["step"] * (steps - n)


def run_plan(events, new, dec, prompt, chunk, clock=time.perf_counter):
    # clock() must wait for the GPU. Gaps are the decoders' time between tokens, the first one
    # measured from arrival (assumed to be right after a decode step finished).
    if chunk:
        new.begin(prompt, chunk)
    token = dec.token.clone()
    tokens, gaps, ttft, first = [], [], None, None
    t0 = last = clock()
    for e in events:
        got = None
        if e == "prefill":
            got = new.prefill(prompt)
        elif e == "chunk":
            got = new.prefill_chunk()
        elif e == "hybrid":
            token, got = new.hybrid_chunk(dec)
        else:
            token = dec.step(token)
        t = clock()
        if e in ("step", "hybrid"):
            gaps.append(t - last)
            last = t
            tokens.append(token)
        if got is not None:
            ttft, first = t - t0, got
    return {"ttft": ttft, "gaps": gaps, "total": last - t0, "first": first, "tokens": torch.cat(tokens, 1)}


def percentile(values, q):
    # nearest rank
    values = sorted(values)
    return values[max(math.ceil(q / 100 * len(values)) - 1, 0)]
