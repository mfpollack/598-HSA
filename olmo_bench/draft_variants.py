import copy

import torch
from torch import nn

from olmo_bench.speculative import SpecDecoder

# Drafts made from existing models without retraining:
#   first_layers(draft_1b, n)  the OLMo 2 1B cut to its first n layers (truncated draft)
#   first_layers(target, k)    the target's own first k layers (self-speculation, LayerSkip style)
# Both keep the final norm and lm_head, and share every weight with the full model (no copy).


def _shallow(module):
    # new module object with its own child dict, so swapping a child doesn't touch the original
    new = copy.copy(module)
    new._modules = dict(module._modules)
    return new


def first_layers(model, n):
    assert 0 < n <= len(model.model.layers)
    cfg = copy.deepcopy(model.config)
    cfg.num_hidden_layers = n
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:n]
    inner = _shallow(model.model)
    inner._modules["layers"] = nn.ModuleList(model.model.layers[:n])
    inner.config = cfg
    outer = _shallow(model)
    outer._modules["model"] = inner
    outer.config = cfg
    return outer


class SelfDraft(SpecDecoder):
    # GraphDecoder over the target's first k layers. It keeps its own small cache instead of sharing
    # the verifier's: the verifier would have to skip rewriting those k layers, which needs changes there.
    # Sliding layers are a ring of `sliding_window` slots and rewinding a wrapped ring would lose keys,
    # so the whole decode has to fit in the window (4096 for OLMo 3; our prompts + 128 stay below 1500).
    def __init__(self, model, batch_size, max_len, **kwargs):
        super().__init__(model, batch_size, max_len, **kwargs)
        window = getattr(model.config, "sliding_window", None)
        assert window is None or "sliding_attention" not in self.kv.layer_types or self.max_len <= window, \
            "self draft needs max_len <= sliding_window"


def bytes_per_step(model, ctx, batch=1):
    # estimated bytes read by one decode step: layer weights, K/V cache at ctx, lm_head, other
    # (embedding row, final norm, logits write). Assumes every weight is read once per step.
    cfg = model.config
    elt = next(model.parameters()).element_size()
    layers = sum(p.numel() for p in model.model.layers.parameters()) * elt
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    seen = sum(min(ctx, cfg.sliding_window) if t == "sliding_attention" else ctx for t in types)
    kv = 2 * batch * seen * cfg.num_key_value_heads * head_dim * elt
    head = model.lm_head.weight.numel() * elt
    other = (batch * cfg.hidden_size + model.model.norm.weight.numel()
             + batch * model.lm_head.weight.shape[0]) * elt
    return {"layers": layers, "kv": kv, "lm_head": head, "other": other, "total": layers + kv + head + other}


def last_logits_hook(model, batch, vocab):
    # buffer with the last-row logits of every 1-row lm_head call (decode steps, prefill with
    # logits_to_keep=1). Register before graph capture so replays fill it too.
    p = model.lm_head.weight
    buf = torch.zeros(batch, vocab, device=p.device, dtype=p.dtype)

    def hook(_, __, out):
        if out.shape[1] == 1:
            buf.copy_(out[:, -1, :vocab])
    return buf, model.lm_head.register_forward_hook(hook)


def top1_prob_hook(model, batch, vocab):
    # the draft's top-1 probability (over the target vocab) of each 1-row step
    prob = torch.zeros(batch, device=model.lm_head.weight.device)

    def hook(_, __, out):
        if out.shape[1] == 1:
            prob.copy_(out[:, -1, :vocab].float().softmax(-1).amax(-1))
    return prob, model.lm_head.register_forward_hook(hook)


@torch.no_grad()
def sample_continuation(dec, logits, ids, n, temperature, gen):
    # n tokens sampled at temperature from a GraphDecoder whose lm_head fills `logits`
    dec.prefill(ids)
    out = []
    for i in range(n):
        p = (logits.float() / temperature).softmax(-1)
        t = torch.multinomial(p, 1, generator=gen)
        out.append(t)
        if i < n - 1:
            dec.step(t)
    return torch.cat(out, 1)


class AdaptiveProposer:
    # propose hook for speculative_decode with draft=None (batch 1). The draft keeps guessing while its
    # top-1 prob is at least `threshold`, up to gamma guesses; the rest of the block is padded with `pad`.
    # The draft catches up by itself: it rewinds to the longest prefix of `new` it has already seen and
    # feeds the rest. Each guess needs a host sync to read the prob.
    def __init__(self, dec, prob, prompt_len, threshold, pad):
        self.dec, self.prob, self.prompt_len = dec, prob, prompt_len
        self.threshold, self.pad = threshold, pad
        self.fed = []  # tokens after the prompt that the draft cache holds
        self.steps = self.catchups = 0
        self.sizes = []

    def __call__(self, new, gamma):
        new = new[0]
        k = 0
        while k < len(self.fed) and k < len(new) - 1 and self.fed[k] == new[k]:
            k += 1
        self.dec.rewind(self.prompt_len + k)
        self.fed = self.fed[:k]
        device = self.dec.token.device
        for t in new[k:]:
            d = self.dec.step(torch.tensor([[t]], device=device))
            self.fed.append(t)
        self.catchups += len(new) - k - 1
        self.steps += len(new) - k
        guesses = [d.item()]
        while len(guesses) < gamma and self.prob.item() >= self.threshold:
            d = self.dec.step(d)
            self.fed.append(guesses[-1])
            self.steps += 1
            guesses.append(d.item())
        self.sizes.append(len(guesses))
        return [guesses + [self.pad] * (gamma - len(guesses))]
