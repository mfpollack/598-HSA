import torch

# Speculative sampling (Leviathan et al. 2023, Chen et al. 2023), batch 1.
# The draft samples x ~ q at temperature T. The target accepts x with probability min(1, p(x) / q(x));
# on a reject the next token comes from normalize(max(0, p - q)), and if all guesses are accepted the
# bonus token comes from p. The output then has exactly the target's sampling distribution.
# The logits come from lm_head forward hooks registered before any graph capture, so replays fill them.


def rows_logits_hook(model, rows, vocab):
    # (1, rows, vocab) buffer with the logits of every lm_head call with `rows` rows (a verify block)
    p = model.lm_head.weight
    buf = torch.zeros(1, rows, vocab, device=p.device, dtype=p.dtype)

    def hook(_, __, out):
        if out.shape[1] == rows:
            buf.copy_(out[:, :, :vocab])
    return buf, model.lm_head.register_forward_hook(hook)


def probs(logits, temperature):
    return (logits.float() / temperature).softmax(-1)


def sample(weights, gen):
    # one token per row, proportional to the (unnormalized, non-negative) weights. Exponential race,
    # so no normalizing and no host sync.
    noise = torch.empty_like(weights).exponential_(generator=gen)
    return (weights / noise).argmax(-1)


def accept_round(p, q, x, gen):
    # p (m + 1, V) target probs after each block prefix, q (m, V) draft probs, x (m,) the draft's guesses.
    # Returns the accepted count (0-dim tensor) and a candidate next token for every count (m + 1,):
    # a residual sample after a reject at i, or a sample of p[m] if all m were accepted.
    m = x.shape[0]
    px = p[:m].gather(1, x[:, None])[:, 0]
    qx = q.gather(1, x[:, None])[:, 0]
    u = torch.rand(m, generator=gen, device=p.device)
    ok = u * qx < px
    a = ok.long().cumprod(0).sum()
    resid = torch.cat([(p[:m] - q).clamp_min(0), p[m:]])
    return a, sample(resid, gen)


def speculative_sample(target, draft, token, max_new_tokens, temperature, gen, p_logits, q_logits,
                       threshold=None, stats=None):
    # target: prefilled Verifier with gamma = target.k - 1 (gamma max when adaptive), p_logits its block hook.
    # draft: prefilled DraftDecoder, q_logits its 1-row hook. token (1, 1) is the first new token (already
    # sampled from the target). threshold: keep guessing while the draft's top-1 prob (at T) is >= threshold.
    # Returns the new tokens (host ints, token included) and the accepted count per round.
    gamma = target.k - 1
    new = [token.item()]
    accepted, sizes = [], []
    catchups = steps = 0
    while len(new) < max_new_tokens:
        start, dstart = target.length, draft.length
        target.block[:, :1].copy_(token)
        d, qs = token, []
        while len(qs) < gamma:
            draft.step(d)
            q = probs(q_logits[0], temperature)
            d = sample(q, gen).view(1, 1)
            qs.append(q)
            target.block[:, len(qs):len(qs) + 1].copy_(d)
            if threshold is not None and len(qs) < gamma and q.max().item() < threshold:
                break
        m = len(qs)
        target.verify()
        p = probs(p_logits[0, :m + 1], temperature)
        x = target.block[0, 1:m + 1]
        a, nxt = accept_round(p, torch.stack(qs), x, gen)
        host = torch.cat([a.view(1), x, nxt]).tolist()  # the host sync of the round
        a = host[0]
        new += host[1:1 + a] + [host[1 + m + a]]
        accepted.append(a)
        sizes.append(m)
        steps += m
        if a == m:
            # the draft never saw its last guess
            draft.step(d)
            catchups += 1
            steps += 1
        draft.rewind(dstart + a + 1)
        target.rewind(start + a + 1)
        token = nxt[a:a + 1].view(1, 1)
    if stats is not None:
        stats.update(sizes=sizes, catchups=catchups, draft_steps=steps)
    return new[:max_new_tokens], accepted


def sample_decode(dec, logits, token, max_new_tokens, temperature, gen):
    # plain sampling with a GraphDecoder whose lm_head fills `logits` (1, vocab); token is the first new token
    out = [token]
    for _ in range(max_new_tokens - 1):
        dec.step(token)
        token = sample(probs(logits, temperature), gen).view(1, 1)
        out.append(token)
    return torch.cat(out, 1)[0].tolist()
