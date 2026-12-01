import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, decode_run, decoder_args, make_runner, parse_opts, setup_runner, sync
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import (DRAFT_LEVELS, DraftDecoder, Verifier, apply_draft_opts, draft_args,
                                    speculative_decode)
from olmo_bench.workload import LONG_TEXT_FILE, TEXT_FILE, make_input_ids
from spec_accept import load_prompts, ngram_proposal

# Greedy speculative decoding with the graphed OLMo 2 1B draft vs plain decode, b1, 512 prompt, 128 new
DRAFT_ID = "allenai/OLMo-2-0425-1B"
APE_OPTS = "fused,static,graph,mask,slots,qkv,gateup,band,tunable,cudnn"
PROMPT, NEW = 512, 128


def timed(device, fn, n):
    sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    sync(device)
    return (time.perf_counter() - t0) / n


def agreement(ref, new):
    same = [a == b for a, b in zip(ref, new)]
    first = same.index(False) if False in same else None
    return {"tokens_match": sum(same) / len(same), "first_divergence": first}


def energy_meter(device, on):
    if not on:
        return None
    import energy
    return energy.Nvml(device)


def repeat(device, meter, run, warmup, repeats):
    # returns the per-run results and J per new token over the timed runs (prefill included,
    # like energy.py's decode configs)
    for _ in range(warmup):
        run()
    sync(device)
    e0 = meter.energy_j() if meter else None
    out = [run() for _ in range(repeats)]
    sync(device)
    j = (meter.energy_j() - e0) / (repeats * NEW) if meter else None
    return out, j


def workloads(args, tok, device, batch):
    # (id, domain, ids) with ids (batch, len). Lockstep batches of prompts are cut to the shortest one
    # (keeping the end), since the rows share one position.
    if not args.prompts:
        text = TEXT_FILE if args.prompt <= 512 else LONG_TEXT_FILE
        return [(f"text_{args.prompt}", "text", make_input_ids(tok, batch, args.prompt, device, text))]
    rows = load_prompts(args.prompts, args.per_domain, args.prompt_offset)
    if args.prompt_ids:
        keep = args.prompt_ids.split(",")
        rows = [r for r in rows if r["id"] in keep]
    ids = [tok(r["prompt"], return_tensors="pt")["input_ids"][0] for r in rows]
    out = []
    for i in range(0, len(rows) - batch + 1, batch):
        group = ids[i:i + batch]
        n = min(len(x) for x in group)
        out.append(("+".join(r["id"] for r in rows[i:i + batch]), rows[i]["domain"],
                    torch.stack([x[-n:] for x in group]).to(device)))
    return out


def lookup_proposer(prompt):
    # prompt lookup: copy what followed the last earlier match of the recent 3/2-gram, padded with 0
    def propose(new, gamma):
        out = []
        for p, n in zip(prompt, new):
            g = ngram_proposal(p + n, gamma)
            out.append(g + [0] * (gamma - len(g)))
        return out
    return propose


def oracle_proposer(truth, alpha, vocab, seed):
    # the true greedy continuation, each guess made wrong with probability 1 - alpha
    rng = random.Random(seed)

    def propose(new, gamma):
        out = []
        for t, n in zip(truth, new):
            g = (t[len(n):len(n) + gamma] + [0] * gamma)[:gamma]
            out.append([x if rng.random() < alpha else (x + 1) % vocab for x in g])
        return out
    return propose


def top2_hook(model):
    # top-2 logits of the last lm_head call, by row count. Registered before any capture so graphs fill it too.
    bufs = {}

    def hook(_, __, out):
        v, i = out.topk(2, -1)
        if out.shape[1] not in bufs:
            bufs[out.shape[1]] = torch.empty_like(v), torch.empty_like(i)
        bufs[out.shape[1]][0].copy_(v)
        bufs[out.shape[1]][1].copy_(i)
    model.lm_head.register_forward_hook(hook)
    return bufs


def read_top2(bufs, n):
    # (top-1 logit, top-2 logit, top-1 token, top-2 token) per position, batch row 0
    v, i = bufs[n]
    return [(*a, *b) for a, b in zip(v[0].float().tolist(), i[0].tolist())]


def verify_top2(calls, prompt_len, n):
    # out[i] of a verify started at length s predicts new token s - prompt_len + 1 + i. Later rounds
    # overwrite the guesses that were rejected.
    out = [None] * n
    for s, top in calls:
        for i, t in enumerate(top):
            if s - prompt_len + 1 + i < n:
                out[s - prompt_len + 1 + i] = t
    return out


def near_tie(ref, new, plain, verify):
    # top-1 minus top-2 logit at each position from the plain step and from the verify, and what
    # happened at the first divergence
    gap = [[None if t is None else t[0] - t[1] for t in ts] for ts in (plain, verify)]
    first = agreement(ref, new)["first_divergence"]
    out = {"plain_gap": gap[0], "verify_gap": gap[1], "first_divergence": first}
    if first is None or plain[first] is None or verify[first] is None:
        return out
    p, v = plain[first], verify[first]
    before = [abs(a[0] - b[0]) for a, b in zip(plain[1:first], verify[1:first]) if a and b]
    earlier = [g for g in gap[0][1:first] if g is not None]
    return out | {"plain_top2": p, "verify_top2": v, "plain_token": ref[first], "spec_token": new[first],
                  "plain_div_gap": gap[0][first], "verify_div_gap": gap[1][first],
                  "top1_differs": p[2] != v[2], "swapped": p[2] == v[3] and p[3] == v[2],
                  # share of earlier positions with a plain gap at least this small
                  "plain_gap_rank": sum(g <= gap[0][first] for g in earlier) / len(earlier) if earlier else None,
                  "median_top1_shift": statistics.median(before) if before else None}


def joules(meter):
    return meter.energy_j() if meter else 0.0


def median_j(runs, key, per=1):
    # None without an energy meter
    return statistics.median(r[key] for r, _ in runs) / per if runs[0][0]["metered"] else None


def phases(device, meter, prefill, decode):
    # times and energies of the prefill and the decode separately
    sync(device)
    e0, t0 = joules(meter), time.perf_counter()
    token = prefill()
    sync(device)
    e1, t1 = joules(meter), time.perf_counter()
    out = decode(token)
    sync(device)
    e2, t2 = joules(meter), time.perf_counter()
    return {"prefill_s": t1 - t0, "decode_s": t2 - t1, "prefill_j": e1 - e0, "decode_j": e2 - e1,
            "metered": meter is not None}, out


def sweep(args, target, draft, tok, device, opts, meter):
    # levels outside batches: draft patches only ever go up
    new_tokens = args.new
    steps = new_tokens - 1
    gammas = [int(g) for g in args.gammas.split(",")]
    batches = [int(b) for b in args.batch.split(",")]
    vocab = target.config.vocab_size
    dargs = decoder_args(opts)
    loads = {b: workloads(args, tok, device, b) for b in batches}
    longest = {b: max(ids.shape[1] for _, _, ids in loads[b]) for b in batches}
    if args.draft_kind == "lookup":
        levels = [None]
    else:
        levels = sorted(args.draft_level.split(","), key=list(DRAFT_LEVELS).index)
        cap = args.draft_ctx or draft.config.max_position_embeddings - new_tokens - max(gammas) - 1
    alphas = [float(a) for a in args.alpha.split(",")] if args.draft_kind == "oracle" else [None]
    bufs = top2_hook(target) if args.log_margins else None
    plain, calls = [], []

    # baseline: plain decode with the target opts, one sync at the end like the spec loop
    base = {}
    for b in batches:
        runner = make_runner(target, opts, b, longest[b] + new_tokens)
        setup_runner(runner, loads[b][0][2])

        def base_decode(token):
            tokens = [token]
            plain[:] = [None]
            for _ in range(steps):
                token = runner.step(token)
                tokens.append(token)
                if bufs is not None:
                    plain.append(read_top2(bufs, 1)[0])
            return torch.cat(tokens, 1).tolist()

        for k, (name, _, ids) in enumerate(loads[b]):
            runs = [phases(device, meter, lambda: runner.prefill(ids), base_decode)
                    for _ in range(args.warmup * (k == 0) + args.repeats)][-args.repeats:]
            base[b, name] = {"tokens": runs[-1][1],
                             "tpot_ms": statistics.median(r["decode_s"] for r, _ in runs) / steps * 1e3,
                             "decode_j_per_token": median_j(runs, "decode_j", b * steps),
                             "prefill_j": median_j(runs, "prefill_j")}
            if bufs is not None:
                base[b, name]["top2"] = list(plain)
            print(f"baseline b{b} {name[:40]:40s} tpot {base[b, name]['tpot_ms']:.2f} ms", flush=True)
        del runner

    draft_ms, verify_ms, rows = {}, {}, []
    for level in levels:
        lopts = None
        if level is not None:
            lopts = parse_opts(DRAFT_LEVELS[level])
            apply_draft_opts(draft, lopts)
        for b in batches:
            first = loads[b][0][2]
            dctx = min(longest[b], cap) if level else None
            dec = None
            if level is not None:
                dec = DraftDecoder(draft, b, dctx + new_tokens + max(gammas) + 1, vocab, **draft_args(lopts))
                token = dec.prefill(first[:, -dctx:])
                if dec.use_graph:
                    dec.capture()

                def run():
                    dec.rewind(min(first.shape[1], dctx))
                    for _ in range(args.draft_steps):
                        dec.step(token)
                run()
                draft_ms[level, b] = timed(device, run, 3) / args.draft_steps * 1e3
                print(f"draft {level} b{b}: {draft_ms[level, b]:.2f} ms/step", flush=True)
            for gamma in gammas:
                verifier = Verifier(target, longest[b] + new_tokens + gamma, gamma, b, **dargs)
                verifier.prefill(first)
                if verifier.use_graph:
                    verifier.capture()
                if (b, gamma) not in verify_ms:
                    verify_ms[b, gamma] = timed(device, verifier.verify, 20) * 1e3
                if bufs is not None:
                    def logged(verify=verifier.verify, verifier=verifier, k=gamma + 1):
                        out = verify()
                        calls.append((verifier.length, read_top2(bufs, k)))
                        return out
                    verifier.verify = logged
                for alpha in alphas:
                    for k, (name, domain, ids) in enumerate(loads[b]):
                        ref = base[b, name]
                        if args.draft_kind == "lookup":
                            propose = lookup_proposer(ids.tolist())
                        elif args.draft_kind == "oracle":
                            propose = oracle_proposer(ref["tokens"], alpha, vocab, args.seed + k)
                        else:
                            propose = None

                        def prefill():
                            if dec is not None:
                                dec.prefill(ids[:, -dctx:])
                            return verifier.prefill(ids)

                        def decode(token):
                            calls.clear()
                            stats = {}
                            new, accepted = speculative_decode(verifier, dec, token, new_tokens, propose, stats)
                            return new, accepted, stats

                        runs = [phases(device, meter, prefill, decode)
                                for _ in range(args.warmup * (k == 0) + args.repeats)][-args.repeats:]
                        _, (new, accepted, stats) = runs[-1]
                        tpot = statistics.median(r["decode_s"] for r, _ in runs) / steps * 1e3
                        rounds = len(accepted)
                        per_round = steps / rounds
                        td = draft_ms.get((level, b), 0.0)
                        tv = verify_ms[b, gamma]
                        match = [agreement(r, n) for r, n in zip(ref["tokens"], new)]
                        rows.append({
                            "id": name, "domain": domain, "kind": args.draft_kind, "level": level, "alpha": alpha,
                            "gamma": gamma, "batch": b, "prompt_len": ids.shape[1],
                            "draft_ctx": None if dec is None else min(ids.shape[1], dctx),
                            "tpot_ms": tpot, "base_tpot_ms": ref["tpot_ms"], "speedup": ref["tpot_ms"] / tpot,
                            "tokens_per_round": per_round, "accept_rate": sum(accepted) / (gamma * rounds),
                            # what each row alone would have accepted, before taking the batch minimum
                            "row_accept_rate": statistics.mean(a for r in stats["row_accepted"] for a in r) / gamma,
                            "rounds": rounds, "catchups": stats["catchups"],
                            "sync_wait_ms_per_round": stats["sync_wait_s"] / rounds * 1e3,
                            "host_idle_ms_per_round": stats["host_idle_s"] / rounds * 1e3,
                            "draft_ms": td, "verify_ms": tv,
                            # cost model, and the same with the extra draft step after fully accepted rounds
                            "model_tpot_ms": (gamma * td + tv) / per_round,
                            "model_catchup_tpot_ms": (gamma * td + tv + stats["catchups"] / rounds * td) / per_round,
                            "decode_j_per_token": median_j(runs, "decode_j", b * steps),
                            "base_decode_j_per_token": ref["decode_j_per_token"],
                            "prefill_j": median_j(runs, "prefill_j"),
                            "tokens_match": statistics.mean(m["tokens_match"] for m in match),
                            "first_divergence": min((m["first_divergence"] for m in match
                                                     if m["first_divergence"] is not None), default=None),
                            "accepted": accepted})
                        if bufs is not None:
                            rows[-1]["margins"] = near_tie(ref["tokens"][0], new[0], ref["top2"],
                                                           verify_top2(calls, ids.shape[1], new_tokens))
                    r = rows[-len(loads[b]):]
                    tot = sum(x["tpot_ms"] for x in r)
                    print(f"{args.draft_kind} {level} b{b} gamma {gamma} alpha {alpha}: speedup "
                          f"{sum(x['base_tpot_ms'] for x in r) / tot:.3f}x  tpot {tot / len(r):.2f} ms  "
                          f"tok/round {statistics.mean(x['tokens_per_round'] for x in r):.2f}  "
                          f"match {statistics.mean(x['tokens_match'] for x in r):.3f}", flush=True)
                del verifier
            del dec
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return {"draft_step_ms": [{"level": lv, "batch": b, "ms": ms} for (lv, b), ms in draft_ms.items()],
            "verify_ms": [{"batch": b, "gamma": g, "ms": ms} for (b, g), ms in verify_ms.items()],
            "baseline": [{"batch": b, "id": name, **{x: y for x, y in v.items() if x not in ("tokens", "top2")}}
                         for (b, name), v in base.items()],
            "rows": rows}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS)
    p.add_argument("--gammas", default="1,2,3,4,5")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--prompt", type=int, default=PROMPT)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--draft-steps", type=int, default=64)
    p.add_argument("--energy", action="store_true")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    # any of these runs the sweep instead of the original single-prompt benchmark
    p.add_argument("--prompts", help="jsonl prompt file (id, domain, source, prompt)")
    p.add_argument("--per-domain", type=int, help="with --prompts: first n prompts of each domain")
    p.add_argument("--prompt-offset", type=int, default=0, help="with --per-domain: skip the first n of each domain")
    p.add_argument("--prompt-ids", help="with --prompts: comma list of ids to keep")
    p.add_argument("--log-margins", action="store_true",
                   help="b1: log the target's top-2 logits at each position, plain step vs verify")
    p.add_argument("--draft-level", help=f"comma list of {','.join(DRAFT_LEVELS)}")
    p.add_argument("--draft-kind", choices=["model", "lookup", "oracle"], default="model")
    p.add_argument("--alpha", default="0.6", help="oracle: comma list of acceptance rates")
    p.add_argument("--batch", default="1", help="comma list of lockstep batch sizes")
    p.add_argument("--draft-ctx", type=int, help="draft sees only the last n prompt tokens")
    p.add_argument("--new", type=int, default=NEW)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", help="added to the output name")
    p.add_argument("--fake-energy", action="store_true", help="CPU testing")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    opts = parse_opts(args.opt)
    assert "static" in opts, "speculative decoding needs the static cache"
    gammas = [int(g) for g in args.gammas.split(",")]
    swept = args.prompts or args.draft_level or args.draft_kind != "model" or args.batch != "1" or args.draft_ctx
    assert not swept or args.draft_kind == "lookup" or args.draft_level, "--draft-level is needed"
    assert not args.log_margins or (swept and args.batch == "1"), "--log-margins is for the b1 sweep"
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft = None if args.draft_kind == "lookup" else load_model(args.device, dtype, args.draft, None)[0]
    vocab = target.config.vocab_size
    assert draft is None or draft.config.vocab_size >= vocab
    apply_opts(target, opts)
    print(f"loaded and patched in {time.perf_counter() - t0:.0f} s, opts {sorted(opts)}", flush=True)
    if args.fake_energy:
        import energy
        meter = energy.FakeMeter()
    else:
        meter = energy_meter(device, args.energy)
    job = os.environ.get("SLURM_JOB_ID", "local")
    if swept:
        res = sweep(args, target, draft, tok, device, opts, meter)
        res["meta"] = {k: v for k, v in vars(args).items() if k != "out_dir"} | {
            "opts": sorted(opts), "job": job, "total_s": time.perf_counter() - t0,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"spec_bench_{job}{'_' + args.tag if args.tag else ''}.json"
        path.write_text(json.dumps(res, indent=1))
        print(f"wrote {path} ({res['meta']['total_s']:.0f} s total)")
        return
    dargs = decoder_args(opts)
    ids = make_input_ids(tok, 1, args.prompt, device)

    # baseline: plain decode with the same opts, timed like benchmark.py
    runner = make_runner(target, opts, 1, args.prompt + NEW)
    setup_runner(runner, ids)
    runs, base_j = repeat(device, meter, lambda: decode_run(runner, ids, NEW), args.warmup, args.repeats)
    base_tpot = statistics.median(sum(s) / (NEW - 1) for _, s in runs) * 1e3
    step_ms = statistics.median(x for _, s in runs for x in s) * 1e3
    base_tokens = runner.greedy_generate(ids, NEW)[0, args.prompt:].tolist()
    baseline = {"tpot_ms": base_tpot, "step_ms": step_ms, "j_per_token": base_j,
                "tpot_runs_ms": [sum(s) / (NEW - 1) * 1e3 for _, s in runs]}
    print(f"baseline tpot {base_tpot:.2f} ms", flush=True)
    del runner

    # draft step, eager vs graphed
    max_len = args.prompt + NEW + max(gammas)
    draft_ms = {}
    names = ["eager", "graph"] if dargs["use_graph"] else ["eager"]
    for name in names:
        dec = DraftDecoder(draft, 1, max_len, vocab, use_graph=name == "graph", additive_mask=dargs["additive_mask"])
        token = dec.prefill(ids)
        if dec.use_graph:
            dec.capture()

        def run():
            dec.rewind(args.prompt)
            for _ in range(args.draft_steps):
                dec.step(token)
        run()
        draft_ms[name] = timed(device, run, 3) / args.draft_steps * 1e3
    # the spec runs use the last draft decoder (graphed if the opts have graph)
    print(f"draft step ms {draft_ms}", flush=True)

    rows = []
    for gamma in gammas:
        verifier = Verifier(target, args.prompt + NEW + gamma, gamma, **dargs)
        verifier.prefill(ids)
        if verifier.use_graph:
            verifier.capture()
        verify_ms = timed(device, verifier.verify, 20) * 1e3

        def run():
            token = verifier.prefill(ids)
            dec.prefill(ids)
            sync(device)
            t = time.perf_counter()
            new, accepted = speculative_decode(verifier, dec, token, NEW)
            sync(device)
            return time.perf_counter() - t, new, accepted

        out, j = repeat(device, meter, run, args.warmup, args.repeats)
        _, new, accepted = out[-1]
        tpot = statistics.median(t for t, _, _ in out) / (NEW - 1) * 1e3
        rounds = len(accepted)
        per_round = (NEW - 1) / rounds
        row = {"gamma": gamma, "tpot_ms": tpot, "speedup": base_tpot / tpot,
               "tpot_runs_ms": [t / (NEW - 1) * 1e3 for t, _, _ in out],
               "tokens_per_round": per_round, "accept_rate": sum(accepted) / (gamma * rounds),
               "rounds": rounds, "accepted": accepted, "verify_ms": verify_ms,
               "verify_over_step": verify_ms / step_ms,
               # cost model: gamma draft steps + one verify per round
               "model_tpot_ms": (gamma * draft_ms[names[-1]] + verify_ms) / per_round,
               "j_per_token": j, **agreement(base_tokens, new[0])}
        rows.append(row)
        print(f"gamma {gamma}: tpot {tpot:.2f} ms ({row['speedup']:.2f}x)  tok/round {per_round:.2f}"
              f"  accept {row['accept_rate']:.2f}  verify {verify_ms:.2f} ms  match {row['tokens_match']:.3f}"
              f"  first div {row['first_divergence']}", flush=True)
        del verifier

    meta = {"target": args.target, "draft": args.draft, "opts": sorted(opts), "dtype": args.dtype,
            "prompt": args.prompt, "new_tokens": NEW, "warmup": args.warmup, "repeats": args.repeats, "job": job,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "total_s": time.perf_counter() - t0}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"spec_bench_{job}.json"
    path.write_text(json.dumps({"meta": meta, "baseline": baseline, "draft_step_ms": draft_ms, "gammas": rows},
                               indent=1))
    print(f"wrote {path} ({meta['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
