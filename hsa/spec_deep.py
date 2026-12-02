import argparse
import json
import os
import statistics
import string
import time
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, decoder_args, make_runner, parse_opts, setup_runner, sync
from olmo_bench.draft_variants import (AdaptiveProposer, SelfDraft, bytes_per_step, first_layers, last_logits_hook,
                                       sample_continuation, top1_prob_hook)
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import (DRAFT_LEVELS, DraftDecoder, SpecDecoder, Verifier, apply_draft_opts, draft_args,
                                    speculative_decode)
from olmo_bench.workload import make_input_ids
from spec_accept import APE_OPTS, DRAFT_ID, draft_proposer, load_prompts, simulate
from spec_cost import timing, verify_timing

# Follow-up experiments for the speculative decoding study (D1-D5 in RUNS_DEEP.md):
#   accept    teacher-forced acceptance of truncated 1B and self drafts on J2's continuations, plus per-position
#             draft confidence, target entropy / margin and token type (D1, D2, D5)
#   cost      draft step cost and bytes per step of every draft, then end-to-end spec decoding (D1, D2)
#   sample    acceptance under sampling: beta = sum min(p_T, q_T) on target samples at temperature T (D4)
#   adaptive  real runs of "keep guessing while the draft is confident" vs fixed gamma (D5)
# Drafts are named 1b_<n> (OLMo 2 1B cut to its first n layers, 1b_16 is the whole model) and
# self_<k> (the target's first k layers + its final norm and lm_head).

GAMMAS = range(1, 9)


def r4(xs):
    return [round(float(x), 4) for x in xs]


def token_type(s):
    # rough class of a decoded token string
    if "\n" in s:
        return "newline"
    if not s.strip():
        return "space"
    if any(c.isdigit() for c in s):
        return "digit"
    if all(c in string.punctuation for c in s.strip()):
        return "punct"
    if s[0] == " ":
        return "word_start"
    return "continuation"


def make_drafts(target, draft, layers, self_layers):
    out = {f"1b_{n}": ("trunc", n, first_layers(draft, n)) for n in layers}
    out |= {f"self_{k}": ("self", k, first_layers(target, k)) for k in self_layers}
    return out


@torch.no_grad()
def tf_logits(model, seq, prompt_len, vocab):
    # logits predicting each continuation token from the true prefix (teacher forced), fp32
    n = seq.shape[1] - prompt_len
    return model(input_ids=seq, logits_to_keep=n + 1).logits[0, :n, :vocab].float()


def expected_tokens(beta, gamma):
    # mean over round starts i >= 1 of the expected tokens per round sum_j prod_{k<j} beta[i+k], and the
    # chance that all gamma guesses are accepted. beta are per-position acceptance probabilities
    # (0/1 for greedy matches). Position 0 comes from prefill.
    es, alls = [], []
    for i in range(1, len(beta) - gamma + 1):
        e, run = 1.0, 1.0
        for k in range(gamma):
            run *= beta[i + k]
            e += run
        es.append(e)
        alls.append(run)
    return sum(es) / len(es), sum(alls) / len(alls)


def agreement(ref, new):
    same = [a == b for a, b in zip(ref, new)]
    return {"tokens_match": sum(same) / len(same), "first_divergence": same.index(False) if False in same else None}


def per_domain(rows, n):
    if not n:
        return rows
    count, keep = {}, []
    for r in rows:
        count[r["domain"]] = count.get(r["domain"], 0) + 1
        if count[r["domain"]] <= n:
            keep.append(r)
    return keep


def draft_summary(rows, names):
    # alpha and simulated tokens per round of each draft, like spec_accept's domain_stats
    tok = sum(len(r["continuation"]) - 1 for r in rows)
    out = {}
    for name in names:
        m = [r["drafts"][name]["match"] for r in rows]
        rounds = [sum(simulate(r["continuation"], draft_proposer(x, r["continuation"]), g)["rounds"]
                      for r, x in zip(rows, m)) for g in GAMMAS]
        out[name] = {"alpha": sum(sum(x[1:]) for x in m) / tok, "tokens_per_round": [tok / n for n in rounds]}
    return out


def accept_main(args, target, draft, tok, device, drafts):
    vocab = target.config.vocab_size
    rows = per_domain(json.loads(Path(args.continuations).read_text())["prompts"], args.per_domain)
    out = []
    for r in rows:
        ids = tok(r["prompt"], return_tensors="pt")["input_ids"][0].tolist()
        assert len(ids) == r["prompt_len"], r["id"]
        cont = r["continuation"]
        seq = torch.tensor([ids + cont], device=device)
        gold = torch.tensor(cont, device=device)
        p = tf_logits(target, seq, len(ids), vocab).softmax(-1)
        top = p.topk(2, -1)
        row = {"id": r["id"], "domain": r["domain"], "prompt_len": len(ids), "continuation": cont,
               "token_type": [token_type(tok.decode([t])) for t in cont],
               "target": {"entropy": r4(torch.special.entr(p).sum(-1)), "top1": r4(top.values[:, 0]),
                          "margin": r4(top.values[:, 0] - top.values[:, 1]),
                          "agree": (top.indices[:, 0] == gold).int().tolist()},
               "drafts": {}}
        for name, (_, _, m) in drafts.items():
            conf, guess = tf_logits(m, seq, len(ids), vocab).softmax(-1).max(-1)
            row["drafts"][name] = {"match": (guess == gold).int().tolist(), "conf": r4(conf)}
        out.append(row)
        print(f"{r['id']:20s} " + " ".join(f"{n} {sum(d['match'][1:]) / (len(cont) - 1):.2f}"
                                           for n, d in row["drafts"].items()), flush=True)
    names = list(drafts)
    domains = {d: draft_summary([r for r in out if r["domain"] == d], names) for d in dict.fromkeys(r["domain"] for r in out)}
    domains["all"] = draft_summary(out, names)
    for d, x in domains.items():
        print(f"{d:14s} " + " ".join(f"{n} {v['alpha']:.3f}" for n, v in x.items()))
    return {"domains": domains, "prompts": out}


def baseline(target, opts, loads, new, device):
    # plain decode per prompt, one sync at the end like the spec loop; the first prompt gets a warmup run
    longest = max(ids.shape[1] for _, _, ids in loads)
    runner = make_runner(target, opts, 1, longest + new)
    setup_runner(runner, loads[0][2])
    out = {}
    for k, (name, _, ids) in enumerate(loads):
        for _ in range(1 + (k == 0)):
            token = runner.prefill(ids)
            sync(device)
            t0 = time.perf_counter()
            tokens = [token]
            for _ in range(new - 1):
                token = runner.step(token)
                tokens.append(token)
            sync(device)
            tpot = (time.perf_counter() - t0) / (new - 1) * 1e3
        out[name] = {"tpot_ms": tpot, "tokens": torch.cat(tokens, 1)[0].tolist()}
        print(f"baseline {name:24s} tpot {tpot:.2f} ms", flush=True)
    return out


def timed_spec(verifier, dec, ids, new, device, proposer=None):
    # one speculative decode; with a proposer the draft runs inside it instead of in the loop
    token = verifier.prefill(ids)
    dec.prefill(ids)
    stats = {}
    sync(device)
    t0 = time.perf_counter()
    out, accepted = speculative_decode(verifier, None if proposer else dec, token, new, proposer, stats)
    sync(device)
    return (time.perf_counter() - t0) / (new - 1) * 1e3, out[0], accepted, stats


def make_decoder(kind, model, max_len, vocab, dargs, lopts):
    if kind == "self":
        return SelfDraft(model, 1, max_len, **dargs)
    return DraftDecoder(model, 1, max_len, vocab, **draft_args(lopts))


def free(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_rows(args, tok, device):
    rows = load_prompts(args.prompts, args.per_domain)
    return [(r["id"], r["domain"], tok(r["prompt"], return_tensors="pt")["input_ids"].to(device)) for r in rows]


def cost_main(args, target, draft, tok, device, drafts):
    # step cost at --context for every draft (1B ones at each --levels, self ones at the target's opts), then
    # end-to-end runs at the last 1B level (draft patches only go up)
    opts = parse_opts(args.opt)
    dargs = decoder_args(opts)
    vocab = target.config.vocab_size
    gammas = [int(g) for g in args.gammas.split(",")]
    levels = sorted(args.levels.split(","), key=list(DRAFT_LEVELS).index)
    ctx = args.context
    ids = make_input_ids(tok, 1, ctx, device)
    pad = max(args.calls, 20) + 8
    dec = SpecDecoder(target, 1, ctx + pad, **dargs)
    dec.prefill(ids)
    target_ms = timing(device, dec, ctx, args)["median_ms"]
    del dec
    verify_ms = {}
    for g in gammas:
        v = Verifier(target, ctx + pad, g, 1, **dargs)
        v.prefill(ids)
        verify_ms[g + 1] = verify_timing(device, v, args)["median_ms"]
        del v
    free(device)
    print(f"target {target_ms:.2f} ms  verify " + " ".join(f"k{k} {v:.2f}" for k, v in verify_ms.items()), flush=True)

    costs, lopts = [], None
    runs = [(lv, n) for lv in levels for n, (kind, _, _) in drafts.items() if kind == "trunc"]
    runs += [("full", n) for n, (kind, _, _) in drafts.items() if kind == "self"]
    for level, name in runs:
        kind, n, model = drafts[name]
        if kind == "trunc":
            lopts = parse_opts(DRAFT_LEVELS[level])
            apply_draft_opts(draft, lopts)
        dec = make_decoder(kind, model, ctx + pad, vocab, dargs, lopts)
        dec.prefill(ids)
        t = timing(device, dec, ctx, args)
        costs.append({"draft": name, "kind": kind, "layers": n, "level": level, "median_ms": t["median_ms"],
                      "trial_ms": t["trial_ms"], "c": t["median_ms"] / target_ms,
                      "bytes": bytes_per_step(model, ctx)})
        print(f"draft {name:8s} {level:5s} {t['median_ms']:.2f} ms  c {costs[-1]['c']:.3f}  "
              f"{costs[-1]['bytes']['total'] / 1e9:.2f} GB", flush=True)
        del dec
        free(device)
    target_bytes = bytes_per_step(target, ctx)

    rows = []
    if args.prompts:
        loads = load_rows(args, tok, device)
        new = args.new
        longest = max(x.shape[1] for _, _, x in loads)
        base = baseline(target, opts, loads, new, device)
        lopts = parse_opts(DRAFT_LEVELS[levels[-1]])
        e2e = [n for n in drafts if not args.e2e_drafts or n in args.e2e_drafts.split(",")]
        for name in e2e:
            kind, n, model = drafts[name]
            level = levels[-1] if kind == "trunc" else "full"
            td = next(c["median_ms"] for c in costs if c["draft"] == name and c["level"] == level)
            dec = make_decoder(kind, model, longest + new + max(gammas) + 1, vocab, dargs, lopts)
            dec.prefill(loads[0][2])
            if dec.use_graph:
                dec.capture()
            for g in gammas:
                verifier = Verifier(target, longest + new + g, g, 1, **dargs)
                verifier.prefill(loads[0][2])
                if verifier.use_graph:
                    verifier.capture()
                for k, (pid, domain, ids) in enumerate(loads):
                    for _ in range(1 + (k == 0)):
                        tpot, out, accepted, stats = timed_spec(verifier, dec, ids, new, device)
                    rounds = len(accepted)
                    per_round = (new - 1) / rounds
                    tv = verify_ms[g + 1]
                    rows.append({"id": pid, "domain": domain, "draft": name, "kind": kind, "layers": n,
                                 "level": level, "gamma": g, "tpot_ms": tpot, "base_tpot_ms": base[pid]["tpot_ms"],
                                 "speedup": base[pid]["tpot_ms"] / tpot, "tokens_per_round": per_round,
                                 "accept_rate": sum(accepted) / (g * rounds), "rounds": rounds,
                                 "catchups": stats["catchups"], "draft_ms": td, "verify_ms": tv,
                                 "model_tpot_ms": (g * td + tv + stats["catchups"] / rounds * td) / per_round,
                                 **agreement(base[pid]["tokens"], out)})
                r = rows[-len(loads):]
                print(f"{name:8s} gamma {g}: median speedup {statistics.median(x['speedup'] for x in r):.3f}  "
                      f"tok/round {sum(x['tokens_per_round'] for x in r) / len(r):.2f}", flush=True)
                del verifier
            del dec
            free(device)
    return {"context": ctx, "target_ms": target_ms, "verify_ms": verify_ms, "target_bytes": target_bytes,
            "cost": costs, "rows": rows}


def sample_main(args, target, draft, tok, device, drafts):
    opts = parse_opts(args.opt)
    vocab = target.config.vocab_size
    loads = load_rows(args, tok, device)
    logits, _ = last_logits_hook(target, 1, vocab)  # before the runner captures its graph
    runner = make_runner(target, opts, 1, max(x.shape[1] for _, _, x in loads) + args.new)
    setup_runner(runner, loads[0][2])
    out = []
    for temp in [float(t) for t in args.temps.split(",")]:
        gen = torch.Generator(device).manual_seed(args.seed)
        for pid, domain, ids in loads:
            cont = sample_continuation(runner, logits, ids, args.new, temp, gen)
            seq = torch.cat([ids, cont], 1)
            p = (tf_logits(target, seq, ids.shape[1], vocab) / temp).softmax(-1)
            row = {"id": pid, "domain": domain, "temperature": temp, "continuation": cont[0].tolist(), "beta": {}}
            for name, (_, _, m) in drafts.items():
                q = (tf_logits(m, seq, ids.shape[1], vocab) / temp).softmax(-1)
                row["beta"][name] = r4(torch.minimum(p, q).sum(-1))
            out.append(row)
            print(f"T {temp} {pid:20s} " + " ".join(f"{n} {sum(b[1:]) / (len(b) - 1):.2f}"
                                                   for n, b in row["beta"].items()), flush=True)
    summary = []
    for temp in dict.fromkeys(r["temperature"] for r in out):
        rows = [r for r in out if r["temperature"] == temp]
        for domain in list(dict.fromkeys(r["domain"] for r in rows)) + ["all"]:
            sub = [r for r in rows if domain in ("all", r["domain"])]
            for name in drafts:
                betas = [r["beta"][name] for r in sub]
                e = [[expected_tokens(b, g) for b in betas] for g in GAMMAS]
                summary.append({"temperature": temp, "domain": domain, "draft": name, "prompts": len(sub),
                                "beta": sum(sum(b[1:]) for b in betas) / sum(len(b) - 1 for b in betas),
                                "tokens_per_round": [sum(x[0] for x in eg) / len(eg) for eg in e],
                                "all_accepted": [sum(x[1] for x in eg) / len(eg) for eg in e]})
    return {"summary": summary, "prompts": out}


def adaptive_main(args, target, draft, tok, device, drafts):
    # the whole 1B at the full level: fixed gamma through the normal loop, and AdaptiveProposer through the
    # propose hook (threshold 0 = always gamma guesses, which shows what the hook path itself costs)
    opts = parse_opts(args.opt)
    dargs = decoder_args(opts)
    lopts = parse_opts(DRAFT_LEVELS[args.level])
    apply_draft_opts(draft, lopts)
    vocab = target.config.vocab_size
    prob, _ = top1_prob_hook(draft, 1, vocab)  # before any capture
    loads = load_rows(args, tok, device)
    new = args.new
    longest = max(x.shape[1] for _, _, x in loads)
    base = baseline(target, opts, loads, new, device)
    configs = [(g, None) for g in map(int, args.fixed.split(","))]
    configs += [(int(g), float(t)) for g, t in (c.split(":") for c in args.adaptive.split(","))]
    dec = DraftDecoder(draft, 1, longest + new + max(g for g, _ in configs) + 2, vocab, **draft_args(lopts))
    dec.prefill(loads[0][2])
    if dec.use_graph:
        dec.capture()
    pad = vocab - 1  # the pad token for OLMo 3 (100277); the target never predicts it
    rows = []
    for g, thr in configs:
        verifier = Verifier(target, longest + new + g, g, 1, **dargs)
        verifier.prefill(loads[0][2])
        if verifier.use_graph:
            verifier.capture()
        for k, (pid, domain, ids) in enumerate(loads):
            for _ in range(1 + (k == 0)):
                prop = None if thr is None else AdaptiveProposer(dec, prob, ids.shape[1], thr, pad)
                tpot, out, accepted, stats = timed_spec(verifier, dec, ids, new, device, prop)
            rounds = len(accepted)
            guesses = g * rounds if prop is None else sum(prop.sizes)
            rows.append({"id": pid, "domain": domain, "gamma": g, "threshold": thr, "tpot_ms": tpot,
                         "base_tpot_ms": base[pid]["tpot_ms"], "speedup": base[pid]["tpot_ms"] / tpot,
                         "tokens_per_round": (new - 1) / rounds, "guesses_per_round": guesses / rounds,
                         "accept_rate": sum(accepted) / guesses,
                         "draft_steps": guesses + stats["catchups"] if prop is None else prop.steps,
                         "catchups": stats["catchups"] if prop is None else prop.catchups,
                         **agreement(base[pid]["tokens"], out)})
        r = rows[-len(loads):]
        print(f"gamma {g} threshold {thr}: median speedup {statistics.median(x['speedup'] for x in r):.3f}  "
              f"guesses/round {sum(x['guesses_per_round'] for x in r) / len(r):.2f}", flush=True)
        del verifier
        free(device)
    return {"level": args.level, "rows": rows}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["accept", "cost", "sample", "adaptive"])
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS, help="target opts")
    p.add_argument("--layers", default="4,8,12,16", help="truncated 1B drafts: first n layers")
    p.add_argument("--self-layers", default="4,8,12,16", help="self drafts: first k target layers")
    p.add_argument("--prompts", help="jsonl prompt file (cost, sample, adaptive)")
    p.add_argument("--per-domain", type=int, help="first n prompts of each domain")
    p.add_argument("--continuations", help="accept: J2's spec_accept json (prompts + target continuations)")
    p.add_argument("--new", type=int, default=128)
    p.add_argument("--levels", default="graph,full", help="cost: 1B draft levels")
    p.add_argument("--context", type=int, default=512, help="cost: context for the step timings")
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--gammas", default="1,2,3,4", help="cost: end-to-end gammas")
    p.add_argument("--e2e-drafts", help="cost: comma list of drafts for the end-to-end runs (default all)")
    p.add_argument("--temps", default="0.7,1.0", help="sample: temperatures")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--level", default="full", help="adaptive: 1B draft level")
    p.add_argument("--fixed", default="3,4", help="adaptive: fixed gammas through the normal loop")
    p.add_argument("--adaptive", default="4:0,5:0.5,6:0.6,7:0.7", help="adaptive: gamma_max:threshold list")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    assert draft.config.vocab_size >= target.config.vocab_size
    # band swaps the sdpa function OLMo 2 shares and reads this attribute, which OLMo 2 lacks
    for layer in draft.model.layers:
        layer.self_attn.sliding_window = None
    apply_opts(target, parse_opts(args.opt))
    layers = [int(x) for x in args.layers.split(",") if x]
    self_layers = [int(x) for x in args.self_layers.split(",") if x]
    drafts = make_drafts(target, draft, layers, self_layers)
    print(f"loaded in {time.perf_counter() - t0:.0f} s, drafts {list(drafts)}", flush=True)
    run = {"accept": accept_main, "cost": cost_main, "sample": sample_main, "adaptive": adaptive_main}[args.what]
    res = run(args, target, draft, tok, device, drafts)
    job = os.environ.get("SLURM_JOB_ID", "local")
    res["meta"] = {k: v for k, v in vars(args).items() if k != "out_dir"} | {
        "job": job, "total_s": time.perf_counter() - t0, "target_layers": target.config.num_hidden_layers,
        "draft_layers": draft.config.num_hidden_layers,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"spec_deep_{args.what}_{job}.json"
    path.write_text(json.dumps(res))
    print(f"wrote {path} ({res['meta']['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
