import argparse
import copy
import csv
import json
import os
import statistics
import time
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, make_runner, parse_opts, setup_runner
from olmo_bench.correctness import PROMPTS
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.workload import LONG_TEXT_FILE, TEXT_FILE, greedy_generate, make_input_ids, text_token_ids

DRAFT_ID = "allenai/OLMo-2-0425-1B"
GAMMAS = range(1, 9)
LONG_LEN = 2048
APE_OPTS = "fused,static,graph,mask,slots,qkv,gateup,band,tunable,cudnn"
BATCHES = (2, 4, 8)


def prompt_sets(tok, device):
    long_ids = text_token_ids(tok, LONG_TEXT_FILE)[-LONG_LEN:]
    return {
        "decode_512": [make_input_ids(tok, 1, 512, device, TEXT_FILE)],
        "short_prompts": [tok(p, return_tensors="pt")["input_ids"].to(device) for p in PROMPTS],
        "long_2048": [torch.tensor([long_ids], device=device)],
    }


@torch.no_grad()
def draft_matches(draft, seq, prompt_len, vocab):
    # teacher forced: draft's greedy guess for each continuation token given the true prefix
    n = seq.shape[1] - prompt_len
    logits = draft(input_ids=seq, logits_to_keep=n + 1).logits[0, :n, :vocab]
    return (logits.argmax(-1) == seq[0, prompt_len:]).tolist()


def ngram_proposal(seq, gamma):
    for n in (3, 2):
        if len(seq) <= n:
            continue
        key = seq[-n:]
        for start in range(len(seq) - n - 1, -1, -1):
            if seq[start:start + n] == key:
                return seq[start + n:start + n + gamma]
    return []


def simulate(cont, propose, gamma):
    # greedy spec decoding over the target's continuation; the first token comes from prefill
    i, rounds, accepted, proposed, sizes = 1, 0, 0, 0, []
    while i < len(cont):
        prop = propose(i, gamma)
        a = 0
        while a < len(prop) and i + a < len(cont) and prop[a] == cont[i + a]:
            a += 1
        rounds += 1
        accepted += a
        proposed += len(prop)
        sizes.append(len(prop))
        i += a + 1
    return {"tokens": len(cont) - 1, "rounds": rounds, "accepted": accepted,
            "proposed": proposed, "verify_sizes": sizes}


def draft_proposer(matches, cont):
    # teacher-forced guesses equal the real proposal up to its first mismatch, which is all that counts
    return lambda i, gamma: [cont[k] if matches[k] else -1 for k in range(i, min(i + gamma, len(cont)))]


def ngram_proposer(prompt, cont):
    return lambda i, gamma: ngram_proposal(prompt + cont[:i], gamma)


def pool(sims):
    total = {k: sum(s[k] for s in sims) for k in ("tokens", "rounds", "accepted", "proposed")}
    total["tokens_per_round"] = total["tokens"] / total["rounds"]
    total["accept_rate"] = total["accepted"] / max(total["proposed"], 1)
    return total


def load_prompts(path, per_domain=None, start=0):
    # jsonl with id, domain, source, prompt; per_domain keeps n of each domain, skipping the first start
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if per_domain:
        count = {}
        keep = []
        for r in rows:
            count[r["domain"]] = count.get(r["domain"], 0) + 1
            if start < count[r["domain"]] <= start + per_domain:
                keep.append(r)
        rows = keep
    return rows


def lockstep(matches, gamma):
    # accepted count per round when the rows share one position and all advance by the shortest
    # accepted prefix. matches are teacher forced per row; one row is plain spec decoding.
    n = min(len(m) for m in matches)
    i, rounds = 1, []
    while i < n:
        each = []
        for m in matches:
            a = 0
            while a < gamma and i + a < n and m[i + a]:
                a += 1
            each.append(a)
        rounds.append(min(each))
        i += rounds[-1] + 1
    return rounds


def by_position(rounds, gamma):
    # chance guess i is right given guesses 1..i-1 were
    return [sum(a >= i for a in rounds) / max(sum(a >= i - 1 for a in rounds), 1) for i in range(1, gamma + 1)]


def domain_stats(rows):
    tok = sum(len(r["draft_matches"]) - 1 for r in rows)
    out = {"prompts": len(rows), "alpha": sum(sum(r["draft_matches"][1:]) for r in rows) / tok}
    for kind in ("draft", "ngram"):
        out[f"{kind}_tokens_per_round"] = [tok / sum(r[kind][j]["rounds"] for r in rows) for j in range(len(GAMMAS))]
    out["ngram_accept"] = [sum(r["ngram"][j]["accepted"] for r in rows)
                           / max(sum(r["ngram"][j]["proposed"] for r in rows), 1) for j in range(len(GAMMAS))]
    out["by_position"] = by_position([a for r in rows for a in lockstep([r["draft_matches"]], max(GAMMAS))],
                                     max(GAMMAS))
    return out


def lockstep_table(rows):
    # same_domain batches take consecutive prompts of one domain, mixed batches one prompt per domain
    pos = {}
    for r in rows:
        r["_k"] = pos[r["domain"]] = pos.get(r["domain"], -1) + 1
    orders = {"same_domain": rows, "mixed": sorted(rows, key=lambda r: r["_k"])}
    table = []
    for name, order in orders.items():
        groups = {}
        for r in order:
            groups.setdefault(r["domain"] if name == "same_domain" else r["_k"], []).append(r)
        for b in BATCHES:
            batches = [g[i:i + b] for g in groups.values() for i in range(0, len(g) - b + 1, b)]
            if not batches:
                continue
            for g in GAMMAS:
                tok = rounds = solo_rounds = 0
                for batch in batches:
                    m = [r["draft_matches"] for r in batch]
                    n = min(len(x) for x in m) - 1
                    tok += n
                    rounds += len(lockstep(m, g))
                    solo_rounds += sum(len(lockstep([x[:n + 1]], g)) for x in m) / len(m)
                table.append({"order": name, "batch": b, "gamma": g, "batches": len(batches),
                              "tokens_per_round": tok / rounds, "solo_tokens_per_round": tok / solo_rounds})
    for r in rows:
        del r["_k"]
    return table


def prompts_main(args, target, draft, tok, device):
    # each prompt: the target greedy-generates with the APE GraphDecoder, the draft is teacher forced
    vocab = target.config.vocab_size
    prompts = load_prompts(args.prompts, args.per_domain)
    for r in prompts:
        r["ids"] = tok(r["prompt"], return_tensors="pt")["input_ids"].to(device)
    opts = parse_opts(args.opt)
    apply_opts(target, opts)
    # band swaps the sdpa function OLMo 2 shares and reads this attribute, which OLMo 2 lacks
    for layer in draft.model.layers:
        layer.self_attn.sliding_window = None
    runner = make_runner(target, opts, 1, max(r["ids"].shape[1] for r in prompts) + args.new_tokens)
    setup_runner(runner, prompts[0]["ids"])
    rows = []
    for r in prompts:
        ids = r.pop("ids")
        seq = runner.greedy_generate(ids, args.new_tokens)
        prompt, cont = ids[0].tolist(), seq[0, ids.shape[1]:].tolist()
        matches = draft_matches(draft, seq, ids.shape[1], vocab)
        rows.append({**r, "prompt_len": len(prompt), "continuation": cont, "draft_matches": matches,
                     "draft_alpha": sum(matches[1:]) / (len(matches) - 1),
                     "draft": [simulate(cont, draft_proposer(matches, cont), g) for g in GAMMAS],
                     "ngram": [simulate(cont, ngram_proposer(prompt, cont), g) for g in GAMMAS]})
        print(f"{r['id']:20s} len {len(prompt):5d}  alpha {rows[-1]['draft_alpha']:.3f}", flush=True)
    names = dict.fromkeys(r["domain"] for r in rows)
    domains = {d: domain_stats([r for r in rows if r["domain"] == d]) for d in names}
    domains["all"] = domain_stats(rows)
    return {"opts": sorted(opts), "domains": domains, "lockstep": lockstep_table(rows), "prompts": rows}


def timer(device):
    if device.type == "cuda":
        def run(fn):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / 1e3
    else:
        def run(fn):
            t0 = time.perf_counter()
            fn()
            return time.perf_counter() - t0
    return run


@torch.no_grad()
def forward_time(model, ctx, n_new, device, repeats=10, warmup=3):
    cache = model(input_ids=ctx, use_cache=True).past_key_values
    new = ctx[:, -n_new:]
    run = timer(device)
    times = []
    for i in range(warmup + repeats):
        c = copy.deepcopy(cache)
        t = run(lambda: model(input_ids=new, past_key_values=c, use_cache=True))
        if i >= warmup:
            times.append(t)
    return statistics.median(times)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    p.add_argument("--prompts", help="jsonl prompt file; replaces the default prompt sets")
    p.add_argument("--per-domain", type=int, help="with --prompts: first n prompts of each domain")
    p.add_argument("--opt", default=APE_OPTS, help="with --prompts: target decoder opts")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    vocab = target.config.vocab_size
    assert draft.config.vocab_size >= vocab
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    out = Path(args.out_dir)
    if args.prompts:
        res = prompts_main(args, target, draft, tok, device)
        res["meta"] = {"target": args.target, "draft": args.draft, "dtype": args.dtype, "new_tokens": args.new_tokens,
                       "prompts": args.prompts, "job": job, "total_s": time.perf_counter() - t0,
                       "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
        out.mkdir(parents=True, exist_ok=True)
        (out / f"spec_accept_{job}.json").write_text(json.dumps(res, indent=1))
        print(f"{'domain':14s} {'n':>3s} {'alpha':>6s}  E(gamma) 1..8")
        for d, x in res["domains"].items():
            print(f"{d:14s} {x['prompts']:3d} {x['alpha']:6.3f}  "
                  + " ".join(f"{e:.2f}" for e in x["draft_tokens_per_round"]))
        print(f"wrote {out}/spec_accept_{job}.json ({time.perf_counter() - t0:.0f} s total)")
        return

    sets = {}
    for name, prompts in prompt_sets(tok, device).items():
        seqs = []
        for ids in prompts:
            seq = greedy_generate(target, ids, args.new_tokens)
            prompt, cont = ids[0].tolist(), seq[0, ids.shape[1]:].tolist()
            matches = draft_matches(draft, seq, ids.shape[1], vocab)
            seqs.append({"prompt_len": len(prompt), "continuation": cont, "draft_matches": matches,
                         "draft_alpha": sum(matches[1:]) / (len(matches) - 1),
                         "text": tok.decode(cont),
                         "draft": [simulate(cont, draft_proposer(matches, cont), g) for g in GAMMAS],
                         "ngram": [simulate(cont, ngram_proposer(prompt, cont), g) for g in GAMMAS]})
        sets[name] = {"seqs": seqs,
                      "draft_alpha": statistics.mean(s["draft_alpha"] for s in seqs),
                      "draft": [pool([s["draft"][j] for s in seqs]) for j in range(len(GAMMAS))],
                      "ngram": [pool([s["ngram"][j] for s in seqs]) for j in range(len(GAMMAS))]}
        print(f"{name}: draft alpha {sets[name]['draft_alpha']:.3f}", flush=True)

    ctx = make_input_ids(tok, 1, 512, device, TEXT_FILE)
    t_target = {k: forward_time(target, ctx, k, device) for k in range(1, max(GAMMAS) + 2)}
    t_draft = forward_time(draft, ctx, 1, device)

    rows = []
    for name, s in sets.items():
        for j, g in enumerate(GAMMAS):
            d, ng = s["draft"][j], s["ngram"][j]
            # ngram rounds with a short or empty proposal only pay for the tokens they verify
            ng_cost = sum(t_target[n + 1] for q in s["seqs"] for n in q["ngram"][j]["verify_sizes"])
            rows.append({"prompts": name, "gamma": g,
                         "draft_tok_per_round": d["tokens_per_round"], "draft_accept": d["accept_rate"],
                         "draft_speedup": d["tokens_per_round"] * t_target[1] / (g * t_draft + t_target[g + 1]),
                         "ngram_tok_per_round": ng["tokens_per_round"], "ngram_accept": ng["accept_rate"],
                         "ngram_speedup": ng["tokens"] * t_target[1] / ng_cost})

    out.mkdir(parents=True, exist_ok=True)
    meta = {"target": args.target, "draft": args.draft, "dtype": args.dtype, "new_tokens": args.new_tokens,
            "job": job, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
    timing = {"target_s": t_target, "draft_1_s": t_draft, "context": 512}
    (out / f"spec_accept_{job}.json").write_text(json.dumps(
        {"meta": meta, "timing": timing, "table": rows, "sets": sets}, indent=1))
    with open(out / f"spec_accept_{job}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"target fwd ms: " + " ".join(f"{k}:{v * 1e3:.2f}" for k, v in t_target.items())
          + f"  draft 1-tok ms: {t_draft * 1e3:.2f}")
    print(f"{'prompts':14s} {'g':>2s} | {'draft tok/rd':>12s} {'acc':>5s} {'est x':>6s} |"
          f" {'ngram tok/rd':>12s} {'acc':>5s} {'est x':>6s}")
    for r in rows:
        print(f"{r['prompts']:14s} {r['gamma']:2d} | {r['draft_tok_per_round']:12.2f} {r['draft_accept']:5.2f}"
              f" {r['draft_speedup']:6.2f} | {r['ngram_tok_per_round']:12.2f} {r['ngram_accept']:5.2f}"
              f" {r['ngram_speedup']:6.2f}")
    print(f"wrote {out}/spec_accept_{job}.json ({time.perf_counter() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
