import argparse
import copy
import csv
import json
import os
import statistics
import time
from pathlib import Path

import torch

from olmo_bench.correctness import PROMPTS
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.workload import LONG_TEXT_FILE, TEXT_FILE, greedy_generate, make_input_ids, text_token_ids

DRAFT_ID = "allenai/OLMo-2-0425-1B"
GAMMAS = range(1, 9)
LONG_LEN = 2048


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
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    vocab = target.config.vocab_size
    assert draft.config.vocab_size >= vocab
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)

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

    job = os.environ.get("SLURM_JOB_ID", "local")
    out = Path(args.out_dir)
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
