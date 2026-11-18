import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, decode_run, decoder_args, make_runner, parse_opts, setup_runner, sync
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import DraftDecoder, Verifier, speculative_decode
from olmo_bench.workload import make_input_ids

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
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    opts = parse_opts(args.opt)
    assert "static" in opts, "speculative decoding needs the static cache"
    gammas = [int(g) for g in args.gammas.split(",")]
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    vocab = target.config.vocab_size
    assert draft.config.vocab_size >= vocab
    apply_opts(target, opts)
    print(f"loaded and patched in {time.perf_counter() - t0:.0f} s, opts {sorted(opts)}", flush=True)
    meter = energy_meter(device, args.energy)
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
               "j_per_token": j, **agreement(base_tokens, new)}
        rows.append(row)
        print(f"gamma {gamma}: tpot {tpot:.2f} ms ({row['speedup']:.2f}x)  tok/round {per_round:.2f}"
              f"  accept {row['accept_rate']:.2f}  verify {verify_ms:.2f} ms  match {row['tokens_match']:.3f}"
              f"  first div {row['first_divergence']}", flush=True)
        del verifier

    job = os.environ.get("SLURM_JOB_ID", "local")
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
