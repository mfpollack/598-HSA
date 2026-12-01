import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

import energy
from olmo_bench.benchmark import apply_opts, decoder_args, parse_opts, sync
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import DRAFT_LEVELS, DraftDecoder, SpecDecoder, Verifier, apply_draft_opts, draft_args
from olmo_bench.workload import make_input_ids
from spec_bench import APE_OPTS, DRAFT_ID

# Cost of one step of each phase of speculative decoding: the draft at each APE level, the plain
# target step (full APE stack) and the target verify of k rows, over batch and context.
# Then energy and power of each phase at batch 1 / 512 context, each looped for --min-seconds.


def per_call(device, fn, n):
    # seconds per call, back to back. On the GPU these are CUDA events between calls, so a launch-bound
    # step also counts the time the GPU waits for the host.
    if device.type != "cuda":
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return times
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    events[0].record()
    for i in range(n):
        fn()
        events[i + 1].record()
    torch.cuda.synchronize(device)
    return [a.elapsed_time(b) / 1e3 for a, b in zip(events, events[1:])]


def steps(dec, length, n):
    # n decode steps from position `length`, so every trial and energy loop sees the same context
    def run():
        dec.rewind(length)
        for _ in range(n):
            dec.step(dec.token)
    return run


def timing(device, dec, length, args):
    # median ms per step: each trial rewinds and runs --calls steps
    if dec.use_graph and not dec.graphs:
        dec.capture()
    trials = []
    for i in range(args.trials + 1):
        dec.rewind(length)
        t = per_call(device, lambda: dec.step(dec.token), args.calls)
        if i:
            trials.append(statistics.median(t) * 1e3)
    return {"median_ms": statistics.median(trials), "trial_ms": trials}


def verify_timing(device, v, args):
    if v.use_graph and v.graph is None:
        v.capture()
    trials = [statistics.median(per_call(device, v.verify, args.calls)) * 1e3 for _ in range(args.trials + 1)][1:]
    return {"median_ms": statistics.median(trials), "trial_ms": trials}


def free(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS, help="target opts")
    p.add_argument("--levels", default=",".join(DRAFT_LEVELS))
    p.add_argument("--batches", default="1,2,4,8")
    p.add_argument("--contexts", default="512,2048,4096")
    p.add_argument("--rows", default="1,2,3,4,5,6,7,8", help="verify block sizes k")
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--energy-rows", default="2,3,4,5", help="verify k for the energy part (gamma 1-4)")
    p.add_argument("--energy-context", type=int, default=512)
    p.add_argument("--min-seconds", type=float, default=5.0)
    p.add_argument("--energy-trials", type=int, default=2)
    p.add_argument("--idle-seconds", type=float, default=5.0)
    p.add_argument("--no-energy", action="store_true")
    p.add_argument("--fake-energy", action="store_true", help="CPU testing")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    opts = parse_opts(args.opt)
    dargs = decoder_args(opts)
    levels = sorted(args.levels.split(","), key=list(DRAFT_LEVELS).index)
    batches = [int(x) for x in args.batches.split(",")]
    contexts = [int(x) for x in args.contexts.split(",")]
    rows = [int(x) for x in args.rows.split(",")]
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    vocab = target.config.vocab_size
    apply_opts(target, opts)
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    # the draft has max_position_embeddings positions, so long contexts keep only the end of the prompt
    draft_cap = draft.config.max_position_embeddings - args.calls - 8
    pad = max(args.calls, max(rows), 20) + 8

    meter, idle_w, power = None, None, []
    if not args.no_energy:
        meter = energy.FakeMeter() if args.fake_energy else energy.Nvml(device)
        sync(device)
        e0 = meter.energy_j()
        time.sleep(args.idle_seconds)
        idle_w = (meter.energy_j() - e0) / args.idle_seconds
        print(f"idle {idle_w:.1f} W", flush=True)
    ectx = args.energy_context
    eids = make_input_ids(tok, 1, ectx, device)
    n = 20  # steps per energy loop iteration, rewound each time

    def measure_energy(info, dec, run):
        dec.prefill(eids)
        if dec.use_graph:
            dec.capture()
        run()
        trials = [energy.measure(meter, device, run, n, args.min_seconds) for _ in range(args.energy_trials)]
        med = energy.summary(trials, idle_w)
        reasons = 0
        for t in trials:
            reasons |= t["reasons"]
        power.append({**info, "context": ectx, "j_per_call": med["j_per_token"],
                      "dyn_j_per_call": med["dyn_j_per_token"], "avg_w": med["avg_w"],
                      "ms_per_call": 1e3 / med["tok_s"], "trials": trials,
                      "reasons": meter.reason_names(reasons)})
        print(f"energy {info}: {power[-1]['j_per_call']:.4f} J/call  {power[-1]['avg_w']:.0f} W", flush=True)

    results = []
    with torch.no_grad():
        for b in batches:
            for ctx in contexts:
                ids = make_input_ids(tok, b, ctx, device)
                dec = SpecDecoder(target, b, ctx + pad, **dargs)
                dec.prefill(ids)
                results.append({"phase": "target", "batch": b, "context": ctx, **timing(device, dec, ctx, args)})
                del dec
                free(device)
                for k in rows:
                    try:
                        v = Verifier(target, ctx + pad, k - 1, b, **dargs)
                        v.prefill(ids)
                        results.append({"phase": "verify", "k": k, "batch": b, "context": ctx,
                                        **verify_timing(device, v, args)})
                    except torch.cuda.OutOfMemoryError:
                        # b8 at 4096 context is close to the 48 GB limit; record it and keep going
                        results.append({"phase": "verify", "k": k, "batch": b, "context": ctx, "median_ms": None,
                                        "oom": True})
                    v = None
                    free(device)
                line = " ".join(f"{r['k']}:{r['median_ms'] or float('nan'):.2f}" for r in results[-len(rows):])
                print(f"b{b} ctx {ctx}: target {results[-len(rows) - 1]['median_ms']:.2f} ms  verify {line}",
                      flush=True)
        if meter:
            dec = SpecDecoder(target, 1, ectx + pad, **dargs)
            measure_energy({"phase": "target"}, dec, steps(dec, ectx, n))
            del dec
            for k in [int(x) for x in args.energy_rows.split(",")]:
                v = Verifier(target, ectx + pad, k - 1, 1, **dargs)
                measure_energy({"phase": "verify", "k": k}, v, lambda: [v.verify() for _ in range(n)])
                del v
            free(device)

        for level in levels:
            lopts = parse_opts(DRAFT_LEVELS[level])
            apply_draft_opts(draft, lopts)
            for b in batches:
                for ctx in contexts:
                    m = min(ctx, draft_cap)
                    ids = make_input_ids(tok, b, m, device)
                    dec = DraftDecoder(draft, b, m + pad, vocab, **draft_args(lopts))
                    dec.prefill(ids)
                    results.append({"phase": "draft", "level": level, "batch": b, "context": ctx, "draft_ctx": m,
                                    **timing(device, dec, m, args)})
                    print(f"draft {level} b{b} ctx {ctx}: {results[-1]['median_ms']:.2f} ms", flush=True)
                    del dec
                    free(device)
            if meter:
                dec = DraftDecoder(draft, 1, ectx + pad, vocab, **draft_args(lopts))
                measure_energy({"phase": "draft", "level": level}, dec, steps(dec, ectx, n))
                del dec
                free(device)

    job = os.environ.get("SLURM_JOB_ID", "local")
    meta = {"target": args.target, "draft": args.draft, "opts": sorted(opts), "levels": levels,
            "draft_levels": {k: DRAFT_LEVELS[k] for k in levels}, "calls": args.calls, "trials": args.trials,
            "idle_w": idle_w, "job": job, "total_s": time.perf_counter() - t0,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"spec_cost_{job}.json").write_text(json.dumps({"meta": meta, "timing": results, "energy": power},
                                                         indent=1))
    print(f"wrote {out}/spec_cost_{job}.json ({meta['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
