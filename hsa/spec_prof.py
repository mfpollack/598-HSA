import argparse
import csv
import statistics
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, decoder_args, parse_opts, sync
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import (DRAFT_LEVELS, DraftDecoder, SpecDecoder, Verifier, apply_draft_opts, draft_args,
                                    speculative_decode)
from olmo_bench.workload import make_input_ids
from profiling.ncu_table import METRICS, number, read_raw, short_name
from profiling.nsys_gaps import col
from profiling.trace_analysis import busy_time, write_csv
from spec_bench import APE_OPTS, DRAFT_ID

# Nsight driver for the speculative study.
#   --tool ncu: one draft layer + the draft lm_head at each ladder level, then one target layer + lm_head of
#     a decode step and of verifies. Runs without CUDA graphs: ncu replays each kernel on its own, so a
#     graph doesn't change a kernel's numbers (it only removes launch gaps, which nsys shows).
#   --tool nsys: the spec loop at a few draft levels, an NVTX range around every draft step and verify.
#   --ncu-summary / --nsys-summary: csv tables from the exported reports.

TENSOR = "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"


def profile_ranges(modules, armed):
    # cudaProfilerStart/Stop (and an NVTX range) around each module's forward while armed[0] is set
    handles = []
    for name, m in modules.items():
        def start(*_, name=name):
            if armed[0]:
                torch.cuda.nvtx.range_push(name)
                torch.cuda.profiler.start()

        def stop(*_):
            if armed[0]:
                torch.cuda.profiler.stop()
                torch.cuda.nvtx.range_pop()
        handles += [m.register_forward_pre_hook(start), m.register_forward_hook(stop)]
    return handles


def run_armed(model, layer, tag, armed, fn, warmup=2):
    for _ in range(warmup):
        fn()
    handles = profile_ranges({f"{tag}:layer{layer}": model.model.layers[layer], f"{tag}:lm_head": model.lm_head},
                             armed)
    armed[0] = True
    fn()
    sync(model.device)
    armed[0] = False
    for h in handles:
        h.remove()


def levels(args):
    # draft patches are permanent, so go from least to most optimized
    return sorted(args.levels.split(","), key=list(DRAFT_LEVELS).index)


def ncu_tool(args, target, draft, ids, opts):
    vocab = target.config.vocab_size
    eager = decoder_args(opts) | {"use_graph": False}
    armed = [False]
    length = ids.shape[1]
    for level in levels(args):
        lopts = parse_opts(DRAFT_LEVELS[level])
        apply_draft_opts(draft, lopts)
        dec = DraftDecoder(draft, 1, length + 16, vocab, **draft_args(lopts) | {"use_graph": False})
        token = dec.prefill(ids)
        run_armed(draft, args.draft_layer, f"draft_{level}", armed, lambda: dec.step(token))
    dec = SpecDecoder(target, 1, length + 16, **eager)
    token = dec.prefill(ids)
    run_armed(target, args.target_layer, "target_step", armed, lambda: dec.step(token))
    for k in [int(x) for x in args.verify_rows.split(",")]:
        v = Verifier(target, length + 16, k - 1, 1, **eager)
        v.prefill(ids)
        run_armed(target, args.target_layer, f"verify_k{k}", armed, v.verify)


def nvtx_wrap(obj, name, ranges):
    fn = getattr(obj, name)

    def wrapped(*a):
        with torch.cuda.nvtx.range(ranges):
            return fn(*a)
    setattr(obj, name, wrapped)


def nsys_tool(args, target, draft, ids, opts):
    # ranges are named decode_b1_<level>_draft / _verify so profiling.nsys_gaps picks them up
    vocab = target.config.vocab_size
    gamma = args.gamma
    length = ids.shape[1]
    # one capture range for everything (nsys stops at the first cudaProfilerStop), started before any graph
    # is captured so --cuda-graph-trace=node sees them all; only the timed run of each level gets the ranges
    torch.cuda.profiler.start()
    v = Verifier(target, length + args.new + gamma, gamma, 1, **decoder_args(opts))
    v.prefill(ids)
    if v.use_graph:
        v.capture()
    for level in levels(args):
        lopts = parse_opts(DRAFT_LEVELS[level])
        apply_draft_opts(draft, lopts)
        dec = DraftDecoder(draft, 1, length + args.new + gamma + 1, vocab, **draft_args(lopts))
        dec.prefill(ids)
        if dec.use_graph:
            dec.capture()

        def run():
            token = v.prefill(ids)
            dec.prefill(ids)
            return speculative_decode(v, dec, token, args.new)
        run()
        nvtx_wrap(dec, "step", f"decode_b1_{level}_draft")
        nvtx_wrap(v, "verify", f"decode_b1_{level}_verify")
        sync(ids.device)
        with torch.cuda.nvtx.range(f"spec_{level}"):
            _, accepted = run()
        sync(ids.device)
        del dec.step, v.verify
        print(f"{level}: {len(accepted)} rounds, accepted {accepted}", flush=True)
    torch.cuda.profiler.stop()


def ncu_summary(raw_csv, nvtx_csv, out):
    # per kernel: range, duration, DRAM / SM / tensor pipe % of peak, launch grid; then per range
    data, units = read_raw(raw_csv)
    renamed, _ = read_raw(nvtx_csv)
    label = {r["ID"]: r["Kernel Name"].split("/", 1)[0] for r in renamed}
    rows = []
    for r in data:
        rows.append({"id": r["ID"], "range": label.get(r["ID"], ""), "kernel": short_name(r["Kernel Name"]),
                     "duration_us": number(r, units, METRICS["duration"]),
                     "dram_pct": number(r, units, METRICS["dram_pct"]), "sm_pct": number(r, units, METRICS["sm_pct"]),
                     "tensor_pct": number(r, units, TENSOR), "grid": number(r, units, METRICS["grid"]),
                     "block": number(r, units, METRICS["block"])})
    by = defaultdict(list)
    for r in rows:
        by[r["range"]].append(r)
    summary = []
    for name, rs in by.items():
        us = sum(r["duration_us"] or 0 for r in rs)

        def weighted(key):
            # duration-weighted mean over the range's kernels
            return round(sum((r[key] or 0) * (r["duration_us"] or 0) for r in rs) / us, 2) if us else None
        summary.append({"range": name, "kernels": len(rs), "duration_us": round(us, 2),
                        "dram_pct": weighted("dram_pct"), "sm_pct": weighted("sm_pct"),
                        "tensor_pct": weighted("tensor_pct"),
                        "longest_kernel": max(rs, key=lambda r: r["duration_us"] or 0)["kernel"]})
    write_csv(Path(out) / "spec_ncu_kernels.csv", rows)
    write_csv(Path(out) / "spec_ncu_ranges.csv", summary)
    for s in summary:
        print(", ".join(f"{k}={v}" for k, v in s.items()))
    return rows, summary


def nsys_summary(nvtx_csv, out, kern_csv=None):
    # GPU time of each draft step and verify, and the GPU gap from the end of a verify to the next
    # GPU range (catch-up step or next round's first draft step): the per-round sync cost.
    # With the kernel trace (cuda_gpu_trace) also per round: draft, verify, gap, span and GPU busy %
    with open(nvtx_csv, newline="") as f:
        ranges = []
        for r in csv.DictReader(f):
            name = r["Name"].removeprefix(":")
            if name.startswith("decode_b1_") and name.endswith(("_draft", "_verify")):
                start = float(next(v for k, v in r.items() if k.startswith("Projected Start")))
                dur = float(next(v for k, v in r.items() if k.startswith("Projected Duration")))
                ranges.append((name, start, start + dur))
    ranges.sort(key=lambda r: r[1])
    acc = defaultdict(lambda: defaultdict(list))
    for (name, s, e), nxt in zip(ranges, ranges[1:] + [None]):
        level, kind = name[len("decode_b1_"):].rsplit("_", 1)
        acc[level][kind].append((e - s) / 1e3)
        if kind == "verify" and nxt is not None and nxt[0].startswith(f"decode_b1_{level}_"):
            acc[level]["gap"].append((nxt[1] - e) / 1e3)
    rows = [{"level": level, "rounds": len(a["verify"]), "draft_steps": len(a["draft"]),
             **{f"median_{k}_us": round(statistics.median(a[k]), 1) for k in ("draft", "verify", "gap") if a[k]}}
            for level, a in acc.items()]
    if kern_csv:
        rounds = round_rows(ranges, kern_csv)
        write_csv(Path(out) / "spec_nsys_round_detail.csv", rounds)
        for r in rows:
            for k in ("draft_us", "verify_us", "gap_us", "span_us", "busy_us", "busy_pct"):
                xs = [x[k] for x in rounds if x["level"] == r["level"] and x[k] is not None]
                if xs:
                    r[f"median_round_{k}"] = round(statistics.median(xs), 1)
    write_csv(Path(out) / "spec_nsys_rounds.csv", rows)
    for r in rows:
        print(", ".join(f"{k}={v}" for k, v in r.items()))
    return rows


def round_rows(ranges, kern_csv):
    # one row per verify: the ranges since the previous verify (catch-up + gamma draft steps) and this verify.
    # span runs from the previous verify's end (the first draft step for round 0) to this verify's end.
    with open(kern_csv, newline="") as f:
        kernels = sorted((float(col(r, "Start")), float(col(r, "Duration"))) for r in csv.DictReader(f))
    starts = [s for s, _ in kernels]
    by = defaultdict(list)
    for r in ranges:
        by[r[0][len("decode_b1_"):].rsplit("_", 1)[0]].append(r)
    rows = []
    for level, rs in by.items():
        t0, drafts, i = None, [], 0
        for name, s, e in rs:
            if name.endswith("_draft"):
                drafts.append((s, e))
                continue
            first = drafts[0][0] if drafts else s
            begin = first if t0 is None else t0
            ks = kernels[bisect_left(starts, begin):bisect_left(starts, e)]
            busy = busy_time([(a, min(a + d, e)) for a, d in ks])
            rows.append({"level": level, "round": i, "draft_steps": len(drafts),
                         "draft_us": round(sum(b - a for a, b in drafts) / 1e3, 1), "verify_us": round((e - s) / 1e3, 1),
                         "gap_us": None if t0 is None else round((first - t0) / 1e3, 1),
                         "span_us": round((e - begin) / 1e3, 1), "busy_us": round(busy / 1e3, 1),
                         "busy_pct": round(100 * busy / (e - begin), 1), "kernels": len(ks)})
            t0, drafts, i = e, [], i + 1
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tool", choices=["ncu", "nsys"])
    p.add_argument("--ncu-summary", nargs=2, metavar=("RAW_CSV", "NVTX_CSV"))
    p.add_argument("--nsys-summary", metavar="NVTX_PROJ_CSV")
    p.add_argument("--kernels", metavar="GPU_TRACE_CSV", help="with --nsys-summary: per-round GPU busy")
    p.add_argument("--out", default=".")
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS)
    p.add_argument("--levels", default=",".join(DRAFT_LEVELS))
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--draft-layer", type=int, default=8)
    p.add_argument("--target-layer", type=int, default=3, help="layer 3 is a full-attention layer")
    p.add_argument("--verify-rows", default="2,4,8")
    p.add_argument("--gamma", type=int, default=2)
    p.add_argument("--new", type=int, default=64)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if args.ncu_summary:
        return ncu_summary(*args.ncu_summary, args.out)
    if args.nsys_summary:
        return nsys_summary(args.nsys_summary, args.out, args.kernels)

    opts = parse_opts(args.opt)
    target, tok = load_model(args.device, torch.bfloat16, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, torch.bfloat16, args.draft, None)
    apply_opts(target, opts)
    ids = make_input_ids(tok, 1, args.prompt, torch.device(args.device))
    with torch.no_grad():
        (ncu_tool if args.tool == "ncu" else nsys_tool)(args, target, draft, ids, opts)
    print("done", flush=True)


if __name__ == "__main__":
    main()
