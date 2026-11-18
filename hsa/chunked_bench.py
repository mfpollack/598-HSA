import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from olmo_bench import chunked
from olmo_bench.benchmark import apply_opts, decoder_args, parse_opts
from olmo_bench.chunked import ChunkedDecoder
from olmo_bench.fast_decode import GraphDecoder
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.stats import summarize
from olmo_bench.workload import LONG_TEXT_FILE, TEXT_FILE, make_input_ids

FULL_STACK = "fused,static,graph,mask,slots,qkv,gateup,band,tunable,cudnn"
GEMM_EXTRA = [0, 1, 8, 16, 64]  # decode rows added to a chunk-sized GEMM


def make_clock(device):
    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()
    return clock


def prefill_only(new, prompt, chunk, clock):
    # per-chunk times with nothing else running; chunk None is the normal monolithic prefill
    t0 = last = clock()
    if chunk is None:
        first = new.prefill(prompt)
        return [clock() - t0], first
    new.begin(prompt, chunk)
    times, first = [], None
    while first is None:
        first = new.prefill_chunk()
        t = clock()
        times.append(t - last)
        last = t
    return times, first


def scenario(dec, new, dec_ids, prompt, mode, chunk, steps, pre, clock):
    token = dec.prefill(dec_ids)
    for _ in range(pre):
        token = dec.step(token)
    events = chunked.plan(prompt.shape[1], chunk or prompt.shape[1], steps, mode)
    return chunked.run_plan(events, new, dec, prompt, chunk, clock)


def ms(values):
    return [v * 1e3 for v in values]


def summarize_runs(runs, n_prefill_iters, batch, steps, prompt_len):
    gaps = [g for r in runs for g in r["gaps"]]
    during = [g for r in runs for g in r["gaps"][:n_prefill_iters]]
    after = [g for r in runs for g in r["gaps"][n_prefill_iters:]]
    totals = [r["total"] for r in runs]
    return {
        "ttft_ms": summarize(ms(r["ttft"] for r in runs)),
        "tbt_max_ms": max(gaps) * 1e3,
        "tbt_p99_ms": chunked.percentile(gaps, 99) * 1e3,
        "tbt_median_ms": statistics.median(gaps) * 1e3,
        "tbt_during_prefill_ms": summarize(ms(during)),
        "tbt_after_prefill_ms": summarize(ms(after)) if after else None,
        "total_ms": summarize(ms(totals)),
        "decode_tok_s": statistics.median(batch * steps / t for t in totals),
        "tok_s": statistics.median((batch * steps + prompt_len) / t for t in totals),
    }


def layer_linears(model):
    attn, mlp = model.model.layers[0].self_attn, model.model.layers[0].mlp
    lins = [attn.qkv_proj] if hasattr(attn, "qkv_proj") else [attn.q_proj, attn.k_proj, attn.v_proj]
    lins.append(attn.o_proj)
    lins += [mlp.gate_up_proj] if hasattr(mlp, "gate_up_proj") else [mlp.gate_proj, mlp.up_proj]
    lins.append(mlp.down_proj)
    return lins


@torch.no_grad()
def gemm_sweep(model, rows, iters, clock):
    # time of one layer's linears at M rows, times the layer count = GEMM time of one forward
    lins = layer_linears(model)
    p = next(model.parameters())
    out = {}
    for m in rows:
        xs = [torch.randn(1, m, lin.in_features, device=p.device, dtype=p.dtype) for lin in lins]
        for lin, x in zip(lins, xs):
            lin(x)
        times = []
        for _ in range(iters):
            t0 = clock()
            for lin, x in zip(lins, xs):
                lin(x)
            times.append(clock() - t0)
        out[m] = statistics.median(times) * len(model.model.layers) * 1e3
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--opt", default=FULL_STACK)
    p.add_argument("--prompt-len", type=int, default=8192)
    p.add_argument("--chunks", default="256,512,1024,2048")
    p.add_argument("--batch", type=int, default=8, help="decoders already running")
    p.add_argument("--ctx", type=int, default=512, help="decoders' prompt length")
    p.add_argument("--pre", type=int, default=4, help="decode steps before the prompt arrives")
    p.add_argument("--steps", type=int, default=40, help="decode steps after it arrives (same work in every mode)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--gemm-iters", type=int, default=20)
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = p.parse_args(argv)

    device = torch.device(args.device)
    chunks = [int(c) for c in args.chunks.split(",")]
    opts = parse_opts(args.opt)
    t0 = time.perf_counter()
    model, tok = load_model(args.device, getattr(torch, args.dtype), args.model_id,
                            REVISION if args.model_id == MODEL_ID else None)
    apply_opts(model, opts)
    chunked.enable(model)
    print(f"loaded + opts in {time.perf_counter() - t0:.0f} s, opts {sorted(opts)}", flush=True)
    clock = make_clock(device)

    dec_ids = make_input_ids(tok, args.batch, args.ctx, device, TEXT_FILE)
    prompt = make_input_ids(tok, 1, args.prompt_len, device, LONG_TEXT_FILE)
    dec_opts = decoder_args(opts)
    dec = GraphDecoder(model, args.batch, args.ctx + args.pre + args.steps + 1, **dec_opts)
    new = ChunkedDecoder(model, 1, args.prompt_len + 1, **dec_opts)

    job = os.environ.get("SLURM_JOB_ID", "local")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": args.model_id, "opts": sorted(opts), "job": job, "prompt_len": args.prompt_len,
            "chunks": chunks, "batch": args.batch, "ctx": args.ctx, "pre": args.pre, "steps": args.steps,
            "warmup": args.warmup, "repeats": args.repeats,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    result = {"meta": meta, "prefill_only": [], "scenarios": [], "gemm_ms": None, "piggyback": []}

    def save():
        (out / f"chunked_{job}.json").write_text(json.dumps(result, indent=1))

    # 1. cost of chunking alone
    for chunk in [None] + chunks:
        runs = [prefill_only(new, prompt, chunk, clock) for _ in range(args.warmup + args.repeats)][args.warmup:]
        totals = [sum(times) for times, _ in runs]
        result["prefill_only"].append({"chunk": chunk, "total_ms": summarize(ms(totals)),
                                       "chunk_ms": [statistics.median(c) * 1e3 for c in zip(*(t for t, _ in runs))],
                                       "first_token": runs[-1][1].item()})
        print(f"prefill only  chunk {chunk}: {statistics.median(totals) * 1e3:.1f} ms", flush=True)
        save()

    # 2. a prompt arrives while the decoders run
    dec.prefill(dec_ids)
    if dec.use_graph:
        dec.capture()
    ref = None
    for mode, chunk in [("mono", None)] + [(m, c) for c in chunks for m in ("interleave", "hybrid")]:
        runs = [scenario(dec, new, dec_ids, prompt, mode, chunk, args.steps, args.pre, clock)
                for _ in range(args.warmup + args.repeats)][args.warmup:]
        n = 1 if chunk is None else -(-args.prompt_len // chunk)
        s = {"mode": mode, "chunk": chunk, "prefill_iters": n,
             **summarize_runs(runs, n, args.batch, args.steps, args.prompt_len),
             "raw_gaps_ms": [ms(r["gaps"]) for r in runs], "first_token": runs[-1]["first"].item()}
        if ref is None:
            ref = runs[-1]
        # bf16 with different kernels, so this is reported, not asserted
        s["same_first_token_as_mono"] = bool(torch.equal(runs[-1]["first"], ref["first"]))
        s["decoder_tokens_same_as_mono"] = (runs[-1]["tokens"] == ref["tokens"]).float().mean().item()
        result["scenarios"].append(s)
        print(f"{mode:10s} chunk {chunk}: ttft {s['ttft_ms']['median']:.1f} ms  tbt max {s['tbt_max_ms']:.1f}"
              f" p99 {s['tbt_p99_ms']:.1f} median {s['tbt_median_ms']:.1f} ms  {s['tok_s']:.0f} tok/s"
              f"  same first token {s['same_first_token_as_mono']}", flush=True)
        save()

    # 3. what piggybacking costs: hybrid iteration vs the chunk alone vs a separate decode step
    step_ms = statistics.median(g for s in result["scenarios"] if s["mode"] == "mono"
                                for run in s["raw_gaps_ms"] for g in run[1:])
    for chunk in chunks:
        alone = next(r for r in result["prefill_only"] if r["chunk"] == chunk)
        hyb = next(s for s in result["scenarios"] if s["mode"] == "hybrid" and s["chunk"] == chunk)
        chunk_ms = alone["total_ms"]["median"] / len(alone["chunk_ms"])
        hyb_ms = hyb["tbt_during_prefill_ms"]["mean"]
        result["piggyback"].append({"chunk": chunk, "chunk_ms": chunk_ms, "hybrid_ms": hyb_ms,
                                    "decode_step_ms": step_ms, "marginal_ms": hyb_ms - chunk_ms,
                                    "marginal_vs_step": (hyb_ms - chunk_ms) / step_ms})

    # 4. linear layers at M = chunk + k decode rows (tile / wave quantization)
    rows = sorted({c + k for c in chunks for k in GEMM_EXTRA} | {k for k in GEMM_EXTRA if k} | {args.batch})
    result["gemm_ms"] = gemm_sweep(model, rows, args.gemm_iters, clock)
    meta["total_s"] = time.perf_counter() - t0
    save()

    print(f"\n{'chunk':>6s} {'chunk ms':>9s} {'hybrid ms':>9s} {'+decode':>8s} {'step ms':>8s}"
          f" | GEMM ms/fwd at M = C, C+1, C+8, C+16, C+64")
    g = result["gemm_ms"]
    for r in result["piggyback"]:
        c = r["chunk"]
        print(f"{c:6d} {r['chunk_ms']:9.1f} {r['hybrid_ms']:9.1f} {r['marginal_ms']:8.2f} {r['decode_step_ms']:8.1f}"
              f" | " + " ".join(f"{g[c + k]:.2f}" for k in GEMM_EXTRA))
    print(f"GEMM ms/fwd alone: " + " ".join(f"M={k}:{g[k]:.2f}" for k in sorted({*GEMM_EXTRA, args.batch} - {0})))
    print(f"wrote {out}/chunked_{job}.json ({meta['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
