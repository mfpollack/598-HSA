import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, decode_run, make_runner, parse_opts, setup_runner, sync, timed_prefill
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.workload import TEXT_FILE, make_input_ids

CONFIGS = [("prefill", 1, 2048, 1), ("decode", 1, 512, 128), ("decode", 8, 512, 128)]
RUNNER_OPTS = {"static", "graph", "mask", "slots", "rope"}


class Nvml:
    def __init__(self, device):
        try:
            import pynvml
            pynvml.nvmlInit()
        except Exception as e:
            raise SystemExit(f"NVML unavailable ({e}); pip install nvidia-ml-py, or use --fake-energy")
        self.nv = pynvml
        # NVML ignores CUDA_VISIBLE_DEVICES, so find our GPU by uuid
        uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid)
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        self.h = next((h for h in handles if pynvml.nvmlDeviceGetUUID(h) == uuid), None)
        if self.h is None:
            raise SystemExit(f"no NVML device with uuid {uuid}")
        self.get_reasons = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons",
                                   pynvml.nvmlDeviceGetCurrentClocksThrottleReasons)

    def energy_j(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1e3

    def reasons(self):
        return self.get_reasons(self.h)

    def reason_names(self, mask):
        names = {getattr(self.nv, k): k.replace("nvmlClocksEventReason", "").replace("nvmlClocksThrottleReason", "")
                 for k in dir(self.nv) if k.startswith(("nvmlClocksEventReason", "nvmlClocksThrottleReason"))
                 and not k.endswith(("All", "None"))}
        return sorted({n for bit, n in names.items() if isinstance(bit, int) and bit and mask & bit == bit})

    def state(self):
        nv, h = self.nv, self.h
        return {"sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                "mem_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
                "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                "power_limit_w": nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3}


class FakeMeter:
    # CPU testing only: pretends the device draws a constant 100 W
    def energy_j(self):
        return time.perf_counter() * 100.0

    def reasons(self):
        return 0

    def reason_names(self, mask):
        return []

    def state(self):
        return {}


def measure(meter, device, run, tokens_per_run, min_s):
    # repeat run() until min_s has passed; energy is the counter delta over the whole loop
    reasons, runs = 0, 0
    sync(device)
    e0, t0 = meter.energy_j(), time.perf_counter()
    while True:
        run()
        runs += 1
        reasons |= meter.reasons()
        if time.perf_counter() - t0 >= min_s:
            break
    sync(device)
    t, e = time.perf_counter() - t0, meter.energy_j() - e0
    tokens = runs * tokens_per_run
    return {"runs": runs, "time_s": t, "energy_j": e, "tokens": tokens, "j_per_token": e / tokens,
            "avg_w": e / t, "tok_s": tokens / t, "reasons": reasons, **meter.state()}


def bench_config(model, tok, device, opts, cfg, meter, trials, min_s):
    mode, batch, seq_len, new_tokens = cfg
    ids = make_input_ids(tok, batch, seq_len, device, TEXT_FILE)
    runner = make_runner(model, opts, batch, seq_len + new_tokens)
    if mode == "prefill":
        def run():
            timed_prefill(runner, ids)
        tokens = batch * seq_len
    else:
        setup_runner(runner, ids)

        def run():
            decode_run(runner, ids, new_tokens)
        tokens = batch * new_tokens
    run()
    return [measure(meter, device, run, tokens, min_s) for _ in range(trials)]


def summary(trials, idle_w):
    med = {k: statistics.median(t[k] for t in trials)
           for k in ("time_s", "energy_j", "j_per_token", "avg_w", "tok_s")}
    med["dyn_j_per_token"] = statistics.median((t["energy_j"] - idle_w * t["time_s"]) / t["tokens"] for t in trials)
    return med


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--opt", nargs="+", default=["baseline", "fused,static,graph"],
                   help="variants, least to most optimized; 'baseline' means no opts")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=5.0)
    p.add_argument("--idle-seconds", type=float, default=2.0)
    p.add_argument("--fake-energy", action="store_true")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = p.parse_args(argv)

    device = torch.device(args.device)
    variants = [(v, parse_opts("" if v == "baseline" else v)) for v in args.opt]
    t0 = time.perf_counter()
    model, tok = load_model(args.device, getattr(torch, args.dtype), args.model,
                            REVISION if args.model == MODEL_ID else None)
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    meter = FakeMeter() if args.fake_energy else Nvml(device)

    sync(device)
    e0 = meter.energy_j()
    time.sleep(args.idle_seconds)
    idle_w = (meter.energy_j() - e0) / args.idle_seconds
    print(f"idle {idle_w:.1f} W", flush=True)

    job = os.environ.get("SLURM_JOB_ID", "local")
    meta = {"model": args.model, "job": job, "idle_w": idle_w, "fake_energy": args.fake_energy,
            "trials": args.trials, "min_seconds": args.min_seconds, "configs": CONFIGS,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", **meter.state()}
    results = []
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    applied = set()
    for name, opts in variants:
        patches = opts - RUNNER_OPTS
        if applied - patches:
            raise SystemExit(f"{name} lacks {sorted(applied - patches)}, which an earlier variant already patched in")
        apply_opts(model, patches - applied)
        applied |= patches
        for cfg in CONFIGS:
            trials = bench_config(model, tok, device, opts, cfg, meter, args.trials, args.min_seconds)
            mask = 0
            for t in trials:
                mask |= t["reasons"]
            results.append({"variant": name, "mode": cfg[0], "batch": cfg[1], "seq_len": cfg[2],
                            "new_tokens": cfg[3], "trials": trials, "median": summary(trials, idle_w),
                            "reasons": meter.reason_names(mask)})
            r = results[-1]
            print(f"{name:20s} {cfg[0]:7s} b{cfg[1]} s{cfg[2]}  {r['median']['j_per_token']:.4f} J/tok"
                  f"  {r['median']['avg_w']:.0f} W  {r['reasons']}", flush=True)
            (out / f"energy_{job}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))

    print(f"\n{'variant':20s} {'config':16s} {'J/tok':>8s} {'dyn J/tok':>9s} {'tok/s':>8s} {'avg W':>6s} {'trials':>6s}")
    for r in results:
        m = r["median"]
        cfg = f"{r['mode']} b{r['batch']} s{r['seq_len']}"
        print(f"{r['variant']:20s} {cfg:16s} {m['j_per_token']:8.4f} {m['dyn_j_per_token']:9.4f}"
              f" {m['tok_s']:8.1f} {m['avg_w']:6.0f} {len(r['trials']):6d}")
    print(f"wrote {out}/energy_{job}.json ({time.perf_counter() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
