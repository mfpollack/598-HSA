import argparse
import time

import torch

from olmo_bench.benchmark import TUNABLE_CSV, apply_opts, parse_opts
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import DRAFT_LEVELS, apply_draft_opts
from spec_bench import APE_OPTS, DRAFT_ID

# TunableOp tuning of the GEMM shapes the speculative study adds: target forwards of batch x k rows
# (verify blocks, lockstep batches) and the "full" draft step at each batch. Run with
#   OLMO_TUNABLE_CSV=<copy of the APE csv> OLMO_TUNABLE_TUNE=1
# so the APE shapes are read and only the missing ones get tuned. A plain forward of (b, k) tokens
# runs the same GEMMs (M = b * k rows) as a verify of k tokens at batch b.


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--batches", default="1,2,4,8")
    p.add_argument("--rows", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    batches = [int(x) for x in args.batches.split(",")]
    rows = [int(x) for x in args.rows.split(",")]
    t0 = time.perf_counter()
    target, _ = load_model(args.device, torch.bfloat16, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, torch.bfloat16, args.draft, None)
    apply_opts(target, parse_opts(APE_OPTS))
    apply_draft_opts(draft, parse_opts(DRAFT_LEVELS["full"]))
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    seen = set()
    for b in batches:
        for k in rows:
            if b * k in seen:
                continue
            seen.add(b * k)
            t = time.perf_counter()
            target(input_ids=torch.randint(0, 50000, (b, k), device=args.device), use_cache=False)
            print(f"target M={b * k}: {time.perf_counter() - t:.1f} s", flush=True)
        draft(input_ids=torch.randint(0, 50000, (b, 1), device=args.device), use_cache=False)
    torch.cuda.synchronize()
    # TunableOp writes the csv when the process exits
    print(f"tuned in {time.perf_counter() - t0:.0f} s, csv is written at exit: {TUNABLE_CSV}")


if __name__ == "__main__":
    main()
