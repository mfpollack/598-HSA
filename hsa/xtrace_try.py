import json
import os
import sys
import time
import traceback

import torch
import triton
import triton.language as tl

from gwatch.cuda import trace as gwt
from gwatch.cuda.trace.triton import scope_end, scope_start

out = {"gpu": torch.cuda.get_device_name(0), "steps": {}}


def step(name, fn):
    t0 = time.time()
    try:
        res = fn()
        out["steps"][name] = {"ok": True, "result": res, "s": round(time.time() - t0, 1)}
        print(f"[ok] {name}: {str(res)[:800]}", flush=True)
    except Exception as e:
        out["steps"][name] = {"ok": False, "error": repr(e), "trace": traceback.format_exc()[-1500:]}
        print(f"[fail] {name}: {e!r}", flush=True)


# copy of our fused post-norm + residual kernel (olmo_bench/kernels.py) with trace scopes added
@triton.jit
def rmsnorm_traced(x_ptr, w_ptr, res_ptr, out_ptr, eps, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    scope_start(1)
    x = tl.load(x_ptr + row * N + cols).to(tl.float32)
    w = tl.load(w_ptr + cols).to(tl.float32)
    r = tl.load(res_ptr + row * N + cols).to(tl.float32)
    scope_end(1)
    scope_start(2)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    y = (w * (x * rstd)).to(tl.bfloat16).to(tl.float32) + r
    scope_end(2)
    scope_start(3)
    tl.store(out_ptr + row * N + cols, y.to(tl.bfloat16))
    scope_end(3)


def run_rmsnorm(rows):
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    o = torch.empty_like(x)
    return lambda: rmsnorm_traced[(rows,)](x, w, r, o, 1e-6, N=4096, num_warps=8)


def trace_rmsnorm(rows):
    res = gwt.do_trace(run_rmsnorm(rows), warmup=5, rep=20, kernel_name_pattern="rmsnorm_traced",
                       name_id_map={1: "load", 2: "math", 3: "store"}, dump_path=f"results/xtrace_rmsnorm_r{rows}")
    return [{k: (v if isinstance(v, (int, float, str)) else str(v)[:300]) for k, v in r.items()} if isinstance(r, dict) else str(r)[:300]
            for r in res]


def gemm_launches(m):
    x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
    w_gate = torch.randn(11008, 4096, device="cuda", dtype=torch.bfloat16)
    w_gu = torch.randn(22016, 4096, device="cuda", dtype=torch.bfloat16)
    w_q = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    w_qkv = torch.randn(12288, 4096, device="cuda", dtype=torch.bfloat16)
    res = {}
    for name, w in [("q 4096", w_q), ("qkv 12288", w_qkv), ("gate 11008", w_gate), ("gate_up 22016", w_gu)]:
        ks = gwt.do_trace_kernel_launch_sequence(lambda: torch.nn.functional.linear(x, w))
        res[name] = [{"kernel": k["prototype"][:90], "grid": k["grid_dim"], "block": k["block_dim"],
                      "ctas": k["grid_dim"][0] * k["grid_dim"][1] * k["grid_dim"][2]} for k in ks]
    return res


os.makedirs("results", exist_ok=True)
step("import + device", lambda: {"torch": torch.__version__, "triton": triton.__version__,
                                 "sm": torch.cuda.get_device_capability(0)})
step("gemm launch grids m=512", lambda: gemm_launches(512))
step("gemm launch grids m=1", lambda: gemm_launches(1))
step("trace rmsnorm rows=512", lambda: trace_rmsnorm(512))
step("trace rmsnorm rows=1", lambda: trace_rmsnorm(1))
job = os.environ.get("SLURM_JOB_ID", "local")
with open(f"results/xtrace_{job}.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print("wrote", f"results/xtrace_{job}.json")
sys.exit(0)
