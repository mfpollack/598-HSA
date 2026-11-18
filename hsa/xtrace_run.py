# second Xtrace attempt: same gwatch-cu128 0.0.3, but with the hardcoded /var/gwatch path
# swapped for /tmp/gwatch (see xtrace.sbatch). Each step is independent so one failure
# doesn't hide the others.
import json
import os
import re
import sys
import time
import traceback

import torch
import triton
import triton.language as tl

from gwatch.cuda import profile as gw_profile
from gwatch.cuda import trace as gwt
from gwatch.cuda.trace.triton import scope_end, scope_start

out = {"gpu": torch.cuda.get_device_name(0), "steps": {}}
JOB = os.environ.get("SLURM_JOB_ID", "local")
DUMP = f"results/xtrace_{JOB}"


def short(x, n=600):
    return x if isinstance(x, (int, float, bool)) or x is None else str(x)[:n]


def step(name, fn):
    t0 = time.time()
    try:
        res = fn()
        out["steps"][name] = {"ok": True, "result": res, "s": round(time.time() - t0, 1)}
        print(f"[ok] {name}: {str(res)[:600]}", flush=True)
    except Exception as e:
        out["steps"][name] = {"ok": False, "error": repr(e), "trace": traceback.format_exc()[-2000:]}
        print(f"[fail] {name}: {e!r}", flush=True)


def summarize(res):
    return [{k: short(v) for k, v in r.items()} if isinstance(r, dict) else short(r) for r in res]


# our fused post-norm + residual kernel (olmo_bench/kernels.py) with trace scopes around each phase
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


def trace_rmsnorm(rows):
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    o = torch.empty_like(x)
    fn = lambda: rmsnorm_traced[(rows,)](x, w, r, o, 1e-6, N=4096, num_warps=8)
    res = gwt.do_trace(fn, warmup=5, rep=20, kernel_name_pattern="rmsnorm_traced",
                       name_id_map={1: "load", 2: "math", 3: "store"}, dump_path=f"{DUMP}_rmsnorm_r{rows}")
    return summarize(res)


# merged weights from the APE stack: qkv (12288) and gate_up (22016), plus o/down shapes
SHAPES = {"qkv": (12288, 4096), "o": (4096, 4096), "gate_up": (22016, 4096), "down": (4096, 11008)}


def gemm_fn(m, name):
    n, k = SHAPES[name]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    return lambda: torch.nn.functional.linear(x, w)


def gemm_grids():
    # launch grid of each GEMM: decode (m=1), speculative verify sizes (2..9), prefill (512, 2048)
    res = {}
    for m in [1, 2, 4, 6, 9, 512, 2048]:
        for name in SHAPES:
            fn = gemm_fn(m, name)
            ms = triton.testing.do_bench(fn, warmup=10, rep=50)
            ks = gwt.do_trace_kernel_launch_sequence(fn)
            res[f"{name} m={m}"] = {"ms": round(ms, 4), "kernels": [
                {"kernel": k["prototype"][:100], "grid": k["grid_dim"], "block": k["block_dim"],
                 "ctas": k["grid_dim"][0] * k["grid_dim"][1] * k["grid_dim"][2]} for k in ks]}
    return res


def sass_points(fn):
    # find the GEMM kernel's first instruction and its EXIT instructions to time each CTA
    pc = gw_profile.ProfileContext()
    pc.start_tracing_kernel_launch()
    fn()
    torch.cuda.synchronize()
    kernels = pc.stop_tracing_kernel_launch()
    proto = kernels[-1].definition.mangled_prototype
    kdef = pc.get_kernel_def_sass_by_name(proto)
    instrs = sorted(kdef.map_pc_to_instruction.items())
    exits = [p for p, i in instrs if re.search(r"\bEXIT\b", i.str())]
    points = [(instrs[0][0], "SCOPE_START", "cta")] + [(p, "SCOPE_END", "cta") for p in exits]
    return proto, points, len(instrs)


def trace_gemm(m, name):
    fn = gemm_fn(m, name)
    proto, points, n = sass_points(fn)
    res = gwt.do_trace(fn, warmup=5, rep=20, kernel_name_pattern=re.escape(proto), dsl="cuda",
                       instrumentation_level="sass", sass_trace_points=points,
                       dump_path=f"{DUMP}_gemm_{name}_m{m}")
    return {"kernel": proto[:120], "instructions": n, "points": len(points), "trace": summarize(res)}


os.makedirs("results", exist_ok=True)
step("import + device", lambda: {"torch": torch.__version__, "triton": triton.__version__,
                                 "sm": torch.cuda.get_device_capability(0),
                                 "tmp_gwatch_writable": os.access("/tmp", os.W_OK)})
step("trace rmsnorm rows=512", lambda: trace_rmsnorm(512))
step("trace rmsnorm rows=1", lambda: trace_rmsnorm(1))
step("gemm launch grids", gemm_grids)
step("sass trace gate_up m=512", lambda: trace_gemm(512, "gate_up"))
step("sass trace qkv m=512", lambda: trace_gemm(512, "qkv"))
step("sass trace qkv m=9", lambda: trace_gemm(9, "qkv"))
with open(f"results/xtrace_{JOB}.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print("wrote", f"results/xtrace_{JOB}.json")
sys.exit(0)
