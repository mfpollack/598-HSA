# reads the per-thread scope dumps from xtrace_run.py and prints phase times and how the CTAs were scheduled
# usage: python xtrace_analyze.py results/xtrace_<job>_rmsnorm_r1 results/xtrace_<job>_rmsnorm_r512
import json
import statistics
import sys
from collections import defaultdict

NAMES = {1: "load", 2: "math", 3: "store"}
THREADS = 256  # num_warps=8


def analyze(path):
    recs = json.load(open(path))
    start, dur = {}, defaultdict(list)
    cta_start, cta_end = defaultdict(lambda: float("inf")), defaultdict(int)
    t0 = min(r["payload"] for r in recs)  # %globaltimer, ns
    for r in recs:
        key = (r["global_tid"], r["name_id"])
        cta = r["global_tid"] // THREADS
        if r["type_id"] == 1:
            start[key] = r["payload"]
            if r["name_id"] == 1:
                cta_start[cta] = min(cta_start[cta], r["payload"] - t0)
        else:
            dur[r["name_id"]].append(r["payload"] - start.pop(key))
            if r["name_id"] == 3:
                cta_end[cta] = max(cta_end[cta], r["payload"] - t0)
    print(path)
    for n, v in sorted(dur.items()):
        v.sort()
        print(f"  {NAMES[n]:6s} median {statistics.median(v) / 1e3:7.2f} us  p10 {v[len(v) // 10] / 1e3:7.2f}  p90 {v[9 * len(v) // 10] / 1e3:7.2f}")
    span = max(cta_end.values())
    events = sorted([(t, 1) for t in cta_start.values()] + [(t, -1) for t in cta_end.values()])
    cur = most = 0
    for _, k in events:
        cur += k
        most = max(most, cur)
    first = sum(1 for t in cta_start.values() if t < 0.05 * span)
    print(f"  {len(cta_start)} CTAs, span {span / 1e3:.1f} us (traced), at most {most} running at once, {first} started in the first 5%")


for p in sys.argv[1:]:
    analyze(p)
