import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spec_deep import GAMMAS, expected_tokens
from stats import boot_ci, fmt

# Tables and figures for the follow-up experiments (spec_deep.py, jobs J10-J13). CPU only.
# usage: python spec_deep_analyze.py   (reads the newest results/spec_deep_<what>_<job>.json of each kind,
# J2 and J3 for comparison; writes figs/d1_* d2_* d4_* d5_*). Any missing kind is skipped.

HERE = Path(__file__).parent
BW = 696e9  # A40 peak DRAM bandwidth, bytes/s
COLOR = {"eager": "#ec4647", "fused": "#f2a600", "graph": "#00b894", "full": "#257de0", "self": "#ec4647",
         "1b": "#257de0"}
DOMAIN_COLORS = ["#257de0", "#ec4647", "#00b894", "#f2a600", "#8e5ad6", "#2fb3c8", "#d35fa6", "#7a7a7a"]
GRAY, LIGHT = "#666666", "#bbbbbb"
TYPES = ["word_start", "continuation", "digit", "punct", "space", "newline"]
EDGES = np.linspace(0, 1, 11)
# bytes per layer of the merged qkv + gate_up weights. With the qkv/gateup merge, q/k/v and gate/up are
# views of the merged weight but separate Parameters, so bytes_per_step counts these bytes twice.
MERGED = {"1b": (3 * 2048 * 2048 + 2 * 2048 * 8192) * 2, "7b": (3 * 4096 * 4096 + 2 * 4096 * 11008) * 2}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100})


def latest(res, what):
    found = sorted(res.glob(f"spec_deep_{what}_*.json"))
    return json.loads(found[-1].read_text()) if found else None


def save(fig, figs, name):
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(figs / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {figs.name}/{name}.png/.pdf")


def table(title, head, rows):
    print(f"\n## {title}")
    print(" | ".join(head))
    for r in rows:
        print(" | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r))


def unmerge_bytes(cost):
    # drop the double-counted merged weights: full-level 1B cuts, self drafts and the target (always full)
    def fix(b, n):
        return dict(b, layers=b["layers"] - n, total=b["total"] - n)
    for c in cost["cost"]:
        if c["kind"] == "self":
            c["bytes"] = fix(c["bytes"], c["layers"] * MERGED["7b"])
        elif c["level"] == "full":
            c["bytes"] = fix(c["bytes"], c["layers"] * MERGED["1b"])
    cost["target_bytes"] = fix(cost["target_bytes"], cost["meta"]["target_layers"] * MERGED["7b"])


def j3_costs(cost):
    # b1 / 512 context: target step, verify by k, draft step by level (ms)
    t = [r for r in cost["timing"] if r["batch"] == 1 and r["context"] == 512]
    return {"target": next(r["median_ms"] for r in t if r["phase"] == "target"),
            "verify": {r["k"]: r["median_ms"] for r in t if r["phase"] == "verify"},
            "draft": {r["level"]: r["median_ms"] for r in t if r["phase"] == "draft"}}


def sim_rounds(match, conf, gmax, thr):
    # (guesses, accepted) per round over one teacher-forced continuation. The draft always makes one guess
    # and keeps going while its last guess had top-1 prob >= thr, up to gmax. thr = 0 is fixed gamma.
    # After a wrong guess the real draft sees its own wrong prefix; we use the true-prefix conf there.
    n, i, out = len(match), 1, []
    while i < n:
        m = 1
        while m < gmax and i + m < n and conf[i + m - 1] >= thr:
            m += 1
        a = 0
        while a < m and match[i + a]:
            a += 1
        out.append((m, a))
        i += a + 1
    return out


def sim_speedup(prompts, gmax, thr, td, tv, t_target):
    # round = m draft steps + one verify of gmax + 1 rows (+ a catch-up step when all m were right)
    ms = tok = 0.0
    for match, conf in prompts:
        for m, a in sim_rounds(match, conf, gmax, thr):
            ms += m * td + tv[gmax + 1] + (a == m) * td
        tok += len(match) - 1
    return t_target * tok / ms


def model_speedup(c, a, g, v=1.03):
    # iid model with the catch-up step, in target steps
    e = g + 1.0 if a >= 1 else (1 - a ** (g + 1)) / (1 - a)
    return e / (g * c + v + a ** g * c)


def median(xs):
    return statistics.median(xs) if xs else float("nan")


def d1_d2(cost, acc, j3, figs):
    tt = cost["target_ms"]
    tv = {int(k): v for k, v in cost["verify_ms"].items()}
    tv_j3 = j3["verify"]
    alpha = {n: x["alpha"] for n, x in acc["domains"]["all"].items()} if acc else {}
    prompts = {}
    if acc:
        for n in acc["domains"]["all"]:
            prompts[n] = [(r["drafts"][n]["match"], r["drafts"][n]["conf"]) for r in acc["prompts"]]
    rows = []
    for c in cost["cost"]:
        b = c["bytes"]
        pred = max((sim_speedup(prompts[c["draft"]], g, 0, c["median_ms"], tv_j3, j3["target"]), g)
                   for g in range(1, 8)) if c["draft"] in prompts else (float("nan"), None)
        e2e = [r for r in cost["rows"] if r["draft"] == c["draft"] and r["level"] == c["level"]]
        meas = max(((median([r["speedup"] for r in e2e if r["gamma"] == g]), g)
                    for g in sorted({r["gamma"] for r in e2e})), default=(float("nan"), None))
        rows.append([c["draft"], c["level"], c["median_ms"], c["c"], b["total"] / 1e9, b["lm_head"] / b["total"],
                     b["total"] / BW * 1e3, b["total"] / c["median_ms"] / 1e6, alpha.get(c["draft"], float("nan")),
                     pred[0], str(pred[1]), meas[0], str(meas[1])])
    table("D1/D2 draft size vs cost (step at %d context; pred = J10 acceptance + measured cost, best gamma <= 7)"
          % cost["context"],
          ["draft", "level", "step ms", "c", "GB/step", "lm_head share", "floor ms", "GB/s", "alpha",
           "pred speedup", "pred gamma", "meas speedup", "meas gamma"], rows)
    table("target", ["step ms", "GB/step", "floor ms", "GB/s"],
          [[tt, cost["target_bytes"]["total"] / 1e9, cost["target_bytes"]["total"] / BW * 1e3,
            cost["target_bytes"]["total"] / tt / 1e6]])

    # d1_size: truncated 1B, c / alpha / speedup vs layers
    trunc = [r for r in rows if r[0].startswith("1b_")]
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.8))
    for level in dict.fromkeys(r[1] for r in trunc):
        pts = sorted((int(r[0][3:]), r) for r in trunc if r[1] == level)
        n = [p[0] for p in pts]
        ax[0].plot(n, [p[1][3] for p in pts], "o-", color=COLOR[level], lw=2, ms=5, label=level)
        top = pts[-1]
        ax[0].plot(n, [top[1][3] * x / top[0] for x in n], "--", color=COLOR[level], lw=0.8,
                   label=f"{level}, ∝ layers")
        ax[2].plot(n, [p[1][9] for p in pts], "o-", color=COLOR[level], lw=2, ms=5, label=f"{level} (est.)")
        if any(not np.isnan(p[1][11]) for p in pts):
            ax[2].plot(n, [p[1][11] for p in pts], "D", color=COLOR[level], mfc="white", ms=6,
                       label=f"{level} measured")
    na = sorted((int(k[3:]), v) for k, v in alpha.items() if k.startswith("1b_"))
    if na:
        ax[1].plot([x for x, _ in na], [v for _, v in na], "o-", color=GRAY, lw=2, ms=5)
    ax[0].set(xlabel="1B layers kept", ylabel="c = draft step / target step", title="(a) draft cost")
    ax[1].set(xlabel="1B layers kept", ylabel="alpha (greedy, teacher forced)", title="(b) acceptance", ylim=(0, 1))
    ax[2].axhline(1, color=LIGHT, lw=0.8)
    ax[2].set(xlabel="1B layers kept", ylabel="best speedup", title="(c) speedup")
    for a in ax:
        a.set_xticks([4, 8, 12, 16])
    ax[0].legend(fontsize=7, loc="lower right")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, figs, "d1_size")

    # d1_bytes: bytes per step by part, and measured time vs the bandwidth floor
    # the highest 1B level measured (full on the GPU) and the self drafts
    shown = [c["level"] for c in cost["cost"] if c["kind"] == "trunc"][-1:] + ["full"]
    fullc = [c for c in cost["cost"] if c["level"] in shown]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [1.4, 1]})
    names = [c["draft"] for c in fullc] + ["target"]
    parts = [c["bytes"] for c in fullc] + [cost["target_bytes"]]
    bottom = np.zeros(len(names))
    for key, col in zip(["layers", "kv", "lm_head", "other"], ["#257de0", "#00b894", "#ec4647", "#bbbbbb"]):
        vals = np.array([p[key] for p in parts]) / 1e9
        ax[0].bar(names, vals, bottom=bottom, color=col, label=key, edgecolor="white", linewidth=1)
        bottom += vals
    ax[0].set(ylabel="GB read per step (est.)", title="(a) bytes per decode step")
    ax[0].tick_params(axis="x", rotation=45)
    ax[0].legend(fontsize=7)
    for c in fullc:
        col = COLOR["self"] if c["kind"] == "self" else COLOR["1b"]
        ax[1].plot(c["bytes"]["total"] / 1e9, c["median_ms"], "o", color=col, ms=7)
        up = c["kind"] != "self"
        ax[1].annotate(c["draft"], (c["bytes"]["total"] / 1e9, c["median_ms"]), fontsize=7,
                       xytext=(-5, 4) if up else (6, -8), ha="right" if up else "left", textcoords="offset points")
    x = np.linspace(0, max(b["total"] for b in parts) / 1e9 * 1.05, 50)
    ax[1].plot(x, x / BW * 1e12, "--", color=GRAY, lw=0.8, label="peak bandwidth floor")
    ax[1].plot(cost["target_bytes"]["total"] / 1e9, tt, "s", color="black", ms=7, label="7B target step")
    ax[1].set(xlabel="GB read per step (est.)", ylabel="measured step (ms)", title="(b) time vs bytes (full level)",
              xlim=(0, None), ylim=(0, None))
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, figs, "d1_bytes")

    # d2_self_spec: every draft on the (c, alpha) plane with model iso-speedup lines, and measured speedup vs gamma
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    cs, al = np.linspace(0.02, 0.9, 120), np.linspace(0.02, 0.99, 120)
    v = tv_j3[4] / j3["target"]
    S = np.array([[max(model_speedup(c, a, g, v) for g in range(1, 8)) for c in cs] for a in al])
    cl = ax[0].contour(cs, al, S, levels=[0.8, 1, 1.25, 1.5, 2], colors=[LIGHT], linewidths=0.8)
    ax[0].clabel(cl, fmt="%.2gx", fontsize=7)
    for c in cost["cost"]:
        if c["level"] not in shown or c["draft"] not in alpha:
            continue
        col = COLOR["self"] if c["kind"] == "self" else COLOR["1b"]
        ax[0].plot(c["c"], alpha[c["draft"]], "o", color=col, ms=7)
        ax[0].annotate(c["draft"], (c["c"], alpha[c["draft"]]), fontsize=7, xytext=(3, 4), textcoords="offset points",
                       rotation=40)
    ax[0].plot([], [], "o", color=COLOR["1b"], label="1B, first n layers")
    ax[0].plot([], [], "o", color=COLOR["self"], label="7B, first k layers (self)")
    ax[0].set(xlabel="c = draft step / target step", ylabel="alpha (greedy)", title="(a) drafts vs model speedup",
              xlim=(0, 0.9), ylim=(0, 1))
    ax[0].legend(fontsize=7, loc="center right")
    by = defaultdict(list)
    for r in cost["rows"]:
        by[r["draft"], r["gamma"]].append(r["speedup"])
    for name in dict.fromkeys(r["draft"] for r in cost["rows"]):
        gs = sorted(g for n, g in by if n == name)
        kind = "self" if name.startswith("self") else "1b"
        k = int(name.split("_")[1])
        ax[1].plot(gs, [median(by[name, g]) for g in gs], "o-" if kind == "self" else "s--", color=COLOR[kind],
                   lw=1 + k / 16, ms=4, alpha=0.4 + 0.6 * k / max(16, k), label=name)
        ax[1].set_xticks(gs)
    ax[1].axhline(1, color=LIGHT, lw=0.8)
    ax[1].set(xlabel="gamma", ylabel="median speedup (measured)", title="(b) end to end")
    if cost["rows"]:
        ax[1].legend(fontsize=6, ncol=2, loc="center right", bbox_to_anchor=(1, 0.6))
    fig.tight_layout()
    save(fig, figs, "d2_self_spec")


def greedy_expected(acc, name, domain):
    rows = [r for r in acc["prompts"] if domain in ("all", r["domain"])]
    e = [[expected_tokens(r["drafts"][name]["match"], g) for r in rows] for g in GAMMAS]
    return [statistics.mean(x[0] for x in eg) for eg in e], [statistics.mean(x[1] for x in eg) for eg in e]


def predicted(e, p_all, td, tv, t_target):
    # best speedup over gamma 1-7 from tokens per round and the chance all guesses were accepted
    return max(e[g - 1] * t_target / (g * td + tv[g + 1] + p_all[g - 1] * td) for g in range(1, 8))


def whole_1b(names):
    # the untruncated 1B draft (1b_16 on the real model)
    return max((n for n in names if n.startswith("1b_")), key=lambda n: int(n[3:]))


def d4(sample, acc, j3, figs, name):
    temps = sorted({s["temperature"] for s in sample["summary"]})
    domains = [d for d in dict.fromkeys(s["domain"] for s in sample["summary"]) if d != "all"] + ["all"]
    td = j3["draft"].get("full")
    rows, pred = [], defaultdict(dict)
    for d in domains:
        line = [d]
        if acc:
            e, p_all = greedy_expected(acc, name, d)
            x = acc["domains"][d][name] if d in acc["domains"] else None
            line += [x["alpha"] if x else float("nan"), e[3]]
            pred["greedy"][d] = predicted(e, p_all, td, j3["verify"], j3["target"]) if td else float("nan")
        for t in temps:
            s = next(s for s in sample["summary"] if s["temperature"] == t and s["domain"] == d and s["draft"] == name)
            line += [s["beta"], s["tokens_per_round"][3]]
            pred[t][d] = predicted(s["tokens_per_round"], s["all_accepted"], td, j3["verify"], j3["target"]) \
                if td else float("nan")
        rows.append(line + [pred[k][d] for k in pred])
    head = ["domain"] + (["greedy alpha", "greedy E(4)"] if acc else [])
    head += [x for t in temps for x in (f"beta T={t}", f"E(4) T={t}")] + [f"est. speedup {k}" for k in pred]
    table(f"D4 sampling vs greedy, draft {name} (E from per-position products; speedup with J3 full costs)",
          head, rows)
    for t in temps:
        table(f"D4 beta at T={t}, all drafts", ["draft", "beta", "E(4)"],
              [[s["draft"], s["beta"], s["tokens_per_round"][3]] for s in sample["summary"]
               if s["temperature"] == t and s["domain"] == "all"])

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3))
    keys = (["greedy"] if acc else []) + temps
    width = 0.8 / len(keys)
    cols = ["#1f4e79", "#257de0", "#9cc3f0", "#d6e6fa"]
    x = np.arange(len(domains))
    for i, k in enumerate(keys):
        if k == "greedy":
            vals = [rows[j][1] for j in range(len(domains))]
            label = "greedy alpha"
        else:
            vals = [next(s["beta"] for s in sample["summary"] if s["temperature"] == k and s["domain"] == d
                         and s["draft"] == name) for d in domains]
            label = f"beta, T={k}"
        ax[0].bar(x + (i - (len(keys) - 1) / 2) * width, vals, width, color=cols[i], label=label,
                  edgecolor="white", linewidth=1)
        ax[1].bar(x + (i - (len(keys) - 1) / 2) * width, [pred[k][d] for d in domains], width, color=cols[i],
                  label="greedy" if k == "greedy" else f"T={k}", edgecolor="white", linewidth=1)
    for a in ax:
        a.set_xticks(x, domains, rotation=40, ha="right")
    ax[0].set(ylabel="acceptance per guess", title="(a) acceptance, 1B draft", ylim=(0, 1.15))
    ax[1].axhline(1, color=LIGHT, lw=0.8)
    ax[1].set(ylabel="best speedup (est.)", title="(b) predicted speedup, full draft")
    ax[0].legend(fontsize=7, ncol=3, loc="upper center")
    fig.tight_layout()
    save(fig, figs, "d4_sampling")


def d5(acc, j3, adaptive, figs, name):
    domains = list(dict.fromkeys(r["domain"] for r in acc["prompts"]))
    # calibration and target entropy, skipping position 0 (it comes from prefill)
    pts = defaultdict(list)
    for r in acc["prompts"]:
        d = r["drafts"][name]
        for i in range(1, len(d["match"])):
            pts[r["domain"]].append((d["conf"][i], r["target"]["entropy"][i], d["match"][i], r["token_type"][i]))
    pts["all"] = [p for d in domains for p in pts[d]]

    def binned(ps, key, edges):
        out = []
        for lo, hi in zip(edges, edges[1:]):
            sel = [p[2] for p in ps if lo <= p[key] < hi or (hi == edges[-1] and p[key] == hi)]
            out.append((len(sel), sum(sel) / len(sel) if sel else float("nan")))
        return out

    cal = {d: binned(pts[d], 0, EDGES) for d in domains + ["all"]}
    table(f"D5 acceptance by draft top-1 prob ({name}, all domains)", ["bin", "n", "accept"],
          [[f"{lo:.1f}-{hi:.1f}", n, a] for (lo, hi), (n, a) in zip(zip(EDGES, EDGES[1:]), cal["all"])])
    ent_edges = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 5, 12])
    ent = {d: binned(pts[d], 1, ent_edges) for d in domains + ["all"]}

    def acc_where(ps, keep):
        sel = [p[2] for p in ps if keep(p)]
        return sum(sel) / len(sel) if sel else float("nan")
    table(f"D5 target entropy by domain ({name}); low = entropy < 0.5 nats, high = > 2 nats",
          ["domain", "accept", "mean entropy", "low share", "accept low", "high share", "accept high"],
          [[d, acc_where(pts[d], lambda p: True), statistics.mean(p[1] for p in pts[d]),
            statistics.mean(p[1] < 0.5 for p in pts[d]), acc_where(pts[d], lambda p: p[1] < 0.5),
            statistics.mean(p[1] > 2 for p in pts[d]), acc_where(pts[d], lambda p: p[1] > 2)]
           for d in domains + ["all"]])
    mid =(EDGES[:-1] + EDGES[1:]) / 2
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot([0, 1], [0, 1], ":", color=LIGHT, lw=0.8, label="perfectly calibrated")
    for i, d in enumerate(domains + ["all"]):
        col, lw = ("black", 2) if d == "all" else (DOMAIN_COLORS[i % 8], 1)
        keep = [(m, a) for m, (n, a) in zip(mid, cal[d]) if n >= 20]
        ax[0].plot([m for m, _ in keep], [a for _, a in keep], "o-", color=col, lw=lw, ms=3, label=d)
        keep = [(j, a) for j, (n, a) in enumerate(ent[d]) if n >= 20]
        ax[1].plot([j for j, _ in keep], [a for _, a in keep], "o-", color=col, lw=lw, ms=3, label=d)
    ax[0].set(xlabel="draft top-1 probability", ylabel="acceptance", title="(a) calibration (bins with n >= 20)",
              xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(fontsize=6, ncol=2)
    ax[1].set_xticks(range(len(ent_edges) - 1), [f"{a:g}-{b:g}" for a, b in zip(ent_edges, ent_edges[1:])],
                     rotation=40)
    ax[1].set(xlabel="target entropy (nats)", ylabel="acceptance", title="(b) vs target uncertainty", ylim=(0, 1))
    fig.tight_layout()
    save(fig, figs, "d5_calibration")

    # rejection rate by token type and domain
    grid = np.full((len(domains) + 1, len(TYPES)), np.nan)
    counts = np.zeros_like(grid)
    for i, d in enumerate(domains + ["all"]):
        for j, t in enumerate(TYPES):
            sel = [p[2] for p in pts[d] if p[3] == t]
            counts[i, j] = len(sel)
            if len(sel) >= 10:
                grid[i, j] = 1 - sum(sel) / len(sel)
    table(f"D5 rejection rate by token type ({name}; n >= 10)", ["domain"] + TYPES,
          [[d] + [grid[i, j] if counts[i, j] >= 10 else "-" for j in range(len(TYPES))]
           for i, d in enumerate(domains + ["all"])])
    table("D5 token type share of positions (all)", TYPES, [[counts[-1, j] / counts[-1].sum() for j in range(len(TYPES))]])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(0.6, np.nanmax(grid)), aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.2f}\n{int(counts[i, j])}", ha="center", va="center", fontsize=6,
                        color="white" if grid[i, j] > 0.4 else "black")
    ax.set_xticks(range(len(TYPES)), TYPES, rotation=30)
    ax.set_yticks(range(len(domains) + 1), domains + ["all"])
    ax.grid(False)
    ax.set_title("rejection rate by token type (value, count; blank if n < 10)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    save(fig, figs, "d5_token_type")

    # adaptive gamma, offline with J3 full-level costs
    td = j3["draft"]["full"]
    thr = np.round(np.arange(0, 1.0, 0.05), 2)
    data = {d: [(r["drafts"][name]["match"], r["drafts"][name]["conf"]) for r in acc["prompts"]
                if d in ("all", r["domain"])] for d in domains + ["all"]}
    fixed = {d: max((sim_speedup(data[d], g, 0, td, j3["verify"], j3["target"]), g) for g in range(1, 8))
             for d in data}
    grid_s = {d: {(g, t): sim_speedup(data[d], g, t, td, j3["verify"], j3["target"]) for g in range(2, 8) for t in thr}
              for d in data}
    best_all = max(grid_s["all"], key=grid_s["all"].get)
    rows = []
    for d in domains + ["all"]:
        own = max(grid_s[d], key=grid_s[d].get)
        rows.append([d, fixed[d][0], fixed[d][1], grid_s[d][best_all], grid_s[d][own], f"{own[0]}:{own[1]:g}"])
    table(f"D5 adaptive gamma (est., full draft costs from J3); one global setting = {best_all[0]}:{best_all[1]:g}",
          ["domain", "best fixed", "fixed gamma", "adaptive, global setting", "adaptive, own best", "own gamma_max:thr"],
          rows)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [1.2, 1]})
    for i, g in enumerate([3, 4, 5, 7]):
        ax[0].plot(thr, [grid_s["all"][g, t] for t in thr], "-", color=DOMAIN_COLORS[i], lw=1.5,
                   label=f"gamma max {g}")
    ax[0].axhline(fixed["all"][0], color=GRAY, ls="--", lw=0.8, label=f"best fixed (gamma {fixed['all'][1]})")
    ax[0].set(xlabel="stop when draft top-1 prob < threshold", ylabel="speedup (est.)", title="(a) all prompts")
    ax[0].legend(fontsize=7)
    x = np.arange(len(domains) + 1)
    ax[1].bar(x - 0.2, [r[1] for r in rows], 0.4, color="#9cc3f0", label="best fixed gamma", edgecolor="white")
    ax[1].bar(x + 0.2, [r[3] for r in rows], 0.4, color="#257de0", label="adaptive (one setting)", edgecolor="white")
    ax[1].set_xticks(x, domains + ["all"], rotation=40, ha="right")
    ax[1].axhline(1, color=LIGHT, lw=0.8)
    ax[1].set(ylabel="speedup (est.)", title="(b) by domain", ylim=(0, 2.8))
    ax[1].legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, figs, "d5_adaptive")

    if adaptive:
        by = defaultdict(list)
        for r in adaptive["rows"]:
            by[r["gamma"], r["threshold"]].append(r)
        table("D5 adaptive, measured (J13; median speedup with 95% bootstrap CI over prompts)",
              ["gamma(max)", "threshold", "median speedup", "guesses/round", "tok/round", "accept", "tokens_match"],
              [[g, "fixed" if t is None else t, fmt(median([r["speedup"] for r in rs]),
                                                    boot_ci([r["speedup"] for r in rs])),
                statistics.mean(r["guesses_per_round"] for r in rs), statistics.mean(r["tokens_per_round"] for r in rs),
                statistics.mean(r["accept_rate"] for r in rs), statistics.mean(r["tokens_match"] for r in rs)]
               for (g, t), rs in by.items()])
        # adaptive / fixed speedup on the same prompt
        out = []
        for (g, t), rs in by.items():
            for (gf, tf), fs in by.items():
                if t is None or tf is not None:
                    continue
                f = {r["id"]: r["speedup"] for r in fs}
                x = [r["speedup"] / f[r["id"]] for r in rs if r["id"] in f]
                out.append([f"{g}:{t:g}", f"fixed {gf}", len(x), fmt(statistics.mean(x), boot_ci(x, statistics.mean)),
                            sum(v > 1 for v in x)])
        table("D5 adaptive vs fixed, measured (per-prompt speedup ratio, mean [95% CI])",
              ["adaptive", "vs", "prompts", "ratio", "adaptive wins"], out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--figs", default=str(HERE / "figs"))
    p.add_argument("--j3", default=str(HERE / "results" / "spec_cost_24795769.json"))
    args = p.parse_args(argv)
    res, figs = Path(args.results), Path(args.figs)
    j3 = j3_costs(json.loads(Path(args.j3).read_text()))
    acc, cost, sample, adaptive = (latest(res, w) for w in ("accept", "cost", "sample", "adaptive"))
    if acc:
        table("D1/D2/D5 teacher-forced alpha by domain", ["domain"] + list(acc["domains"]["all"]),
              [[d] + [v["alpha"] for v in x.values()] for d, x in acc["domains"].items()])
    if cost:
        unmerge_bytes(cost)
        d1_d2(cost, acc, j3, figs)
    if sample:
        d4(sample, acc, j3, figs, whole_1b(sample["prompts"][0]["beta"]))
    if acc:
        d5(acc, j3, adaptive, figs, whole_1b(acc["domains"]["all"]))


if __name__ == "__main__":
    main()
