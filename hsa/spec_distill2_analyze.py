import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spec_deep_analyze import COLOR, DOMAIN_COLORS, GRAY, LIGHT, latest, median, model_speedup, save, table
from stats import boot_ci, fmt, pooled

# Tables and figures for distillation v2 (spec_distill2.py, J18 and J19). CPU only.
# usage: python spec_distill2_analyze.py   (every results/spec_distill2_<job>.json; the newest spec_deep_accept (J10)
# and spec_deep_cost (J11) for the untrained cuts and the stock 1B, the newest spec_distill (J17) for comparison;
# writes figs/d10_distill_frontier and figs/d11_domain_distill). Whatever is missing is skipped.

HERE = Path(__file__).parent
RUN_COLORS = {"general": "#257de0", "code": "#00b894", "fiction": "#d35fa6"}


def load_runs(res):
    # newest run of each (data, layers, lm_head trained or not)
    runs = {}
    for f in sorted(res.glob("spec_distill2_*.json")):
        d = json.loads(f.read_text())
        d["job"] = f.stem.split("_")[-1]
        runs[d["name"], d["layers"], d["train"]["head_lr"] is not None] = d
    return runs


def label(d):
    return f"{d['draft']} {d['name']}" + ("" if d["train"]["head_lr"] is not None else " (head frozen)")


def alpha(d, domain="all", step=-1):
    return d["evals"][step]["domains"][domain]["alpha"]


def c_of(d):
    return d["cost"]["cost"][-1]["c"]  # the last level measured, which the end-to-end runs used


def alpha_ci(d):
    # pooled alpha with a 95% bootstrap CI over the eval prompts (final match vectors)
    return boot_ci([(sum(m), len(m)) for m in d["matches"]["final"].values()], pooled)


def e2e(rows, ids=None):
    # median speedup per gamma, optionally over a subset of prompt ids
    by = defaultdict(list)
    for r in rows:
        if ids is None or r["id"] in ids:
            by[r["gamma"]].append(r["speedup"])
    return {g: median(v) for g, v in sorted(by.items())}


def tables(runs, j11):
    rows = []
    for d in runs.values():
        t = d["train"]
        s = e2e(d["cost"]["rows"])
        g = max(s, key=s.get) if s else None
        sp = [r["speedup"] for r in d["cost"]["rows"] if r["gamma"] == g]
        rows.append([label(d), d["job"], t["steps"], f"{t['tokens'] / 1e6:.2f}M", alpha(d, step=0),
                     fmt(alpha(d), alpha_ci(d)), c_of(d), g, fmt(s[g], boot_ci(sp)) if sp else "-",
                     t["train_s"] / t["steps"], t["peak_mem_gb"]])
    table("D10 distillation runs (alpha [95% CI]; median speedup [95% CI] over the end-to-end prompts at the best gamma)",
          ["run", "job", "steps", "tokens", "alpha step 0", "alpha", "c", "best gamma", "median speedup", "s/step",
           "peak GB"], rows)
    for d in runs.values():
        s = e2e(d["cost"]["rows"])
        first = {r["id"] for r in d["cost"]["rows"] if r["id"].endswith("-00")}
        s8 = e2e(d["cost"]["rows"], first)
        table(f"D10 {label(d)} end to end by gamma (all prompts / the 8 J11 prompts)", ["gamma", "all", "J11's 8"],
              [[g, v, s8.get(g, float("nan"))] for g, v in s.items()])
    if j11:
        table("J11 end to end, 8 prompts (reference)", ["draft", "gamma", "median speedup"],
              [[n, g, v] for n in ("1b_8", "1b_16") for g, v in
               e2e([r for r in j11["rows"] if r["draft"] == n]).items()])


def d10(runs, acc, j11, j17, figs):
    general = sorted((d for d in runs.values() if d["name"] == "general"), key=lambda d: (d["layers"], label(d)))
    untrained = {}
    if acc and j11:
        cs = {c["draft"]: c["c"] for c in j11["cost"] if c["level"] == "full"}
        untrained = {n: (cs[n], acc["domains"]["all"][n]["alpha"]) for n in cs if n.startswith("1b_")
                     and n in acc["domains"]["all"]}
    if not general and not untrained:
        print("no distill2 runs and no J10/J11, skipping d10")
        return
    src = general[0]["cost"] if general else j11
    v = src["verify_ms"][max(src["verify_ms"], key=int)] / src["target_ms"]

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    cs, al = np.linspace(0.02, 0.3, 80), np.linspace(0.02, 0.99, 100)
    S = np.array([[max(model_speedup(c, a, g, v) for g in range(1, 8)) for c in cs] for a in al])
    cl = ax[0].contour(cs, al, S, levels=[1, 1.25, 1.5, 1.75, 2, 2.5], colors=[LIGHT], linewidths=0.8)
    ax[0].clabel(cl, fmt="%.3gx", fontsize=7)
    for n, (c, a) in untrained.items():
        stock = n == "1b_16"
        ax[0].plot(c, a, "*" if stock else "o", color="black" if stock else GRAY, mfc="black" if stock else "white",
                   ms=10 if stock else 6, zorder=4, label="stock 1B (J10)" if stock else
                   ("untrained cut (J10)" if n == "1b_4" else None))
        if stock:
            ax[0].annotate("stock 1B", (c, a), fontsize=7, xytext=(5, 2), textcoords="offset points")
    trained = [d for d in general if d["train"]["head_lr"] is not None]
    ax[0].plot([c_of(d) for d in trained], [alpha(d) for d in trained], "o-", color=COLOR["1b"], ms=7, lw=1,
               label="distilled on natural text (J18, 2M tok)")
    for d in general:
        c, a = c_of(d), alpha(d)
        frozen = d["train"]["head_lr"] is None
        if frozen:
            ax[0].plot(c, a, "s", color=COLOR["1b"], mfc="white", ms=7)
        ax[0].annotate(f"{d['layers']}L" + (" (head frozen)" if frozen else ""), (c, a), fontsize=7,
                       xytext=(5, -10 if d["layers"] == 16 else 2), textcoords="offset points",
                       bbox={"fc": "white", "ec": "none", "pad": 0.5})
        n = f"1b_{d['layers']}"
        if n in untrained and not frozen:
            ax[0].annotate("", (c, a), untrained[n], arrowprops={"arrowstyle": "->", "color": LIGHT})
    if j17:
        c17, a17 = j17["cost"]["cost"][-1]["c"], j17["evals"][-1]["domains"]["all"]["alpha"]
        ax[0].plot(c17, a17, "D", color=COLOR["fused"], ms=7, zorder=4,
                   label="distilled on the 7B's own outputs (J17, 122k tok)")
        ax[0].annotate("8L, J17", (c17, a17), fontsize=7, xytext=(-6, 4), ha="right", textcoords="offset points",
                       bbox={"fc": "white", "ec": "none", "pad": 0.5})
    ax[0].legend(fontsize=6.5, loc="upper left", frameon=True, framealpha=0.9, edgecolor="none")
    ax[0].set(xlabel="c = draft step / target step", ylabel="alpha (greedy, teacher forced)",
              title="(a) acceptance vs cost (contours: model speedup, best γ ≤ 7)", xlim=(0, 0.3), ylim=(0, 1))

    gs = sorted({r["gamma"] for d in general for r in d["cost"]["rows"]})
    for g, col in zip(gs, DOMAIN_COLORS):
        ax[1].plot([c_of(d) for d in general], [e2e(d["cost"]["rows"]).get(g) for d in general], "o-", color=col,
                   ms=5, label=f"natural text (J18), γ={g}")
    if j11:
        for n in ("1b_8", "1b_16"):
            s = e2e([r for r in j11["rows"] if r["draft"] == n])
            if s:
                g = max(s, key=s.get)
                c = next(x["c"] for x in j11["cost"] if x["draft"] == n and x["level"] == "full")
                ax[1].plot(c, s[g], "*" if n == "1b_16" else "x", color="black", ms=9)
                ax[1].annotate(f"{'stock 1B' if n == '1b_16' else n + ' untrained'} (J11, γ={g})", (c, s[g]),
                               fontsize=7, xytext=(4, 3), textcoords="offset points")
    if j17:
        s = e2e(j17["cost"]["rows"])
        g = max(s, key=s.get)
        ax[1].plot(j17["cost"]["cost"][-1]["c"], s[g], "D", color=COLOR["fused"], ms=7)
        ax[1].annotate(f"8L, J17: 7B's own outputs\n(8 prompts, γ={g})", (j17["cost"]["cost"][-1]["c"], s[g]),
                       fontsize=7, xytext=(-8, -4), ha="right", va="center", textcoords="offset points")
    ax[1].axhline(1, color=LIGHT, lw=0.8)
    ax[1].set(xlabel="c = draft step / target step", ylabel="median speedup (measured)",
              title="(b) end to end (J18: 24 prompts; J11, J17: 8)", xlim=(0, 0.3))
    if general:
        ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, figs, "d10_distill_frontier")


def d11(runs, acc, j17, figs):
    picks = [runs.get((n, 8, True)) or runs.get((n, 8, False)) for n in ("general", "code", "fiction")]
    picks = [d for d in picks if d]
    if not picks:
        print("no 8-layer distill2 runs, skipping d11")
        return
    domains = [k for k in picks[0]["evals"][-1]["domains"] if k != "all"] + ["all"]
    bars = [(f"{d['name']} ({d['train']['tokens'] / 1e6:.1f}M tok)", [alpha(d, k) for k in domains],
             RUN_COLORS.get(d["name"], GRAY)) for d in picks]
    if j17:
        bars.append(("J17 (generated)", [j17["evals"][-1]["domains"][k]["alpha"] for k in domains], LIGHT))
    table("D11 alpha by domain, 8-layer cut", ["domain"] + [b[0] for b in bars] +
          (["stock 1B (J10)"] if acc else []),
          [[k] + [b[1][i] for b in bars] + ([acc["domains"][k]["1b_16"]["alpha"]] if acc else [])
           for i, k in enumerate(domains)])

    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(domains))
    w = 0.8 / len(bars)
    for i, (name, a, col) in enumerate(bars):
        ax.bar(x + (i - (len(bars) - 1) / 2) * w, a, w, color=col, label=name)
    if acc:
        ax.plot(x, [acc["domains"][k]["1b_16"]["alpha"] for k in domains], "_", color="black", ms=18, mew=2,
                label="stock 1B (16 layers)")
    ax.set_xticks(x, domains, rotation=30, ha="right")
    ax.set(ylabel="alpha (greedy, teacher forced)", title="8-layer cut distilled on different data", ylim=(0, 1))
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    save(fig, figs, "d11_domain_distill")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--figs", default=str(HERE / "figs"))
    args = p.parse_args(argv)
    res, figs = Path(args.results), Path(args.figs)
    runs = load_runs(res)
    acc, j11 = latest(res, "accept"), latest(res, "cost")
    old = sorted(res.glob("spec_distill_*.json"))
    j17 = json.loads(old[-1].read_text()) if old else None
    if runs:
        tables(runs, j11)
    d10(runs, acc, j11, j17, figs)
    d11(runs, acc, j17, figs)


if __name__ == "__main__":
    main()
