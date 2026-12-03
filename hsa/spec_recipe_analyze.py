import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spec_deep_analyze import LIGHT, latest, save, table
from stats import boot_ci, fmt, pooled, yerr

# Tables and figs/d12_recipe for the combined run (spec_recipe.py, J20): greedy vs speculative sampling,
# fixed vs adaptive gamma, whole 1B vs distilled cut. 95% bootstrap CIs over prompts. CPU only.
# usage: python spec_recipe_analyze.py   (newest results/spec_recipe_<job>*.json; skips if there is none)

HERE = Path(__file__).parent
CFG_COLORS = ["#9cc3f0", "#257de0", "#ec4647", "#f2a600", "#00b894"]
NAMES = {"1b": "whole 1B", "kd_8": "distilled 8-layer cut"}


def label(g, thr):
    return f"γ={g}" if thr is None else f"adaptive ≤{g}, {thr:g}"


def mode(t):
    return "greedy" if t is None else f"T={t:g}"


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["draft"], r["temperature"], r["gamma"], r["threshold"]].append(r)
    out = {}
    for k, rs in by.items():
        sp = [r["speedup"] for r in rs]
        acc = [(sum(r["accepted"]), sum(r["sizes"])) for r in rs]
        out[k] = {"n": len(rs), "speedup": statistics.median(sp), "ci": boot_ci(sp),
                  "tok": statistics.mean(r["tokens_per_round"] for r in rs),
                  "tok_ci": boot_ci([r["tokens_per_round"] for r in rs], statistics.mean),
                  "accept": pooled(acc), "accept_ci": boot_ci(acc, pooled),
                  "guesses": statistics.mean(r["guesses_per_round"] for r in rs),
                  "pooled": sum(r["base_tpot_ms"] for r in rs) / sum(r["tpot_ms"] for r in rs)}
    return out


def paired(rows, a, b):
    # per-prompt speedup ratio of config a over config b (same draft and mode), mean and CI
    sa = {r["id"]: r["speedup"] for r in rows if (r["gamma"], r["threshold"]) == a}
    sb = {r["id"]: r["speedup"] for r in rows if (r["gamma"], r["threshold"]) == b}
    x = [sa[i] / sb[i] for i in sa if i in sb]
    return statistics.mean(x), boot_ci(x, statistics.mean), sum(v > 1 for v in x), len(x)


def per_guess(rs):
    # (accepted, tried) per prompt: a round of k accepted out of n guesses tried k + 1 guesses, or k if k == n
    return [(sum(r["accepted"]), sum(k + (k < n) for k, n in zip(r["accepted"], r["sizes"]))) for r in rs]


def offline_check(rows, res_dir):
    # per-guess acceptance in the real runs vs the offline teacher-forced numbers on the same prompts:
    # J10's greedy match vectors and J12's beta = sum min(p, q), both for the whole 1B
    acc, samp = latest(res_dir, "accept"), latest(res_dir, "sample")
    ids = {r["id"] for r in rows}
    off = {}
    if acc:
        off[None] = [(sum(m), len(m)) for p in acc["prompts"] if p["id"] in ids
                     for m in [p["drafts"]["1b_16"]["match"]]]
    if samp:
        for t in {r["temperature"] for r in rows} - {None}:
            off[t] = [(sum(b), len(b)) for p in samp["prompts"] if p["id"] in ids and p["temperature"] == t
                      for b in [p["beta"]["1b_16"]]]
    out = []
    for t in dict.fromkeys(r["temperature"] for r in rows):
        o = off.get(t)
        for c in dict.fromkeys((r["gamma"], r["threshold"]) for r in rows):
            m = per_guess([r for r in rows if r["draft"] == "1b" and r["temperature"] == t
                           and (r["gamma"], r["threshold"]) == c])
            out.append([mode(t), label(*c), fmt(pooled(m), boot_ci(m, pooled)),
                        fmt(pooled(o), boot_ci(o, pooled)) if o else "-", len(o) if o else 0])
    table("whole 1B: per-guess acceptance, measured (J20) vs offline teacher forced (J10 greedy alpha, J12 beta), "
          "same prompts, pooled [95% CI]", ["mode", "config", "measured", "offline", "offline prompts"], out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--figs", default=str(HERE / "figs"))
    args = p.parse_args(argv)
    found = sorted(Path(args.results).glob("spec_recipe_*.json"))
    if not found:
        print("no spec_recipe results, skipping d12")
        return
    res = json.loads(found[-1].read_text())
    rows = res["rows"]
    s = summarize(rows)
    drafts = list(dict.fromkeys(r["draft"] for r in rows))
    temps = list(dict.fromkeys(r["temperature"] for r in rows))
    cfgs = list(dict.fromkeys((r["gamma"], r["threshold"]) for r in rows))
    n = len({r["id"] for r in rows})
    table(f"recipe ({found[-1].name}, {n} prompts): median speedup [95% CI] vs plain decode in the same mode",
          ["draft", "c", "mode", "config", "speedup", "pooled", "tok/round", "accept", "guesses/round"],
          [[d, res["draft_ms"][d] / statistics.median(b["tpot_ms"] for b in res["baseline"] if b["temperature"] is None),
            mode(t), label(*c), fmt(x["speedup"], x["ci"]), x["pooled"], fmt(x["tok"], x["tok_ci"]),
            fmt(x["accept"], x["accept_ci"]), x["guesses"]]
           for d in drafts for t in temps for c in cfgs for x in [s[d, t, c[0], c[1]]]])
    base = defaultdict(list)
    for b in res["baseline"]:
        base[b["temperature"]].append(b["tpot_ms"])
    print("plain decode ms/token (median):", {mode(t): round(statistics.median(v), 2) for t, v in base.items()})

    offline_check(rows, Path(args.results))

    fixed = [c for c in cfgs if c[1] is None]
    out = []
    for d in drafts:
        for t in temps:
            sub = [r for r in rows if r["draft"] == d and r["temperature"] == t]
            for a in [c for c in cfgs if c[1] is not None]:
                for b in fixed:
                    m, ci, wins, k = paired(sub, a, b)
                    out.append([d, mode(t), f"{label(*a)} / {label(*b)}", fmt(m, ci), f"{wins}/{k}"])
    table("adaptive vs fixed, per-prompt speedup ratio (mean [95% CI], prompts where adaptive wins)",
          ["draft", "mode", "ratio", "mean", "wins"], out)

    fig, ax = plt.subplots(2, len(drafts), figsize=(4.6 * len(drafts), 5.4), squeeze=False)
    x = np.arange(len(temps))
    w = 0.8 / len(cfgs)
    for j, d in enumerate(drafts):
        for i, c in enumerate(cfgs):
            xs = x + (i - (len(cfgs) - 1) / 2) * w
            cells = [s[d, t, c[0], c[1]] for t in temps]
            ax[0, j].bar(xs, [v["speedup"] for v in cells], w, color=CFG_COLORS[i % 5], label=label(*c),
                         yerr=yerr([v["speedup"] for v in cells], [v["ci"] for v in cells]),
                         error_kw={"elinewidth": 0.8, "capsize": 2})
            ax[1, j].bar(xs, [v["tok"] for v in cells], w, color=CFG_COLORS[i % 5],
                         yerr=yerr([v["tok"] for v in cells], [v["tok_ci"] for v in cells]),
                         error_kw={"elinewidth": 0.8, "capsize": 2})
        ax[0, j].axhline(1, color=LIGHT, lw=0.8)
        name = NAMES.get(d, d) + (f" ({Path(res['meta']['student']).parent.name})" if d.startswith("kd") else "")
        ax[0, j].set(title=f"({'ab'[j] if j < 2 else j}) {name}", ylabel="median speedup [95% CI]")
        ax[1, j].set(ylabel="tokens per round (mean)")
        for a in ax[:, j]:
            a.set_xticks(x, [mode(t) for t in temps])
            a.grid(axis="x", visible=False)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), fontsize=7, loc="lower center", ncol=len(cfgs),
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, -0.01, f"{n} prompts; speedup vs plain decode in the same mode (greedy, or sampling at the same T); "
             "error bars: 95% bootstrap CI over prompts.", fontsize=7, color="#666666")
    fig.tight_layout()
    save(fig, Path(args.figs), "d12_recipe")


if __name__ == "__main__":
    main()
