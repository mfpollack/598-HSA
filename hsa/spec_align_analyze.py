import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spec_deep_analyze import COLOR, DOMAIN_COLORS, GRAY, LIGHT, latest, median, model_speedup, save, table
from stats import boot_ci, fmt, pooled, yerr

# Tables and figures for experiments A (spec_align.py, J14) and B (spec_distill.py, J15 and the longer J17). CPU only.
# usage: python spec_align_analyze.py   (newest results/spec_align_<job>.json, every spec_distill_<job>.json; J2 and
# the newest spec_deep_cost json (J11) for comparison; writes figs/d7_alignment and figs/d8_distill).
# The 24-prompt rerun (J22, spec_align_<job>_e2e24.json) replaces J14's end-to-end rows when present.

HERE = Path(__file__).parent


def newest(res, prefix, tag=None):
    # untagged files are <prefix>_<job>.json; tagged ones <prefix>_<job>_<tag>.json
    found = [f for f in sorted(res.glob(f"{prefix}_*.json"))
             if (f.stem.endswith(f"_{tag}") if tag else f.stem.count("_") == prefix.count("_") + 1)]
    return json.loads(found[-1].read_text()) if found else None


def runs(res, prefix):
    return [(f.stem.split("_")[-1], json.loads(f.read_text())) for f in sorted(res.glob(f"{prefix}_*.json"))]


def e2e_medians(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["draft"], r["gamma"]].append(r)
    return {k: (median([r["speedup"] for r in v]), median([r["tokens_per_round"] for r in v])) for k, v in by.items()}


def e2e_cis(rows):
    # 95% bootstrap CI of the median speedup over prompts, per draft and gamma
    by = defaultdict(list)
    for r in rows:
        by[r["draft"], r["gamma"]].append(r["speedup"])
    return {k: boot_ci(v) for k, v in by.items()}


def alpha_cis(prompts, name):
    # alpha pooled over prompts, per domain and all, with its 95% bootstrap CI
    out = {}
    for d in list(dict.fromkeys(r["domain"] for r in prompts)) + ["all"]:
        pairs = [(sum(r["drafts"][name]["match"][1:]), len(r["drafts"][name]["match"]) - 1) for r in prompts
                 if d in ("all", r["domain"])]
        out[d] = (pooled(pairs), boot_ci(pairs, pooled))
    return out


def d7(align, figs, rerun=None):
    acc, cost = align["accept"]["domains"], align["cost"]
    names = list(acc["all"])
    prompts = align["accept"].get("prompts")
    ci = {n: alpha_cis(prompts, n) for n in names} if prompts else {}
    diff = {}
    if prompts:
        # instruct - base on the same prompts
        for d in acc:
            rs = [r for r in prompts if d in ("all", r["domain"])]
            pairs = [[(sum(r["drafts"][n]["match"][1:]), len(r["drafts"][n]["match"]) - 1) for n in ("base", "instruct")]
                     for r in rs]
            diff[d] = boot_ci(pairs, lambda s: pooled([b for _, b in s]) - pooled([a for a, _ in s]))
    table("D7 teacher-forced alpha, base vs instruct 1B draft (95% bootstrap CI over prompts)",
          ["domain"] + names + ["instruct - base", "CI"],
          [[d] + [fmt(x[n]["alpha"], ci[n][d][1]) if ci else x[n]["alpha"] for n in names]
           + [x["instruct"]["alpha"] - x["base"]["alpha"], f"[{diff[d][0]:.3f}, {diff[d][1]:.3f}]" if diff else "-"]
           for d, x in acc.items()])
    c = {r["draft"]: r["c"] for r in cost["cost"]}
    runs = ([] if align is rerun else [("J14", cost["rows"])]) + ([("J22", rerun["cost"]["rows"])] if rerun else [])
    for label, rows in runs:
        e2e, cis = e2e_medians(rows), e2e_cis(rows)
        n_prompts = len({r["id"] for r in rows})
        table(f"D7 end to end, {label} ({n_prompts} prompts; median speedup [95% CI])",
              ["draft", "c", "gamma", "speedup", "tok/round"],
              [[n, c.get(n, float("nan")), g, fmt(s, cis[n, g]), t] for (n, g), (s, t) in sorted(e2e.items())])
        out = []
        for g in sorted({r["gamma"] for r in rows}):
            sp = {n: {r["id"]: r["speedup"] for r in rows if r["draft"] == n and r["gamma"] == g} for n in names}
            x = [sp["instruct"][i] / sp["base"][i] for i in sp["base"] if i in sp["instruct"]]
            out.append([g, len(x), fmt(median(x), boot_ci(x)), sum(v < 1 for v in x)])
        table(f"D7 instruct / base speedup, paired by prompt ({label})", ["gamma", "prompts", "median [95% CI]",
                                                                         "instruct slower"], out)
    rows = runs[-1][1]
    e2e, cis = e2e_medians(rows), e2e_cis(rows)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3), gridspec_kw={"width_ratios": [2.2, 1]})
    domains = list(acc)
    x = np.arange(len(domains))
    w = 0.38
    for i, (n, col) in enumerate(zip(names, ["#257de0", "#ec4647"])):
        vals = [acc[d][n]["alpha"] for d in domains]
        err = yerr(vals, [ci[n][d][1] for d in domains]) if ci else None
        ax[0].bar(x + (i - 0.5) * w, vals, w, color=col, label=f"1B {n}", yerr=err,
                  error_kw={"elinewidth": 0.8, "capsize": 1.5})
    ax[0].set_xticks(x, domains, rotation=30, ha="right")
    ax[0].set(ylabel="alpha (greedy, teacher forced)", title="(a) acceptance by domain [95% CI]", ylim=(0, 1))
    ax[0].legend(fontsize=7)
    gammas = sorted({g for _, g in e2e})
    for i, (n, col) in enumerate(zip(names, ["#257de0", "#ec4647"])):
        vals = [e2e.get((n, g), (np.nan,))[0] for g in gammas]
        ax[1].bar(np.arange(len(gammas)) + (i - 0.5) * w, vals, w, color=col, label=f"1B {n}",
                  yerr=yerr(vals, [cis[n, g] for g in gammas]), error_kw={"elinewidth": 0.8, "capsize": 2})
    ax[1].axhline(1, color=LIGHT, lw=0.8)
    ax[1].set_xticks(np.arange(len(gammas)), [f"γ={g}" for g in gammas])
    ax[1].set(ylabel="median speedup [95% CI]",
              title=f"(b) end to end, {len({r['id'] for r in rows})} prompts ({runs[-1][0]})")
    fig.tight_layout()
    save(fig, figs, "d7_alignment")


def compare_runs(dists):
    # the same distillation at different lengths, end to end on the same prompts
    out = []
    for job, d in dists:
        for g in sorted({r["gamma"] for r in d["cost"]["rows"]}):
            rs = [r for r in d["cost"]["rows"] if r["gamma"] == g]
            sp = [r["speedup"] for r in rs]
            out.append([job, d["evals"][-1]["step"], d["evals"][-1]["domains"]["all"]["alpha"], g, median(sp),
                        f"[{boot_ci(sp)[0]:.2f}, {boot_ci(sp)[1]:.2f}]", float(np.mean(sp)),
                        sum(r["base_tpot_ms"] for r in rs) / sum(r["tpot_ms"] for r in rs),
                        sum(r["rounds"] * r["tokens_per_round"] for r in rs) / sum(r["rounds"] for r in rs)])
    table("D8 runs end to end (median with 95% bootstrap CI; pooled = sum of plain tpot / sum of spec tpot)",
          ["job", "steps", "alpha", "gamma", "median", "CI", "mean", "pooled", "tok/round"], out)
    ids = [r["id"] for r in dists[-1][1]["cost"]["rows"] if r["gamma"] == 3]
    head, rows = ["id"], {i: [i] for i in ids}
    for job, d in dists:
        head += [f"{job} tf alpha", f"{job} speedup g3", f"{job} tok/round g3"]
        for i in ids:
            r = next(x for x in d["cost"]["rows"] if x["id"] == i and x["gamma"] == 3)
            m = d["matches"]["final"][i]
            rows[i] += [sum(m) / len(m), r["speedup"], r["tokens_per_round"]]
    table("D8 runs per prompt (tf alpha = teacher forced on this prompt at the final step)", head, list(rows.values()))


def d8(dists, j2, j11, figs):
    if len(dists) > 1:
        compare_runs(dists)
    dist = dists[-1][1]
    name = dist["draft"]
    evals = dist["evals"]
    steps = [e["step"] for e in evals]
    domains = [d for d in evals[0]["domains"] if d != "all"]
    full = j2["domains"] if j2 else {}
    picks = sorted({steps[0], steps[len(steps) // 2], steps[-1]})
    rows = []
    for d in domains + ["all"]:
        a = {e["step"]: e["domains"][d]["alpha"] for e in evals}
        rows.append([d] + [a[s] for s in picks] + [full.get(d, {}).get("alpha", float("nan"))])
    table(f"D8 alpha of {name} during training (eval set)", ["domain"] + [f"step {s}" for s in picks] + ["full 1B (J2)"],
          rows)

    cost = dist["cost"]
    c_kd = cost["cost"][-1]["c"]  # the last level measured, which the end-to-end runs used
    a0, a1 = evals[0]["domains"]["all"]["alpha"], evals[-1]["domains"]["all"]["alpha"]
    points = {f"{name} (step 0)": (None, a0), f"{name} (step {steps[-1]})": (c_kd, a1)}
    ref = {}
    if j11:
        ref = {c["draft"]: c["c"] for c in j11["cost"] if c["level"] == "full"}
        cut = name.removesuffix("_kd")
        points[f"{name} (step 0)"] = (ref.get(cut), a0)
        if "1b_16" in ref and j2:
            points["1b_16 (whole 1B)"] = (ref["1b_16"], full["all"]["alpha"])
    e2e, cis = e2e_medians(cost["rows"]), e2e_cis(cost["rows"])
    old = e2e_medians(j11["rows"]) if j11 else {}
    old_cis = e2e_cis(j11["rows"]) if j11 else {}
    gammas = sorted({g for _, g in e2e})
    head = [name] + [n for n in ("1b_8", "1b_16") if any(k[0] == n for k in old)]
    table("D8 end to end median speedup [95% CI] (distilled vs J11, same prompts)", ["gamma"] + head,
          [[g, fmt(e2e[name, g][0], cis[name, g])] + [fmt(old[n, g][0], old_cis[n, g]) if (n, g) in old else "-"
                                                      for n in head[1:]] for g in gammas])
    table("D8 cost", ["draft", "c", "alpha (all)"], [[k, v[0] if v[0] is not None else float("nan"), v[1]]
                                                    for k, v in points.items()])

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    loss = np.array(dist["loss"])
    k = max(1, len(loss) // 40)
    ax[0].plot(np.arange(1, len(loss) + 1), loss, color=LIGHT, lw=0.6, label="per step")
    if len(loss) >= k:
        smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
        ax[0].plot(np.arange(k, len(loss) + 1), smooth, color=COLOR["1b"], lw=1.8, label=f"mean of {k}")
    ax[0].set(xlabel="training step", ylabel="KL(target || draft), nats/token", title="(a) training loss", yscale="log")
    ax[0].legend(fontsize=7)

    for d, col in zip(domains, DOMAIN_COLORS):
        ax[1].plot(steps, [e["domains"][d]["alpha"] for e in evals], "-", color=col, lw=0.9, alpha=0.7, label=d)
    ax[1].plot(steps, [e["domains"]["all"]["alpha"] for e in evals], "o-", color="black", lw=2, ms=4,
               label=f"all, {steps[-1]} steps")
    for job, d in dists[:-1]:
        ax[1].plot([e["step"] for e in d["evals"]], [e["domains"]["all"]["alpha"] for e in d["evals"]], "s--",
                   color=GRAY, lw=1.2, ms=3, label=f"all, {d['evals'][-1]['step']} steps ({job})")
    if full:
        ax[1].axhline(full["all"]["alpha"], color=GRAY, ls="--", lw=0.8)
        ax[1].annotate("whole 1B", (steps[-1], full["all"]["alpha"]), fontsize=7, ha="right", va="bottom")
    ax[1].set(xlabel="training step", ylabel="alpha (eval set)", title="(b) acceptance vs training", ylim=(0, 1))
    ax[1].legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    v = cost["verify_ms"][max(cost["verify_ms"], key=int)] / cost["target_ms"]
    cs, al = np.linspace(0.02, 0.6, 100), np.linspace(0.02, 0.99, 100)
    S = np.array([[max(model_speedup(c, a, g, v) for g in range(1, 8)) for c in cs] for a in al])
    cl = ax[2].contour(cs, al, S, levels=[0.8, 1, 1.25, 1.5, 2], colors=[LIGHT], linewidths=0.8)
    ax[2].clabel(cl, fmt="%.2gx", fontsize=7)
    shown = {k: p for k, p in points.items() if p[0] is not None}
    for label, (c, a) in shown.items():
        col = "#ec4647" if "step 0" in label else COLOR["1b"] if "kd" in label else GRAY
        ax[2].plot(c, a, "o", color=col, ms=7)
        ax[2].annotate(label, (c, a), fontsize=7, xytext=(4, 2), textcoords="offset points",
                       bbox={"fc": "white", "ec": "none", "pad": 0.5})
    before, after = points[f"{name} (step 0)"], points[f"{name} (step {steps[-1]})"]
    if before[0] is not None:
        ax[2].annotate("", after, before, arrowprops={"arrowstyle": "->", "color": GRAY})
    ax[2].set(xlabel="c = draft step / target step", ylabel="alpha (greedy)", title="(c) cost vs acceptance",
              xlim=(0, 0.6), ylim=(0, 1))
    fig.tight_layout()
    save(fig, figs, "d8_distill")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--figs", default=str(HERE / "figs"))
    p.add_argument("--j2", default=str(HERE / "results" / "spec_accept_24795768.json"))
    args = p.parse_args(argv)
    res, figs = Path(args.results), Path(args.figs)
    align, dists = newest(res, "spec_align"), runs(res, "spec_distill")
    rerun = newest(res, "spec_align", "e2e24")
    j2 = json.loads(Path(args.j2).read_text()) if Path(args.j2).exists() else None
    if align or rerun:
        d7(align or rerun, figs, rerun)
    else:
        print("no spec_align results, skipping d7")
    if dists:
        d8(dists, j2, latest(res, "cost"), figs)
    else:
        print("no spec_distill results, skipping d8")


if __name__ == "__main__":
    main()
