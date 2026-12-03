import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stats import boot_ci, pooled, yerr

# Tables and figures for the speculative decoding study (jobs J2-J6, plus J7-J9 when their files exist). CPU only.
# usage: python spec_analyze.py   (reads results/, writes figs/)

HERE = Path(__file__).parent
RES = HERE / "results"
FIGS = HERE / "figs"
J2, J3, J4, J5, J6 = "24795768", "24795769", "24803176", "24803177", "24803178"
LEVELS = ["eager", "fused", "graph", "full"]
COLOR = {"eager": "#ec4647", "fused": "#f2a600", "graph": "#00b894", "full": "#257de0"}
MARK = {"eager": "o", "fused": "s", "graph": "^", "full": "D"}
GRAY, LIGHT = "#666666", "#bbbbbb"
# OLMo 2 1B has 16 layers, OLMo 3 7B has 32; ncu profiled one layer + lm_head of each
LAYERS = {"draft": 16, "target": 32}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100})


def load(name):
    return json.loads((RES / name).read_text())


def latest(pattern):
    # newest job's file of a follow-up run, or None
    found = sorted(RES.glob(pattern))
    return found[-1] if found else None


def job_of(path):
    return path.name.split("_")[2].split(".")[0]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def med(xs):
    return statistics.median(xs)


def q(xs, p):
    return float(np.percentile(xs, p))


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figs/{name}.png/.pdf")


def table(title, head, rows):
    print(f"\n## {title}")
    print(" | ".join(head))
    for r in rows:
        print(" | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r))


def tokens_per_round(a, g):
    # expected tokens per round if every guess is right with chance a, independently
    return g + 1.0 if a >= 1 else (1 - a ** (g + 1)) / (1 - a)


def fit_alpha(e, g):
    # the iid acceptance that gives e tokens per round at this gamma (bisection)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tokens_per_round(mid, g) < e else (lo, mid)
    return lo


def model_speedup(c, a, g, v, catchup=True):
    # round = g draft steps + one verify (+ one more draft step if all g were right), in target steps
    cost = g * c + v[g] + (a ** g * c if catchup else 0)
    return tokens_per_round(a, g) / cost


def main():
    lad = load(f"spec_bench_{J4}_ladder.json")
    look = load(f"spec_bench_{J5}_lookup.json")
    orc = load(f"spec_bench_{J5}_oracle.json")
    bat = load(f"spec_bench_{J5}_batch.json")
    lng = load(f"spec_bench_{J5}_long.json")
    cost = load(f"spec_cost_{J3}.json")
    acc = load(f"spec_accept_{J2}.json")
    prof = RES / f"spec_prof_{J6}"
    more = latest("spec_bench_*_ladder_more.json")
    rows = lad["rows"] + (load(more.name)["rows"] if more else [])
    ladder = f"J4 {J4}" + (f" + J7 {job_of(more)}" if more else "")
    short = "J4+J7" if more else "J4"
    n_prompts = len({r["id"] for r in rows})
    nsys8 = latest("spec_nsys_*/nsys_steps_summary.csv")

    # ---- J3 step costs
    tm = {}
    for r in cost["timing"]:
        tm[r["phase"], r.get("level", r.get("k")), r["batch"], r["context"]] = r["median_ms"]
    T = tm["target", None, 1, 512]
    verify = {k: tm["verify", k, 1, 512] for k in range(1, 9)}
    v = {g: verify[g + 1] / T for g in range(1, 8)}  # verify of gamma guesses, in target steps
    draft = {lv: tm["draft", lv, 1, 512] for lv in LEVELS}
    c = {lv: draft[lv] / T for lv in LEVELS}
    power = {(e["phase"], e.get("level", e.get("k"))): e for e in cost["energy"]}
    idle_w = cost["meta"]["idle_w"]
    table(f"step cost, b1 ctx 512 (J3 {J3}; J4 {J4} in-run)", ["level", "draft ms", "J4 ms", "c", "W", "J/step"],
          [[lv, draft[lv], next(d["ms"] for d in lad["draft_step_ms"] if d["level"] == lv), c[lv],
            power["draft", lv]["avg_w"], power["draft", lv]["j_per_call"]] for lv in LEVELS]
          + [["target", T, "", 1.0, power["target", None]["avg_w"], power["target", None]["j_per_call"]]])
    print("verify k=1..8 ms:", " ".join(f"{verify[k]:.2f}" for k in range(1, 9)), f"| idle {idle_w:.1f} W")

    # ---- J4 ladder
    by = defaultdict(list)
    for r in rows:
        by[r["level"], r["gamma"]].append(r)
    gammas = sorted({r["gamma"] for r in rows})
    lad_tab, best = [], {}
    for lv in LEVELS:
        for g in gammas:
            rs = by[lv, g]
            sp = [r["speedup"] for r in rs]
            tok = sum(r["rounds"] * r["tokens_per_round"] for r in rs) / sum(r["rounds"] for r in rs)
            lad_tab.append([lv, g, med(sp), q(sp, 25), q(sp, 75), min(sp), max(sp), tok,
                            statistics.mean(r["accept_rate"] for r in rs), *boot_ci(sp)])
        best[lv] = max((row for row in lad_tab if row[0] == lv), key=lambda row: row[2])
    table(f"{ladder} speedup over plain APE decode ({n_prompts} prompts; 95% bootstrap CI of the median)",
          ["level", "gamma", "median", "p25", "p75", "min", "max", "tok/round", "mean accept", "CI lo", "CI hi"],
          lad_tab)
    fit = {lv: fit_alpha(best[lv][7], best[lv][1]) for lv in LEVELS}
    print("iid-equivalent alpha at best gamma:", {lv: round(fit[lv], 3) for lv in LEVELS})

    # same guesses at every level? (the draft levels are not all bit exact)
    acc_lists = defaultdict(set)
    for r in rows:
        acc_lists[r["id"], r["gamma"]].add(tuple(r["accepted"]))
    same = sum(len(s) == 1 for s in acc_lists.values())
    print(f"prompt x gamma with identical accepted counts at all 4 levels: {same}/{len(acc_lists)}")

    # ---- model check
    mc = []
    for lv in LEVELS:
        for g in gammas:
            rs = by[lv, g]
            e1 = [(r["model_tpot_ms"] - r["tpot_ms"]) / r["tpot_ms"] * 100 for r in rs]
            e2 = [(r["model_catchup_tpot_ms"] - r["tpot_ms"]) / r["tpot_ms"] * 100 for r in rs]
            mc.append([lv, g, med([r["tpot_ms"] for r in rs]), med([r["model_tpot_ms"] for r in rs]),
                       med([r["model_catchup_tpot_ms"] for r in rs]), statistics.mean(e1), statistics.mean(e2),
                       max(abs(x) for x in e2)])
    table(f"model vs measured ms/token ({short}, error = (model - measured) / measured %)",
          ["level", "gamma", "measured", "model", "model+catchup", "err %", "err+catchup %", "max |err+c| %"], mc)
    all_e1 = [abs(r["model_tpot_ms"] - r["tpot_ms"]) / r["tpot_ms"] * 100 for r in rows]
    all_e2 = [abs(r["model_catchup_tpot_ms"] - r["tpot_ms"]) / r["tpot_ms"] * 100 for r in rows]
    print(f"mean |err| over all {len(rows)} rows: model {statistics.mean(all_e1):.1f}%, "
          f"with catch-up {statistics.mean(all_e2):.1f}%")
    cu = [r["catchups"] * r["draft_ms"] / (r["tpot_ms"] * 127) * 100 for r in by["full", 1]]
    print(f"catch-up draft steps, full gamma 1: {med(cu):.1f}% of decode time (median)")

    # ---- tokens_match
    div = defaultdict(set)
    tmatch = defaultdict(set)
    for r in rows:
        div[r["id"]].add(r["first_divergence"])
        tmatch[r["id"]].add(round(r["tokens_match"], 4))
    look_div = {r["id"]: r["first_divergence"] for r in look["rows"] if r["gamma"] == 1}
    print(f"\n## tokens_match (fraction of the 128 positions equal to plain decode; {short} all 16 level x gamma)")
    for pid in div:
        print(f"{pid:18s} first div {sorted(div[pid], key=str)}  match {sorted(tmatch[pid])}  "
              f"lookup first div {look_div.get(pid, '-')}")
    exact = sum(div[p] == {None} for p in div)
    print(f"prompts identical to plain decode: {exact}/{len(div)}; mean tokens_match "
          f"{statistics.mean(r['tokens_match'] for r in rows):.3f}")
    print("oracle (J5) tokens_match:", sorted({r["tokens_match"] for r in orc["rows"]}),
          "| real graph draft on the same text_512, b1:",
          sorted({(r["first_divergence"], round(r["tokens_match"], 3)) for r in bat["rows"] if r["batch"] == 1}))

    # ---- J2 acceptance by domain, J4/J5 speedup by domain
    dom = acc["domains"]
    names = [d for d in dom if d != "all"]
    dom_sp = {d: med([r["speedup"] for r in by[best["full"][0], best["full"][1]] if r["domain"] == d])
              for d in names}
    look_best = max({r["gamma"] for r in look["rows"]},
                    key=lambda g: med([r["speedup"] for r in look["rows"] if r["gamma"] == g]))
    look_sp = {d: med([r["speedup"] for r in look["rows"] if r["gamma"] == look_best and r["domain"] == d])
               for d in names}
    dom_fit = {d: fit_alpha(dom[d]["draft_tokens_per_round"][2], 3) for d in names}
    # 95% CIs over prompts: alpha pooled over the domain's J2 prompts, median full-draft speedup
    alpha_ci = {d: boot_ci([(sum(r["draft_matches"][1:]), len(r["draft_matches"]) - 1) for r in acc["prompts"]
                            if d in ("all", r["domain"])], pooled) for d in names + ["all"]}
    dom_sp_ci = {d: boot_ci([r["speedup"] for r in by[best["full"][0], best["full"][1]] if r["domain"] == d])
                 for d in names}
    table("alpha by domain with 95% bootstrap CI over prompts (J2), and the full-draft speedup CI",
          ["domain", "prompts", "alpha", "alpha CI lo", "alpha CI hi", "speedup", "speedup CI lo", "speedup CI hi"],
          [[d, sum(r["domain"] == d for r in acc["prompts"]), dom[d]["alpha"], *alpha_ci[d], dom_sp[d], *dom_sp_ci[d]]
           for d in names] + [["all", len(acc["prompts"]), dom["all"]["alpha"], *alpha_ci["all"], best["full"][2],
                                best["full"][9], best["full"][10]]])
    table(f"by domain: J2 {J2} acceptance, {short} full-draft speedup at gamma {best['full'][1]}, "
          f"J5 lookup at gamma {look_best}",
          ["domain", "alpha (teacher forced)", "iid alpha from E(3)", "1st-guess accept", "E(3)",
           "ngram E(3)", "full speedup", "lookup speedup"],
          [[d, dom[d]["alpha"], dom_fit[d], dom[d]["by_position"][0], dom[d]["draft_tokens_per_round"][2],
            dom[d]["ngram_tokens_per_round"][2], dom_sp[d], look_sp[d]] for d in names] + [["all", dom["all"]["alpha"], fit_alpha(dom["all"]["draft_tokens_per_round"][2], 3),
                               dom["all"]["by_position"][0], dom["all"]["draft_tokens_per_round"][2],
                               dom["all"]["ngram_tokens_per_round"][2], best["full"][2],
                               med([r["speedup"] for r in look["rows"] if r["gamma"] == look_best])]])
    print("J2 acceptance by guess position (all):", [round(x, 3) for x in dom["all"]["by_position"]])
    look_tab = []
    for g in sorted({r["gamma"] for r in look["rows"]}):
        rs = [r for r in look["rows"] if r["gamma"] == g]
        look_tab.append([g, med([r["speedup"] for r in rs]), min(r["speedup"] for r in rs),
                         max(r["speedup"] for r in rs), statistics.mean(r["tokens_per_round"] for r in rs),
                         med([r["host_idle_ms_per_round"] for r in rs])])
    table(f"J5 {J5} prompt lookup (16 prompts)", ["gamma", "median", "min", "max", "tok/round", "host idle ms/rd"],
          look_tab)
    look_alpha = fit_alpha(statistics.mean(r["tokens_per_round"] for r in look["rows"] if r["gamma"] == look_best),
                           look_best)

    # ---- J5 oracle
    c_orc = orc["draft_step_ms"][0]["ms"] / orc["baseline"][0]["tpot_ms"]
    # the oracle's alpha is an iid per-guess rate; the realized accept_rate (accepted / proposed) is not,
    # so compare on the iid alpha that gives the measured tokens per round
    orc_tab, cross = [], {}
    for g in sorted({r["gamma"] for r in orc["rows"]}):
        rs = sorted((r for r in orc["rows"] if r["gamma"] == g), key=lambda r: r["alpha"])
        for r in rs:
            r["fit"] = fit_alpha(r["tokens_per_round"], g)
            orc_tab.append([g, r["alpha"], r["fit"], r["accept_rate"], r["speedup"],
                            r["model_catchup_tpot_ms"] / r["tpot_ms"]])
        for a, b in zip(rs, rs[1:]):
            if a["speedup"] < 1 <= b["speedup"]:
                cross[g] = a["fit"] + (1 - a["speedup"]) / (b["speedup"] - a["speedup"]) * (b["fit"] - a["fit"])
    table(f"J5 oracle draft, graph draft cost c = {c_orc:.3f}", ["gamma", "alpha", "iid alpha from tok/round",
          "accepted/proposed", "speedup", "model/measured tpot"], orc_tab)
    print("measured break-even alpha per gamma:", {g: round(x, 3) for g, x in cross.items()})
    pred = {g: fit_break_even(c_orc, g, v) for g in cross}
    print("model (with catch-up) break-even per gamma:", {g: round(x, 3) for g, x in pred.items()})

    # ---- J5 batch, J3 growth, long prompt
    # J2's teacher-forced lockstep simulation on the 120 prompts, priced with this run's step costs
    bt = []
    for r in bat["rows"]:
        b, g = r["batch"], r["gamma"]
        sim = acc["domains"]["all"]["draft_tokens_per_round"][g - 1] if b == 1 else next(
            x["tokens_per_round"] for x in acc["lockstep"] if x["order"] == "mixed" and x["batch"] == b
            and x["gamma"] == g)
        pred = sim * r["base_tpot_ms"] / (g * r["draft_ms"] + r["verify_ms"])
        bt.append([b, g, r["speedup"], r["tokens_per_round"], r["accept_rate"], r["row_accept_rate"],
                   r["draft_ms"], r["verify_ms"], r["base_tpot_ms"], sim, pred])
    table(f"J5 lockstep batch (graph draft, Sherlock 512)", ["batch", "gamma", "speedup", "tok/round",
          "batch accept", "row accept", "draft ms", "verify ms", "base tpot", "J2 sim tok/round",
          "J2 sim speedup (no catch-up)"], bt)
    grow = []
    for b in (1, 2, 4, 8):
        for ctx in (512, 2048, 4096):
            t = tm["target", None, b, ctx]
            grow.append([b, ctx, t, tm["verify", 4, b, ctx] / t, tm["draft", "graph", b, ctx] / t,
                         tm["draft", "full", b, ctx] / t, tm["draft", "eager", b, ctx] / t])
    table(f"J3 growth with batch and context", ["batch", "ctx", "target ms", "verify k4 / step", "c graph",
                                                "c full", "c eager"], grow)
    table(f"J5 4096-token prompt", ["level", "gamma", "speedup", "tok/round", "accept", "draft ms", "verify ms",
                                    "base tpot", "tokens_match"],
          [[r["level"], r["gamma"], r["speedup"], r["tokens_per_round"], r["accept_rate"], r["draft_ms"],
            r["verify_ms"], r["base_tpot_ms"], r["tokens_match"]] for r in lng["rows"]])

    # ---- J6 profile
    ranges = {r["range"]: r for r in read_csv(prof / "spec_ncu_ranges.csv")}
    steps = {r["region"]: r for r in read_csv(prof / "nsys_steps_summary.csv")}

    def per_step(tag, n):
        lay, head = ranges[f"{tag}:layer{8 if tag.startswith('draft') else 3}"], ranges[f"{tag}:lm_head"]
        wl, wh = float(lay["duration_us"]) * n, float(head["duration_us"])
        out = {k: (float(lay[k]) * wl + float(head[k]) * wh) / (wl + wh) for k in ("dram_pct", "sm_pct", "tensor_pct")}
        out["kernels_per_layer"] = int(lay["kernels"])
        out["ncu_ms"] = (wl + wh) / 1e3
        return out
    pr = {lv: per_step(f"draft_{lv}", LAYERS["draft"]) for lv in LEVELS}
    pr["target"] = per_step("target_step", LAYERS["target"])
    pr["verify k4"] = per_step("verify_k4", LAYERS["target"])
    for lv in LEVELS:
        s = steps[f"decode_b1_{lv}_draft"]
        pr[lv]["launches"] = float(s["median_kernels"])
        pr[lv]["nsys_busy_ms"] = float(s["median_gpu_busy_us"]) / 1e3
        pr[lv]["host_ms"] = float(s["median_host_wall_us"]) / 1e3
    # graph replays are not traced kernel by kernel, so their busy time is not in nsys. Their kernels are the
    # fused ones (graph) or fewer (full); scale the ncu time by the fused level's nsys/ncu ratio as an estimate.
    # J8 traced the graph nodes, so it replaces that estimate when it exists
    scale = pr["fused"]["nsys_busy_ms"] / pr["fused"]["ncu_ms"]
    j8 = {r["region"]: r for r in read_csv(nsys8)} if nsys8 else {}
    for lv in LEVELS:
        if lv in ("eager", "fused"):
            busy = pr[lv]["nsys_busy_ms"]
        elif j8:
            busy = float(j8[f"decode_b1_{lv}_draft"]["median_gpu_busy_us"]) / 1e3
        else:
            busy = pr[lv]["ncu_ms"] * scale
        pr[lv]["busy_pct"] = min(100.0, busy / draft[lv] * 100)
        pr[lv]["busy_est"] = lv not in ("eager", "fused") and not j8
    table(f"J6 {J6}{f' (graph/full busy from J8 {job_of(nsys8.parent)})' if j8 else ''} per step (ncu duration-weighted over 1 layer x n + lm_head; nsys per draft step)",
          ["", "DRAM %", "SM %", "tensor %", "kernels/layer", "launches/step", "GPU busy % of J3 step",
           "host ms/step (nsys)"],
          [[k, p["dram_pct"], p["sm_pct"], p["tensor_pct"], p["kernels_per_layer"], p.get("launches", ""),
            f"{p['busy_pct']:.0f}{' est' if p['busy_est'] else ''}" if "busy_pct" in p else "",
            p.get("host_ms", "")] for k, p in pr.items()])
    if nsys8:
        keys = ["rounds", "draft_steps"] + [f"median_round_{k}" for k in ("draft_us", "verify_us", "gap_us", "span_us",
                                                                          "busy_pct")]
        table(f"J8 {job_of(nsys8.parent)} per round (nsys, graph nodes traced, gamma 2, 64 tokens)",
              ["level", "rounds", "draft steps", "draft us", "verify us", "gap us", "round us", "GPU busy %"],
              [[r["level"]] + [r.get(k, "") for k in keys] for r in read_csv(nsys8.parent / "spec_nsys_rounds.csv")])
    ties()

    # ---- energy
    en = []
    for lv in LEVELS:
        for g in gammas:
            rs = by[lv, g]
            # phase energies from J3: g draft steps + verify of g + 1 rows + catch-ups, per token
            tok = statistics.mean(r["tokens_per_round"] for r in rs)
            catch = statistics.mean(r["catchups"] / r["rounds"] for r in rs)
            ej = power["verify", g + 1]["j_per_call"] if ("verify", g + 1) in power else None
            est = (g + catch) * power["draft", lv]["j_per_call"] / tok + ej / tok if ej else None
            en.append([lv, g, med([r["decode_j_per_token"] for r in rs]),
                       med([r["base_decode_j_per_token"] for r in rs]),
                       med([r["decode_j_per_token"] / r["base_decode_j_per_token"] for r in rs]), est or ""])
    table(f"energy per token (J4 NVML, decode only)", ["level", "gamma", "J/token", "plain J/token", "ratio",
                                                       "J3 phase estimate"], en)

    figures(locals())
    gpu_compare(tm, rows)


def gpu_compare(tm, rows):
    # J16: the same draft ladder on an A100 (timing and NVML energy only), against J3/J4 on the A40.
    # J21 reran the A100 ladder on 24 prompts; its end-to-end rows replace J16's when present (step costs stay J16's)
    bench = latest("spec_bench_*_a100_ladder.json")
    if not bench:
        return
    job = job_of(bench)
    cost100 = load(f"spec_cost_{job}.json")
    rerun = latest("spec_bench_*_a100_ladder24.json")
    b100 = load((rerun or bench).name)
    e2e_job = f"J21 {job_of(rerun)}" if rerun else f"J16 {job}"
    tm100 = {(r["phase"], r.get("level", r.get("k")), r["batch"], r["context"]): r["median_ms"]
             for r in cost100["timing"]}
    gpus = {"A40": tm, "A100": tm100}
    out = []
    for b, ctx in [(1, 512), (1, 2048), (8, 512), (8, 2048)]:
        for name, t in gpus.items():
            T = t["target", None, b, ctx]
            out.append([name, b, ctx, T, t["verify", 5, b, ctx] / T] + [t["draft", lv, b, ctx] / T for lv in LEVELS])
    table(f"step cost, A40 (J3 {J3}) vs A100 (J16 {job})", ["gpu", "batch", "ctx", "target ms", "verify k5 / step"]
          + [f"c {lv}" for lv in LEVELS], out)
    print("A40 / A100 step time, b1 ctx 512:", {k: round(tm[k[0], k[1], 1, 512] / tm100[k[0], k[1], 1, 512], 2)
                                                  for k in [("target", None)] + [("draft", lv) for lv in LEVELS]})
    en = {name: {(e["phase"], e.get("level", e.get("k"))): e for e in load(f"spec_cost_{j}.json")["energy"]}
          for name, j in (("A40", J3), ("A100", job))}
    table("energy per call (NVML)", ["phase", "A40 J", "A40 W", "A100 J", "A100 W"],
          [[f"{k[0]} {k[1] or ''}", en["A40"][k]["j_per_call"], en["A40"][k]["avg_w"], en["A100"][k]["j_per_call"],
            en["A100"][k]["avg_w"]] for k in en["A100"]])

    # end to end on the same prompts and gammas (A40 from J4, which has these 8 prompts)
    ids = {r["id"] for r in b100["rows"]}
    gammas = sorted({r["gamma"] for r in b100["rows"]})
    runs = {"A40": [r for r in rows if r["id"] in ids and r["gamma"] in gammas], "A100": b100["rows"]}
    e2e, best, ratio = [], {}, []
    for lv in LEVELS:
        for g in gammas:
            line = [lv, g]
            sp_by = {}
            for name, rs in runs.items():
                rs = [r for r in rs if r["level"] == lv and r["gamma"] == g]
                sp = med([r["speedup"] for r in rs])
                ci = boot_ci([r["speedup"] for r in rs])
                sp_by[name] = {r["id"]: r["speedup"] for r in rs}
                line += [sp, f"[{ci[0]:.2f}, {ci[1]:.2f}]", statistics.mean(r["tokens_per_round"] for r in rs),
                         statistics.mean((r["model_catchup_tpot_ms"] - r["tpot_ms"]) / r["tpot_ms"] * 100 for r in rs),
                         med([r["decode_j_per_token"] / r["base_decode_j_per_token"] for r in rs])]
                if sp > best.get((name, lv), (0,))[0]:
                    best[name, lv] = (sp, g, ci)
            e2e.append(line)
            x = [sp_by["A100"][i] / sp_by["A40"][i] for i in sp_by["A100"] if i in sp_by["A40"]]
            ratio.append([lv, g, len(x), med(x), *boot_ci(x)])
    table(f"end to end, same {len(ids)} prompts, A100 from {e2e_job} (median speedup [95% CI]; model err %; "
          "J/token vs plain)",
          ["level", "gamma"] + [f"{n} {k}" for n in runs for k in ("speedup", "CI", "tok/round", "model err %",
                                                                   "J ratio")], e2e)
    table("A100 / A40 speedup, paired by prompt (median, 95% bootstrap CI)",
          ["level", "gamma", "prompts", "median ratio", "CI lo", "CI hi"], ratio)

    fig, axs = plt.subplots(1, 3, figsize=(10.4, 2.7), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    gcol = {"A40": "#8fb3d9", "A100": "#1f4e79"}
    names = LEVELS + ["target"]
    y = np.arange(len(names))[::-1]
    for i, (name, t) in enumerate(gpus.items()):
        T = t["target", None, 1, 512]
        ms = [t["draft", lv, 1, 512] for lv in LEVELS] + [T]
        yy = y + (0.2 if i == 0 else -0.2)
        axs[0].barh(yy, ms, height=0.38, color=gcol[name], label=name)
        axs[1].barh(yy[:4], [m / T for m in ms[:4]], height=0.38, color=gcol[name])
        for yi, m in zip(yy, ms):
            axs[0].text(m + 0.4, yi, f"{m:.2f}", va="center", fontsize=7)
        for yi, m in zip(yy[:4], ms[:4]):
            axs[1].text(m / T + 0.02, yi, f"{m / T:.2f}", va="center", fontsize=7)
    axs[0].set_yticks(y, ["1B eager", "1B fused", "1B graph", "1B full", "7B target"])
    axs[0].set_xlim(0, 30)
    axs[0].set_xlabel("ms per decode step (batch 1, ctx 512)")
    axs[0].set_title("Step time (J3, J16)", loc="left", fontsize=9)
    axs[0].legend(fontsize=7, loc="upper right")
    axs[1].axvline(1, color="#333333", lw=0.8)
    axs[1].set_yticks(y[:4], LEVELS)
    axs[1].set_xlim(0, 1.8)
    axs[1].set_xlabel("c = draft step / target step")
    axs[1].set_title("Draft cost ratio c", loc="left", fontsize=9)
    y2 = np.arange(4)[::-1]
    for i, name in enumerate(gpus):
        yy = y2 + (0.2 if i == 0 else -0.2)
        sp = [best[name, lv][0] for lv in LEVELS]
        axs[2].barh(yy, sp, height=0.38, color=gcol[name], xerr=yerr(sp, [best[name, lv][2] for lv in LEVELS]),
                    error_kw={"ecolor": "#333333", "elinewidth": 0.8, "capsize": 2})
        for yi, lv in zip(yy, LEVELS):
            axs[2].text(best[name, lv][2][1] + 0.03, yi, f"{best[name, lv][0]:.2f}x (γ={best[name, lv][1]})",
                        va="center", fontsize=7)
    axs[2].axvline(1, color="#333333", lw=0.8)
    axs[2].set_yticks(y2, LEVELS)
    axs[2].set_xlim(0, 2.1)
    axs[2].set_xlabel(f"median speedup [95% CI], same {len(ids)} prompts, γ {'/'.join(map(str, gammas))}")
    axs[2].set_title(f"Best speedup (J4, {e2e_job.split()[0]})", loc="left", fontsize=9)
    for ax in axs:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "d9_gpu_compare")


def ties():
    # J9: top-1 minus top-2 target logit at the first divergence, plain step vs verify
    found = sorted(RES.glob("spec_bench_*_ties_*.json"))
    if not found:
        return
    job = max(job_of(f) for f in found)
    rs = [r for f in found if job_of(f) == job for r in load(f.name)["rows"]]
    split = {(r["id"], r["gamma"]): r["margins"]["first_divergence"] for r in rs if r["kind"] == "model"}
    out = []
    for r in rs:
        m = r["margins"]
        j = split.get((r["id"], r["gamma"]))
        at = f"{m['plain_gap'][j]:.3f} / {m['verify_gap'][j]:.3f}" if j and m["verify_gap"][j] is not None else "-"
        tops = [f"{m[k][2]}/{m[k][3]}" if k in m else "-" for k in ("plain_top2", "verify_top2")]
        out.append([r["id"], r["kind"], r["gamma"], m["first_divergence"], m.get("plain_div_gap", "-"),
                    m.get("verify_div_gap", "-"), tops[0], tops[1], m.get("swapped", "-"),
                    m.get("plain_gap_rank", "-"), m.get("median_top1_shift", "-"), at])
    table(f"J9 {job} near ties (target logits, top-1 minus top-2)",
          ["id", "draft", "gamma", "first div", "plain gap", "verify gap", "plain top1/top2", "verify top1/top2",
           "swapped", "plain gap rank", "median |top-1 shift| before", "plain / verify gap at the model split"], out)


def fit_break_even(c, g, v):
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if model_speedup(c, mid, g, v) < 1 else (lo, mid)
    return hi


def figures(d):
    lad_tab, best, c, draft, T, v = d["lad_tab"], d["best"], d["c"], d["draft"], d["T"], d["v"]

    # F1: draft step time vs the target step, and the best speedup each level gets
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    names = LEVELS + ["target"]
    ms = [draft[lv] for lv in LEVELS] + [T]
    y = np.arange(len(names))[::-1]
    a1.barh(y, ms, color=[COLOR[lv] for lv in LEVELS] + [GRAY], height=0.6)
    for yi, n, m in zip(y, names, ms):
        a1.text(m + 0.4, yi, f"{m:.1f} ms" + (f"  (c = {m / T:.2f})" if n != "target" else ""), va="center",
                fontsize=8)
    a1.set_yticks(y, ["1B eager", "1B fused", "1B graph", "1B full", "7B target"])
    a1.set_xlim(0, 37)
    a1.set_xlabel("ms per decode step (A40, batch 1, ctx 512)")
    a1.set_title("Draft step cost (J3)", loc="left", fontsize=9)
    a1.grid(axis="y", visible=False)
    sp = [best[lv][2] for lv in LEVELS]
    err = [[best[lv][2] - best[lv][3] for lv in LEVELS], [best[lv][4] - best[lv][2] for lv in LEVELS]]
    y2 = np.arange(4)[::-1]
    a2.barh(y2, sp, color=[COLOR[lv] for lv in LEVELS], height=0.6, xerr=err,
            error_kw={"ecolor": "#333333", "elinewidth": 0.8, "capsize": 2})
    a2.axvline(1, color="#333333", lw=0.8)
    for yi, lv in zip(y2, LEVELS):
        a2.text(best[lv][4] + 0.04, yi, f"{best[lv][2]:.2f}x  (γ={best[lv][1]})", va="center", fontsize=8)
    a2.set_yticks(y2, LEVELS)
    a2.set_xlim(0, 2.15)
    a2.set_xlabel("speedup over plain APE decode")
    a2.set_title(f"Best speedup, median of {d['n_prompts']} prompts ({d['short']})", loc="left", fontsize=9)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "f1_draft_cost")

    # F2: what limits the draft
    pr, power, idle_w = d["pr"], d["power"], d["idle_w"]
    fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.5))
    x = np.arange(4)
    cols = [COLOR[lv] for lv in LEVELS]
    ax = axs[0]
    ax.bar(x, [pr[lv]["busy_pct"] for lv in LEVELS], color=cols, width=0.65,
           hatch=["///" if pr[lv]["busy_est"] else "" for lv in LEVELS], edgecolor="white")
    for xi, lv in zip(x, LEVELS):
        ax.text(xi, pr[lv]["busy_pct"] + 2, f"{pr[lv]['busy_pct']:.0f}%" + ("*" if pr[lv]["busy_est"] else ""),
                ha="center", fontsize=8)
    ax.set_title("GPU busy, % of step", loc="left", fontsize=9)
    ax.set_ylim(0, 115)
    ax = axs[1]
    ax.bar(x, [pr[lv]["launches"] for lv in LEVELS], color=cols, width=0.65)
    for xi, lv in zip(x, LEVELS):
        ax.text(xi, pr[lv]["launches"] * 1.15, f"{pr[lv]['launches']:.0f}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 4000)
    ax.set_title("Host launches per step", loc="left", fontsize=9)
    ax = axs[2]
    for i, (k, lab) in enumerate([("dram_pct", "DRAM"), ("sm_pct", "SM"), ("tensor_pct", "tensor")]):
        vals = [pr[lv][k] for lv in LEVELS] + [pr["target"][k]]
        ax.bar(np.arange(5) + (i - 1) * 0.27, vals, width=0.25, color=["#333333", "#888888", "#cccccc"][i],
               label=lab)
    ax.set_xticks(np.arange(5), LEVELS + ["7B"])
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, loc="upper left", ncol=3, handlelength=1)
    ax.set_title("ncu % of peak (time weighted)", loc="left", fontsize=9)
    ax = axs[3]
    ws = [power["draft", lv]["avg_w"] for lv in LEVELS] + [power["verify", 4]["avg_w"], power["target", None]["avg_w"]]
    ax.bar(np.arange(6), ws, color=cols + [GRAY, GRAY], width=0.65)
    ax.axhline(idle_w, color="#333333", lw=0.8, ls="--")
    ax.axhline(300, color="#333333", lw=0.8, ls=":")
    ax.text(5.4, idle_w + 6, "idle", fontsize=7, ha="right")
    ax.text(3.6, 306, "power cap", fontsize=7, ha="right")
    for xi, w in enumerate(ws):
        ax.text(xi, w + 6, f"{w:.0f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(6), LEVELS + ["verify", "7B"], rotation=40, ha="right")
    ax.set_ylim(0, 330)
    ax.set_title("Average power, W (J3)", loc="left", fontsize=9)
    for ax in axs[:2]:
        ax.set_xticks(x, LEVELS, rotation=30)
    for ax in axs:
        ax.grid(axis="x", visible=False)
    axs[2].tick_params(axis="x", rotation=30)
    if any(pr[lv]["busy_est"] for lv in LEVELS):
        fig.text(0.01, -0.06, "* graph replays are not traced per kernel by nsys: busy time estimated from ncu kernel "
                 "times scaled by the fused level's nsys/ncu ratio.", fontsize=7, color=GRAY)
    else:
        fig.text(0.01, -0.06, "GPU busy of graph/full from nsys with per-node CUDA graph trace (J8).", fontsize=7,
                 color=GRAY)
    fig.tight_layout()
    save(fig, "f2_draft_limits")

    # F3: break-even chart
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    cs = np.linspace(0.0, 1.0, 201)
    al = np.linspace(0.0, 0.999, 300)
    G = range(1, 8)
    S = np.array([[max(model_speedup(ci, ai, g, v) for g in G) for ci in cs] for ai in al])
    S0 = np.array([[max(model_speedup(ci, ai, g, v, False) for g in G) for ci in cs] for ai in al])
    ax.contourf(cs, al, S, levels=[1, 100], colors=["#dceefc"])
    ax.contour(cs, al, S, levels=[1], colors=["#1f4e79"], linewidths=1.2)
    ax.contour(cs, al, S0, levels=[1], colors=["#1f4e79"], linewidths=0.8, linestyles="--")
    cl = ax.contour(cs, al, S, levels=[1.5, 2.0], colors=["#8fb3d9"], linewidths=0.6)
    ax.clabel(cl, fmt=lambda s: f"{s:.1f}x", fontsize=7)
    ax.text(0.55, 0.93, "speculation wins", fontsize=8, color="#1f4e79")
    ax.text(0.70, 0.40, "speculation loses", fontsize=8, color=GRAY)
    # measured oracle break-even (graph draft cost, realized accept rate), best over gamma
    ce = d["c_orc"]
    ax.plot([ce], [min(d["cross"].values())], marker="*", ms=12, color="#333333", ls="none", zorder=5,
            label="measured break-even (oracle)")
    for lv in LEVELS:
        ax.plot(c[lv], d["fit"][lv], marker=MARK[lv], ms=8, color=COLOR[lv], mec="white", mew=1.0, ls="none",
                zorder=6, label=f"{lv} ({best[lv][2]:.2f}x)")
    ax.annotate("", xy=(c["full"] + 0.01, d["fit"]["full"]), xytext=(c["eager"] - 0.015, d["fit"]["eager"]),
                arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.8})
    ax.text(0.47, d["fit"]["full"] - 0.11, "same model,\nfaster kernels", fontsize=7,
            color=GRAY, ha="center")
    # domains: unlabeled ticks at the full draft's c, values listed next to the legend
    for name, a in d["dom_fit"].items():
        ax.plot(c["full"], a, marker="_", ms=10, color="#333333", ls="none", zorder=4,
                label="J2 domains" if name == "code" else None)
    for name in ("code", "fiction"):
        ax.text(c["full"] - 0.03, d["dom_fit"][name], name, fontsize=6.5, ha="right", va="center")
    fig.text(0.70, 0.40, "domain α (iid, J2):\n" + "\n".join(
        f"{n} {a:.2f}" for n, a in sorted(d["dom_fit"].items(), key=lambda x: -x[1])), fontsize=7, va="top")
    ax.plot(0.0, d["look_alpha"], marker="P", ms=8, color="#6a4ce2", ls="none", clip_on=False, zorder=6,
            label=f"prompt lookup ({max(r[1] for r in d['look_tab']):.2f}x)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("draft cost ratio  c = draft step / target step")
    ax.set_ylabel("acceptance α (iid equivalent)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Where speculation pays off (A40, batch 1, best γ ≤ 7)", loc="left", fontsize=9)
    fig.text(0.01, -0.04, "Solid: round-cost model with measured verify cost and our catch-up step; dashed: without "
             "catch-up. Ticks: J2 domains at the full draft's c.", fontsize=7, color=GRAY)
    fig.tight_layout()
    save(fig, "f3_break_even")

    # F4: speedup vs gamma per level, and by domain
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1, 1.25]})
    for lv in LEVELS:
        rs = [r for r in lad_tab if r[0] == lv]
        g = [r[1] for r in rs]
        a1.fill_between(g, [r[3] for r in rs], [r[4] for r in rs], color=COLOR[lv], alpha=0.18, lw=0)
        a1.plot(g, [r[2] for r in rs], marker=MARK[lv], color=COLOR[lv], lw=2, ms=6, label=lv)
        a1.errorbar([x + (LEVELS.index(lv) - 1.5) * 0.06 for x in g], [r[2] for r in rs],
                    yerr=yerr([r[2] for r in rs], [(r[9], r[10]) for r in rs]), fmt="none", ecolor=COLOR[lv],
                    elinewidth=1, capsize=2)
        a1.text(4.12, rs[-1][2], lv, color="#333333", fontsize=8, va="center")
    a1.axhline(1, color="#333333", lw=0.8)
    a1.set_xticks([1, 2, 3, 4])
    a1.set_xlim(0.8, 4.7)
    a1.set_xlabel("γ (guesses per round)")
    a1.set_ylabel("speedup\n(median, 95% CI; band p25-p75)")
    a1.set_title(f"Speedup vs γ, {d['n_prompts']} prompts ({d['short']})", loc="left", fontsize=9)
    a1.legend(fontsize=7, loc="upper left")
    names = sorted(d["dom_sp"], key=d["dom_sp"].get)
    yy = np.arange(len(names))
    a2.barh(yy, [d["dom_sp"][n] for n in names], color=COLOR["full"], height=0.55, label=f"full draft, γ={best['full'][1]}")
    a2.plot([d["look_sp"][n] for n in names], yy, marker="P", color="#6a4ce2", ls="none", ms=7,
            label=f"prompt lookup, γ={d['look_best']}")
    for yi, n in zip(yy, names):
        a2.text(max(d["dom_sp"][n], d["look_sp"][n]) + 0.07, yi, f"{d['dom_sp'][n]:.2f}x  α={d['dom'][n]['alpha']:.2f}", va="center",
                fontsize=7)
    a2.axvline(1, color="#333333", lw=0.8)
    a2.set_yticks(yy, names)
    a2.set_xlim(0, 2.5)
    a2.set_xlabel(f"speedup (median of {d['n_prompts'] // 8} prompts; α from J2, 15 prompts)")
    a2.set_title("By domain", loc="left", fontsize=9)
    a2.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "f4_speedup")

    # F5: where the gain disappears
    bat, tm, lng = d["bat"], d["tm"], d["lng"]
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.6))
    ax = axs[0]
    for g, ls in zip((1, 2, 3), ("-", "--", ":")):
        rs = sorted((r for r in bat["rows"] if r["gamma"] == g), key=lambda r: r["batch"])
        ax.plot([r["batch"] for r in rs], [r["speedup"] for r in rs], marker=MARK["graph"], color=COLOR["graph"],
                ls=ls, lw=1.6, label=f"γ={g}")
    ax.axhline(1, color="#333333", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel("lockstep batch")
    ax.set_title("Speedup, graph draft (J5)", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax = axs[1]
    for g, ls in zip((1, 2, 3), ("-", "--", ":")):
        rs = sorted((r for r in bat["rows"] if r["gamma"] == g), key=lambda r: r["batch"])
        ax.plot([r["batch"] for r in rs], [r["accept_rate"] for r in rs], color=COLOR["graph"], ls=ls, lw=1.6,
                marker=MARK["graph"], label=f"batch (min), γ={g}")
        ax.plot([r["batch"] for r in rs], [r["row_accept_rate"] for r in rs], color=LIGHT, ls=ls, lw=1.2)
    ax.text(8, 0.62, "each row alone", fontsize=7, color=GRAY, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("lockstep batch")
    ax.set_title("Acceptance (J5)", loc="left", fontsize=9)
    ax = axs[2]
    for lv in ("graph", "full"):
        for ctx, ls in zip((512, 4096), ("-", "--")):
            ax.plot([1, 2, 4, 8], [tm["draft", lv, b, ctx] / tm["target", None, b, ctx] for b in (1, 2, 4, 8)],
                    color=COLOR[lv], marker=MARK[lv], ls=ls, lw=1.6, ms=5, label=f"{lv}, ctx {ctx}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_ylim(0, 0.35)
    ax.set_xlabel("batch")
    ax.set_title("Draft cost ratio c (J3)", loc="left", fontsize=9)
    ax.legend(fontsize=6.5)
    ax = axs[3]
    for ctx, ls in zip((512, 2048, 4096), ("-", "--", ":")):
        ax.plot([1, 2, 4, 8], [tm["verify", 4, b, ctx] / tm["target", None, b, ctx] for b in (1, 2, 4, 8)],
                color=GRAY, ls=ls, marker="o", ms=4, lw=1.4, label=f"ctx {ctx}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel("batch")
    ax.set_title("Verify 4 rows / target step (J3)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    best_long = {lv: max((r for r in lng["rows"] if r["level"] == lv), key=lambda r: r["speedup"]) for lv in
                 ("graph", "full")}
    axs[0].text(0.98, 0.97, "4096-token prompt, b1:\n" + "\n".join(
        f"{lv} {r['speedup']:.2f}x (γ={r['gamma']})" for lv, r in best_long.items()),
        transform=axs[0].transAxes, fontsize=7, ha="right", va="top", color="#333333")
    fig.tight_layout()
    save(fig, "f5_batch_context")

    # F6: energy per token and power split
    en, power = d["en"], d["power"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    base = med([r[3] for r in en])
    vals = [next(r[2] for r in en if r[0] == lv and r[1] == best[lv][1]) for lv in LEVELS]
    ests = [next(r[5] for r in en if r[0] == lv and r[1] == best[lv][1]) for lv in LEVELS]
    x = np.arange(5)
    a1.bar(x, [base] + vals, color=[GRAY] + [COLOR[lv] for lv in LEVELS], width=0.65)
    a1.plot(x[1:], ests, marker="_", ms=16, mew=2, color="#333333", ls="none", label="J3 phase estimate")
    for xi, val in zip(x, [base] + vals):
        a1.text(xi, val + 0.2, f"{val:.2f}", ha="center", fontsize=7.5)
    a1.set_xticks(x, ["plain"] + [f"{lv}\nγ={best[lv][1]}" for lv in LEVELS])
    a1.set_ylim(0, 11)
    a1.set_ylabel("J per token (decode, NVML)")
    a1.set_title("Energy per token (J4)", loc="left", fontsize=9)
    a1.legend(fontsize=7, loc="upper right")
    a1.grid(axis="x", visible=False)
    # one round at each level's best gamma: time and power of the draft part and the verify part
    for i, lv in enumerate(LEVELS):
        g = best[lv][1]
        td = g * draft[lv]
        tv = d["verify"][g + 1]
        wd, wv = power["draft", lv]["avg_w"], power["verify", g + 1]["avg_w"]
        a2.barh(i, td, color=COLOR[lv], height=0.55)
        a2.barh(i, tv, left=td, color=GRAY, height=0.55)
        a2.text(td / 2, i, f"{wd:.0f} W", ha="center", va="center", fontsize=7, color="white")
        a2.text(td + tv / 2, i, f"{wv:.0f} W", ha="center", va="center", fontsize=7, color="white")
    a2.barh([], [], color=GRAY, label="7B verify")
    a2.legend(fontsize=7, loc="lower right")
    a2.set_yticks(range(4), [f"{lv} γ={best[lv][1]}" for lv in LEVELS])
    a2.invert_yaxis()
    a2.set_xlabel("ms per round (J3): draft steps + verify")
    a2.set_title("Power split by phase (J3)", loc="left", fontsize=9)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "f6_energy")


if __name__ == "__main__":
    main()
