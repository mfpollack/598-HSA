import itertools
import json
import random
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spec_accept import lockstep

# Experiment 6: batched speculative decoding, simulated on CPU.
# Replays the J2 teacher-forced match vectors and prices each round with J3 step costs.
# Policies: lockstep (what speculative_decode does), per-row acceptance (vLLM style), plain batched decode.
# usage: PYTHONPATH=.. python spec_batch_sim.py   (reads results/, writes results/spec_batch_sim.json and figs/d6_batching.*)

HERE = Path(__file__).parent
RES = HERE / "results"
FIGS = HERE / "figs"
J2, J3, J5 = "24795768", "24795769", "24803177"
BATCHES = (1, 2, 4, 8)
# beyond J3, priced with a linear fit (extrapolation). Past ~64 rows at ctx 512 the 7B + 1B caches
# would not fit in the A40's 48 GB (est.).
EXTRA = (16, 32, 64)
GAMMAS = (1, 2, 3, 4)
LEVELS = ("graph", "full")
CTXS = (512, 2048, 4096)
SEEDS = 300
COLOR = {"graph": "#00b894", "full": "#257de0"}
GRAY, LIGHT = "#666666", "#bbbbbb"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100})


def load_costs(path):
    # (phase, k or level, batch, context) -> median ms; target uses k = None
    return {(r["phase"], r.get("k") or r.get("level"), r["batch"], r["context"]): r["median_ms"]
            for r in json.loads(Path(path).read_text())["timing"]}


def measured_price(t):
    # (target, verify, draft) ms at batch b, linear in context between the J3 contexts (clamped to 512..4096)
    def price(level, b, gamma, ctx):
        at = lambda key: float(np.interp(ctx, CTXS, [t[key + (c,)] for c in CTXS]))
        return at(("target", None, b)), at(("verify", gamma + 1, b)), at(("draft", level, b))
    return price


def fitted_price(t):
    # ctx 512 only: target = a + c*B, verify = a + b*B*k + c*B, draft = a + b*B. Used past B = 8.
    def fit(xs, ys):
        coef = np.linalg.lstsq(np.array(xs, float), np.array(ys, float), rcond=None)[0]
        return coef, max(abs(np.array(xs) @ coef / np.array(ys) - 1))
    tgt = fit([[1, b] for b in BATCHES], [t["target", None, b, 512] for b in BATCHES])
    ver = fit([[1, b * k, b] for b in BATCHES for k in range(1, 9)],
              [t["verify", k, b, 512] for b in BATCHES for k in range(1, 9)])
    dr = {lv: fit([[1, b] for b in BATCHES], [t["draft", lv, b, 512] for b in BATCHES]) for lv in LEVELS}
    errs = {"target": tgt[1], "verify": ver[1], **{f"draft_{lv}": dr[lv][1] for lv in LEVELS}}

    def price(level, b, gamma, ctx):
        return tgt[0] @ [1, b], ver[0] @ [1, b * (gamma + 1), b], dr[level][0] @ [1, b]
    return price, errs


def per_row(queue, b, gamma, finish):
    # each row keeps its own accepted guesses; all rows share one round (gamma batched draft steps +
    # one batched verify). A finished row takes the next prompt from queue (continuous batching); with
    # queue exhausted the slot idles. Stops after the round where `finish` sequences are done.
    # Returns rounds, catch-up rounds, tokens, and per sequence (start round, start catchups, end, end, tokens).
    slots = [[next(queue, None), 1, 0, 0] for _ in range(b)]
    rounds = catchups = tokens = 0
    seqs = []
    while len(seqs) < finish and any(s[0] for s in slots):
        catch = False
        for s in slots:
            m, i = s[0], s[1]
            if m is None:
                continue
            a = 0
            while a < gamma and i + a < len(m) and m[i + a]:
                a += 1
            tokens += min(a + 1, len(m) - i)
            s[1] = i + a + 1
            # like speculative_decode: a row whose guesses all passed needs one more draft step; the
            # batched draft runs it for the whole batch if any row needs it
            catch |= a == gamma
        rounds += 1
        catchups += catch
        for s in slots:
            if s[0] is not None and s[1] >= len(s[0]):
                seqs.append((s[2], s[3], rounds, catchups, len(s[0]) - 1))
                s[:] = [next(queue, None), 1, rounds, catchups]
    return rounds, catchups, tokens, seqs


def run_lockstep(matches, gamma):
    # rows advance by the shortest accepted prefix; catch-up when even the shortest took all gamma
    rounds = lockstep(matches, gamma)
    return len(rounds), sum(a == gamma for a in rounds), len(matches) * (min(map(len, matches)) - 1)


def round_ms(price, level, b, gamma, ctx):
    tgt, ver, dr = price(level, b, gamma, ctx)
    return tgt, gamma * dr + ver, dr


def pct(xs, q):
    return float(np.percentile(xs, q))


def summary(xs):
    return {"mean": statistics.mean(xs), "p10": pct(xs, 10), "p90": pct(xs, 90)}


def groups(prompts, order, b, seed):
    # random prompt order: one random domain (same_domain) or all 120 prompts (mixed). The lockstep batch is
    # its first b prompts; per-row slots cycle through it. Context = mean prompt + half the 128 new tokens.
    rng = random.Random(seed)
    if order == "same_domain":
        dom = rng.choice(sorted({r["domain"] for r in prompts}))
        pool = [r for r in prompts if r["domain"] == dom]
    else:
        pool = prompts
    perm = rng.sample(pool, len(pool))
    ctx = statistics.mean(r["prompt_len"] for r in perm[:b]) + 64
    return perm, ctx


def simulate(prompts, price, batches, seeds, orders=("same_domain", "mixed"), lock=True):
    rows = []
    for order, b, gamma in itertools.product(orders, batches, GAMMAS):
        res = {lv: {"lockstep": [], "per_row": [], "per_row_static": [], "lat_lockstep": [], "lat_per_row": [],
                    "lat_plain": []} for lv in LEVELS}
        tpr = {"lockstep": [], "per_row": []}
        for seed in range(seeds):
            perm, ctx = groups(prompts, order, b, seed)
            m = [r["draft_matches"] for r in perm]
            pr = per_row(itertools.cycle(m), b, gamma, 3 * b)
            st = per_row(iter(m[:b]), b, gamma, b) if b <= len(m) else None
            ls = run_lockstep(m[:b], gamma) if lock and b <= len(m) else None
            tpr["per_row"].append(pr[2] / pr[0] / b)
            if ls:
                tpr["lockstep"].append(ls[2] / ls[0] / b)
            for lv in LEVELS:
                tgt, rnd, dr = round_ms(price, lv, b, gamma, ctx)
                ms = lambda r, c: r * rnd + c * dr
                x = res[lv]
                # speedup = spec tokens/s over plain tokens/s (b tokens per target step)
                x["per_row"].append(pr[2] / ms(pr[0], pr[1]) / (b / tgt))
                x["lat_per_row"] += [(ms(r1, c1) - ms(r0, c0)) / n for r0, c0, r1, c1, n in pr[3]]
                x["lat_plain"].append(tgt)
                if st:
                    x["per_row_static"].append(st[2] / ms(st[0], st[1]) / (b / tgt))
                if ls:
                    x["lockstep"].append(ls[2] / ms(ls[0], ls[1]) / (b / tgt))
                    x["lat_lockstep"].append(ms(ls[0], ls[1]) / (ls[2] / b))
        for lv in LEVELS:
            out = {"order": order, "batch": b, "gamma": gamma, "level": lv,
                   "tokens_per_round": {k: statistics.mean(v) for k, v in tpr.items() if v}}
            for k, v in res[lv].items():
                if v:
                    out[k] = summary(v)
            rows.append(out)
    return rows


def best(rows, policy, order, level):
    # adaptive gamma: the gamma with the highest mean speedup at each batch size
    out = {}
    for r in rows:
        if r["order"] == order and r["level"] == level and policy in r:
            b = r["batch"]
            if b not in out or r[policy]["mean"] > out[b][policy]["mean"]:
                out[b] = r
    return dict(sorted(out.items()))


def break_even(points):
    # first batch size where speedup falls below 1, interpolated in log2(batch)
    bs = sorted(points)
    for b0, b1 in zip(bs, bs[1:]):
        s0, s1 = points[b0], points[b1]
        if s0 >= 1 > s1:
            return float(2 ** np.interp(0, [s1 - 1, s0 - 1], [np.log2(b1), np.log2(b0)]))
    return None


def validate(prompts, price, measured):
    # lockstep on the fiction prompts (same Sherlock story as J5's 512-token chunks), graph draft, ctx 512,
    # vs the measured J5 lockstep speedup. cost_only prices J5's own accepted counts with J3 costs instead.
    fiction = [r for r in prompts if r["domain"] == "fiction"]
    out = []
    for r in measured:
        b, g = r["batch"], r["gamma"]
        tgt, rnd, dr = round_ms(price, "graph", b, g, 512)
        sims, tpr = [], []
        for seed in range(SEEDS):
            m = [x["draft_matches"] for x in random.Random(seed).sample(fiction, b)]
            n, c, tok = run_lockstep(m, g)
            sims.append(tok / b * tgt / (n * rnd + c * dr))
            tpr.append(tok / b / n)
        steps = r["tokens_per_round"] * r["rounds"]
        cost_only = steps * tgt / (r["rounds"] * rnd + r["catchups"] * dr)
        out.append({"batch": b, "gamma": g, "measured": r["speedup"], "sim": summary(sims),
                    "sim_err": statistics.mean(sims) / r["speedup"] - 1,
                    "cost_only": cost_only, "cost_only_err": cost_only / r["speedup"] - 1,
                    "measured_tokens_per_round": r["tokens_per_round"], "sim_tokens_per_round": statistics.mean(tpr)})
    return out


def j2_check(prompts, j2_table):
    # mean lockstep tokens per round from our random groups next to J2's fixed groups
    out = []
    for r in j2_table:
        if r["gamma"] not in GAMMAS:
            continue
        tpr = []
        for seed in range(SEEDS):
            perm, _ = groups(prompts, r["order"], r["batch"], seed)
            n, _, tok = run_lockstep([x["draft_matches"] for x in perm[:r["batch"]]], r["gamma"])
            tpr.append(tok / r["batch"] / n)
        out.append({"order": r["order"], "batch": r["batch"], "gamma": r["gamma"],
                    "j2": r["tokens_per_round"], "sim": statistics.mean(tpr)})
    return out


def figure(res, measured):
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, lv in zip(axs, LEVELS):
        pr = best(res["sim"], "per_row", "mixed", lv)
        ex = best(res["extrapolated"], "per_row", "mixed", lv)
        ls = best(res["sim"], "lockstep", "mixed", lv)
        lf = {b: r["lockstep"]["mean"] for b, r in best(res["fiction"], "lockstep", "same_domain", lv).items()}
        bs = list(pr)
        ax.fill_between(bs, [pr[b]["per_row"]["p10"] for b in bs], [pr[b]["per_row"]["p90"] for b in bs],
                        color=COLOR[lv], alpha=0.18, lw=0)
        ax.plot(bs, [pr[b]["per_row"]["mean"] for b in bs], marker="o", color=COLOR[lv], lw=2, ms=5,
                label="per-row, sim. (best γ)")
        xb = [8] + list(ex)
        ax.plot(xb, [pr[8]["per_row"]["mean"]] + [ex[b]["per_row"]["mean"] for b in ex], marker="o", mfc="white",
                color=COLOR[lv], lw=1.2, ls="--", ms=5, label="per-row, extrapolated cost")
        ax.fill_between(bs, [ls[b]["lockstep"]["p10"] for b in bs], [ls[b]["lockstep"]["p90"] for b in bs],
                        color=GRAY, alpha=0.12, lw=0)
        ax.plot(bs, [ls[b]["lockstep"]["mean"] for b in bs], marker="s", color=GRAY, lw=1.6, ms=4,
                label="lockstep, sim. (best γ)")
        ax.plot(list(lf), list(lf.values()), color=LIGHT, lw=1.4, ls=":", marker="s", ms=3,
                label="lockstep, sim. fiction")
        if lv == "graph":
            mb = sorted({r["batch"] for r in measured})
            ax.plot(mb, [max(r["speedup"] for r in measured if r["batch"] == b) for b in mb], marker="x",
                    color="#222222", ls="none", ms=7, mew=1.6, label="lockstep, measured (J5 Sherlock)")
        ax.axhline(1, color="#333333", lw=0.8)
        ax.axvspan(8, 80, color="#f3f3f3", lw=0, zorder=0)
        ax.text(10, 0.47, "extrapolated\n(J3 has B ≤ 8)", fontsize=7, color=GRAY)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
        ax.set_xlim(0.85, 80)
        ax.set_ylim(0.4, 2.15)
        ax.set_title(f"{lv} draft", fontsize=9)
        ax.set_xlabel("batch size B")
    axs[0].set_ylabel("speedup over plain batched decode")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.2))
    fig.text(0.01, -0.22, "Simulated from J2 acceptance and J3 costs; mixed 120-prompt groups, mean and p10-p90 over "
             f"{SEEDS} seeds. Measured: J5, graph draft, Sherlock 512-token chunks.", fontsize=6.5, color=GRAY)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "d6_batching.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "d6_batching.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    j2 = json.loads((RES / f"spec_accept_{J2}.json").read_text())
    t = load_costs(RES / f"spec_cost_{J3}.json")
    measured = [r for r in json.loads((RES / f"spec_bench_{J5}_batch.json").read_text())["rows"]
                if r["level"] == "graph"]
    prompts = j2["prompts"]
    price = measured_price(t)
    fit, fit_err = fitted_price(t)
    fiction = [r for r in prompts if r["domain"] == "fiction"]
    res = {"validation": validate(prompts, price, measured),
           "j2_check": j2_check(prompts, j2["lockstep"]),
           "sim": simulate(prompts, price, BATCHES, SEEDS),
           "fiction": simulate(fiction, price, BATCHES, SEEDS, orders=("same_domain",)),
           # same J2 acceptance, but every cost from the ctx-512 fit
           "extrapolated": simulate(prompts, fit, EXTRA, SEEDS // 5, lock=False),
           "fit_max_err": fit_err}
    res["fit_at_measured"] = simulate(prompts, fit, BATCHES, SEEDS // 5, lock=False)
    res["break_even"] = {}
    for order, lv in itertools.product(("same_domain", "mixed"), LEVELS):
        pts = {b: r["per_row"]["mean"] for b, r in best(res["sim"], "per_row", order, lv).items()}
        pts |= {b: r["per_row"]["mean"] for b, r in best(res["extrapolated"], "per_row", order, lv).items()}
        res["break_even"][f"{order}/{lv}"] = break_even(pts)
    (RES / "spec_batch_sim.json").write_text(json.dumps(res, indent=1))
    figure(res, measured)

    print("validation: lockstep, graph draft, fiction prompts vs J5 measured (Sherlock)")
    print(f"{'B':>2s} {'g':>2s} {'measured':>8s} {'sim':>6s} {'err':>6s} {'cost-only':>9s} {'err':>6s}"
          f"  tok/round measured / sim")
    for v in res["validation"]:
        print(f"{v['batch']:2d} {v['gamma']:2d} {v['measured']:8.3f} {v['sim']['mean']:6.3f} {v['sim_err']:+6.1%}"
              f" {v['cost_only']:9.3f} {v['cost_only_err']:+6.1%}  {v['measured_tokens_per_round']:.2f} / "
              f"{v['sim_tokens_per_round']:.2f}")
    errs = [abs(v["sim_err"]) for v in res["validation"]]
    print(f"mean |err| {statistics.mean(errs):.1%}, max {max(errs):.1%}; cost-only mean |err| "
          f"{statistics.mean(abs(v['cost_only_err']) for v in res['validation']):.1%}")
    print("\nlockstep tokens/round, J2 fixed groups vs our random groups (gamma 1-4)")
    for c in res["j2_check"]:
        print(f"  {c['order']:11s} B{c['batch']} g{c['gamma']}: J2 {c['j2']:.2f}  sim {c['sim']:.2f}")
    for order in ("mixed", "same_domain"):
        print(f"\n{order}: best-gamma speedup over plain batched decode, mean [p10-p90]")
        print(f"{'level':5s} {'B':>3s} | {'lockstep':>22s} | {'per-row':>22s} | {'static per-row':>14s}"
              f" | ms/token plain / lockstep / per-row (p90)")
        for lv in LEVELS:
            pr, ls = best(res["sim"], "per_row", order, lv), best(res["sim"], "lockstep", order, lv)
            for b in BATCHES:
                p, q = pr[b], ls[b]
                print(f"{lv:5s} {b:3d} | g{q['gamma']} {q['lockstep']['mean']:.2f} [{q['lockstep']['p10']:.2f}-"
                      f"{q['lockstep']['p90']:.2f}]      | g{p['gamma']} {p['per_row']['mean']:.2f} "
                      f"[{p['per_row']['p10']:.2f}-{p['per_row']['p90']:.2f}]      | "
                      f"{p['per_row_static']['mean']:14.2f} | {p['lat_plain']['mean']:.1f} / "
                      f"{q['lat_lockstep']['mean']:.1f} / {p['lat_per_row']['mean']:.1f} "
                      f"({p['lat_per_row']['p90']:.1f})")
    print("\nper-row speedup by gamma, mixed")
    for lv in LEVELS:
        for b in BATCHES:
            rs = [r for r in res["sim"] if r["order"] == "mixed" and r["level"] == lv and r["batch"] == b]
            print(f"  {lv:5s} B{b}: " + "  ".join(f"g{r['gamma']} {r['per_row']['mean']:.2f}" for r in rs))
    print(f"\nEXTRAPOLATED (ctx-512 linear cost fit, max fit error at measured points: "
          + ", ".join(f"{k} {v:.1%}" for k, v in fit_err.items()) + ")")
    for order in ("mixed", "same_domain"):
        for lv in LEVELS:
            fm = best(res["fit_at_measured"], "per_row", order, lv)
            ex = best(res["extrapolated"], "per_row", order, lv)
            print(f"  {order:11s} {lv:5s} fit at B 1-8: "
                  + " ".join(f"{fm[b]['per_row']['mean']:.2f}" for b in BATCHES) + " | "
                  + " ".join(f"B{b} g{r['gamma']} {r['per_row']['mean']:.2f}" for b, r in ex.items()))
    print("\nper-row stops paying at B ~ (best gamma; > 8 is extrapolated):")
    for k, v in res["break_even"].items():
        print(f"  {k:18s} {'never in range' if v is None else f'{v:.0f}'}")
    print(f"wrote {RES / 'spec_batch_sim.json'} and {FIGS / 'd6_batching.png'}")


if __name__ == "__main__":
    main()
