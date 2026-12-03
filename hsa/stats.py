import statistics

import numpy as np

# 95% bootstrap confidence intervals over prompts: resample the prompts with replacement, recompute the
# statistic, take the 2.5 and 97.5 percentiles. Fixed seed so the tables don't change between runs.

N, SEED = 2000, 0


def boot_ci(items, stat=statistics.median, n=N, seed=SEED):
    # items: one entry per prompt (a number, or a tuple/dict that stat knows how to pool)
    items = list(items)
    rng = np.random.default_rng(seed)
    k = len(items)
    vals = [stat([items[i] for i in rng.integers(0, k, k)]) for _ in range(n)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def pooled(pairs):
    # sum of numerators / sum of denominators, e.g. accepted / guessed over prompts
    return sum(a for a, _ in pairs) / sum(b for _, b in pairs)


def fmt(est, ci):
    return f"{est:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def yerr(ests, cis):
    # matplotlib error bars (below, above) from estimates and their intervals
    return [[max(0.0, e - lo) for e, (lo, _) in zip(ests, cis)], [max(0.0, hi - e) for e, (_, hi) in zip(ests, cis)]]
