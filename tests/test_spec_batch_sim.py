import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))

import spec_batch_sim as sim  # noqa: E402


def rand_matches(seed, n=40, p=0.7):
    rng = random.Random(seed)
    return [rng.random() < p for _ in range(n)]


@pytest.mark.parametrize("gamma", [1, 2, 4])
def test_one_row_per_row_equals_lockstep(gamma):
    # with one row both policies are plain spec decoding, including the catch-up rounds
    m = rand_matches(gamma)
    rounds, catch, tokens, seqs = sim.per_row(iter([m]), 1, gamma, 1)
    assert (rounds, catch, tokens) == sim.run_lockstep([m], gamma)
    assert seqs == [(0, 0, rounds, catch, len(m) - 1)]


def test_per_row_keeps_each_rows_guesses():
    # row 0 always right, row 1 never: lockstep advances by 1 per round, per-row lets row 0 take gamma + 1
    good, bad = [True] * 13, [False] * 13
    assert sim.run_lockstep([good, bad], 3) == (12, 0, 24)
    rounds, catch, tokens, seqs = sim.per_row(iter([good, bad]), 2, 3, 2)
    assert rounds == 12 and tokens == 24
    assert [s[2] for s in seqs] == [3, 12]  # row 0 is done after 3 rounds of 4 tokens
    assert catch == 3  # row 0 took all 3 guesses in each of its rounds
    # with refill the finished slot keeps working, so the batch makes more tokens in the same rounds
    _, _, tokens, _ = sim.per_row(iter([good, bad, good, good, good]), 2, 3, 2)
    assert tokens > 24


def test_costs_and_speedup():
    # fake J3 table that is exactly linear: the fit is exact, and the measured price interpolates in context
    t = {}
    for b in sim.BATCHES:
        for ctx in sim.CTXS:
            s = ctx / 512
            t["target", None, b, ctx] = (20 + 0.5 * b) * s
            for k in range(1, 9):
                t["verify", k, b, ctx] = (20 + 0.1 * b * k + 0.5 * b) * s
            for lv in sim.LEVELS:
                t["draft", lv, b, ctx] = (4 + 0.2 * b) * s
    price, errs = sim.fitted_price(t)
    assert max(errs.values()) < 1e-9
    assert price("full", 32, 2, 512) == pytest.approx((36, 45.6, 10.4))
    mid = sim.measured_price(t)("graph", 2, 1, 1280)
    assert mid == pytest.approx(tuple(x * 2.5 for x in sim.measured_price(t)("graph", 2, 1, 512)))
    # all guesses right: each round is gamma draft + verify + 1 catch-up and gives gamma + 1 tokens
    m = [True] * 41
    rounds, catch, tokens, _ = sim.per_row(iter([m]), 1, 4, 1)
    tgt, rnd, dr = sim.round_ms(price, "graph", 1, 4, 512)
    assert (rounds, catch, tokens) == (8, 8, 40)
    assert tokens * tgt / (rounds * rnd + catch * dr) == pytest.approx(5 * 20.5 / (5 * 4.2 + 20.5 + 0.5))
    assert sim.break_even({1: 1.5, 2: 1.2, 4: 0.9}) == pytest.approx(2 ** (1 + 2 / 3))
    assert sim.break_even({1: 1.5, 2: 1.2}) is None
