import math
import random

import pytest

from qbench.stats import mcnemar, percentile, summarize, wilson_interval


def numpy_percentile(xs, q):
    """Reference: numpy's default 'linear' method, written out."""
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def test_percentile_matches_linear_definition_on_random_data():
    rng = random.Random(7)
    for _ in range(200):
        xs = [rng.uniform(-100, 100) for _ in range(rng.randint(1, 50))]
        for q in (0, 1, 50, 90, 99, 100):
            assert percentile(xs, q) == pytest.approx(numpy_percentile(xs, q))


def test_percentile_edges():
    assert percentile([5], 99) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_summarize():
    s = summarize([10, 20, 30, 40, 50])
    assert (s.n, s.mean, s.p50, s.minimum, s.maximum) == (5, 30, 30, 10, 50)
    assert s.p99 == pytest.approx(49.6)
    with pytest.raises(ValueError):
        summarize([])


def test_wilson_interval_known_value_and_bounds():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_mcnemar_counts_and_identical_results():
    base = [True, True, False, False, True]
    cand = [True, False, True, False, True]
    cmp = mcnemar(base, cand)
    assert (cmp.both_right, cmp.only_baseline_right, cmp.only_candidate_right, cmp.both_wrong) == (2, 1, 1, 1)
    assert cmp.accuracy_delta == 0
    assert cmp.p_value == 1.0
    assert mcnemar(base, base).p_value == 1.0


def test_mcnemar_exact_p_value():
    # 10 discordant pairs, all in the baseline's favour: p = 2 * 0.5**10
    base = [True] * 10 + [True] * 5
    cand = [False] * 10 + [True] * 5
    cmp = mcnemar(base, cand)
    assert cmp.p_value == pytest.approx(2 / 1024)
    assert cmp.accuracy_delta == pytest.approx(-10 / 15)


def test_mcnemar_rejects_unpaired_input():
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])
    with pytest.raises(ValueError):
        mcnemar([], [])
