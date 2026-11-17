"""Small, dependency-free statistics used by every benchmark in this package.

Throughput and latency numbers are summarized with percentiles over repeated runs, and accuracy
differences between a quantized model and its full-precision baseline are tested with an exact
McNemar test on the same questions (paired), not by comparing two headline percentages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (the same definition as numpy's default).

    ``q`` is in [0, 100]. Raises on an empty sequence instead of returning a misleading 0.
    """
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100]: {q}")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(xs[lo] + (xs[hi] - xs[lo]) * frac)


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    p50: float
    p90: float
    p99: float
    minimum: float
    maximum: float

    def as_dict(self) -> dict[str, float]:
        return {
            "n": self.n,
            "mean": self.mean,
            "p50": self.p50,
            "p90": self.p90,
            "p99": self.p99,
            "min": self.minimum,
            "max": self.maximum,
        }


def summarize(values: Sequence[float]) -> Summary:
    if not values:
        raise ValueError("summarize an empty sequence")
    return Summary(
        n=len(values),
        mean=sum(values) / len(values),
        p50=percentile(values, 50),
        p90=percentile(values, 90),
        p99=percentile(values, 99),
        minimum=float(min(values)),
        maximum=float(max(values)),
    )


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (well behaved near 0 and 1)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}]: {successes}")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class PairedComparison:
    """How a candidate's per-question correctness compares with a baseline's on the same items."""

    n: int
    both_right: int
    only_baseline_right: int
    only_candidate_right: int
    both_wrong: int
    p_value: float

    @property
    def accuracy_delta(self) -> float:
        return (self.only_candidate_right - self.only_baseline_right) / self.n


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for k successes in n trials at p = 0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def mcnemar(baseline: Sequence[bool], candidate: Sequence[bool]) -> PairedComparison:
    """Exact McNemar test: does the candidate get a different set of questions right?

    Only the discordant pairs (one right, the other wrong) carry information, so the test is a
    binomial test on those. A small p-value means the accuracy change is unlikely to be noise.
    """
    if len(baseline) != len(candidate):
        raise ValueError(f"paired results differ in length: {len(baseline)} vs {len(candidate)}")
    if not baseline:
        raise ValueError("no paired results")
    both_right = only_b = only_c = both_wrong = 0
    for b, c in zip(baseline, candidate):
        if b and c:
            both_right += 1
        elif b:
            only_b += 1
        elif c:
            only_c += 1
        else:
            both_wrong += 1
    return PairedComparison(
        n=len(baseline),
        both_right=both_right,
        only_baseline_right=only_b,
        only_candidate_right=only_c,
        both_wrong=both_wrong,
        p_value=_binom_two_sided(only_c, only_b + only_c),
    )
