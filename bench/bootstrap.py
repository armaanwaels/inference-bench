"""Percentile bootstrap interval for one statistic of one sample.

Standard library only. Slices 26 and 31 build on this: intervals for throughput and latency
percentiles over repeated runs, and the interval of a baseline to candidate ratio for the gate.

Method:

- Draw `resamples` samples of the same size as the input, with replacement, from a
  `random.Random(seed)`. Each draw picks an index with `randrange(n)`. The input is sorted first,
  so the interval does not depend on the order the values arrived in.
- Compute the statistic of each resample, sort the results, and take the interval ends at the
  quantiles (1 - level) / 2 and (1 + level) / 2 by nearest rank: the q quantile of B sorted values
  is the ceil(q * B)th value (counted from 1). The quantiles are worked out as exact fractions of
  the decimal form of `level`, so 0.95 means 19/20 and no float rounding moves a rank.
- The estimate is the statistic of the input itself, not of the resamples.

The same input, statistic, level, resample count and seed always give the same interval, on any
machine and Python version that keeps `random.Random`'s documented reproducibility.

Refusals, raised as `BootstrapError` and never turned into an interval: fewer than `MIN_VALUES`
values, a value that is not a finite number, a level outside (0, 1), fewer than `MIN_RESAMPLES`
resamples, a seed that is not an integer, or a statistic that gives something other than a finite
number.

A percentile interval of a small sample is only as good as the sample. With 3 to 5 runs per cell
it is a description of the runs that exist, not a promise about the next one, and reports that
use it say how many values it came from (`Interval.n`).
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real

METHOD = "percentile bootstrap, nearest rank"
MIN_VALUES = 3
MIN_RESAMPLES = 100
DEFAULT_RESAMPLES = 2000
DEFAULT_LEVEL = 0.95
DEFAULT_SEED = 0


class BootstrapError(ValueError):
    """The input cannot give an interval."""


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float
    n: int
    resamples: int
    seed: int
    statistic: str
    method: str = METHOD

    @property
    def width(self) -> float:
        return self.high - self.low


def _finite(x: object) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _fraction(q: float | Fraction) -> Fraction:
    return q if isinstance(q, Fraction) else Fraction(str(q))


def nearest_rank(sorted_values: Sequence[float], q: float | Fraction) -> float:
    """The q quantile of already sorted values: the ceil(q * B)th value, counted from 1."""
    if not sorted_values:
        raise BootstrapError("nearest rank of no values")
    q = _fraction(q)
    if not 0 <= q <= 1:
        raise BootstrapError(f"quantile {q} is outside [0, 1]")
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def interval(
    sample: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = statistics.fmean,
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Interval:
    """Percentile bootstrap interval of `statistic` over `sample`. See the module docstring."""
    values = list(sample)
    for i, x in enumerate(values):
        if not _finite(x):
            raise BootstrapError(f"value {i} is not a finite number: {x!r}")
    if len(values) < MIN_VALUES:
        raise BootstrapError(f"a bootstrap interval needs at least {MIN_VALUES} values, got {len(values)}")
    if not (_finite(level) and 0 < level < 1):
        raise BootstrapError(f"level must be between 0 and 1, got {level!r}")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < MIN_RESAMPLES:
        raise BootstrapError(f"resamples must be an integer of at least {MIN_RESAMPLES}, got {resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise BootstrapError(f"seed must be an integer, got {seed!r}")

    name = getattr(statistic, "__name__", repr(statistic))
    values.sort()

    def apply(xs: Sequence[float]) -> float:
        result = statistic(xs)
        if not _finite(result):
            raise BootstrapError(f"statistic {name} gave {result!r}, not a finite number")
        return float(result)

    estimate = apply(values)
    rng = random.Random(seed)
    n = len(values)
    replicates = sorted(apply([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    exact = _fraction(level)
    low = nearest_rank(replicates, (1 - exact) / 2)
    high = nearest_rank(replicates, (1 + exact) / 2)
    return Interval(
        estimate=estimate,
        low=low,
        high=high,
        level=level,
        n=n,
        resamples=resamples,
        seed=seed,
        statistic=name,
    )
