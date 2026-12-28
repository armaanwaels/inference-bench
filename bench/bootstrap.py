"""Percentile bootstrap intervals: of one sample (`interval`), and of runs that each hold many
requests (`nested_intervals`).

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

Two levels (`nested_intervals`): the input is groups of values, here runs of requests. Each resample
draws as many groups as there are, with replacement, then draws from each drawn group as many values
as it holds, with replacement, and takes the statistic of all drawn values together. Requests of one
run share a server, so they are not independent draws; resampling them as one pool would make the
interval too narrow. Several statistics are computed on the same resamples. The ends, the settings
and the refusals are the same as for one level, with at least `MIN_VALUES` groups and no empty one.

A percentile interval of a small sample is only as good as the sample. With 3 to 5 runs per cell
it is a description of the runs that exist, not a promise about the next one, and reports that
use it say how many values it came from (`Interval.n`).
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real

METHOD = "percentile bootstrap, nearest rank"
NESTED_METHOD = "two level percentile bootstrap (runs, then requests inside each run), nearest rank"
MIN_VALUES = 3
MIN_RESAMPLES = 100
DEFAULT_RESAMPLES = 2000
DEFAULT_LEVEL = 0.95
DEFAULT_SEED = 0

Statistic = Callable[[Sequence[float]], float]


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


def _check_settings(level: float, resamples: int, seed: int) -> None:
    if not (_finite(level) and 0 < level < 1):
        raise BootstrapError(f"level must be between 0 and 1, got {level!r}")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < MIN_RESAMPLES:
        raise BootstrapError(f"resamples must be an integer of at least {MIN_RESAMPLES}, got {resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise BootstrapError(f"seed must be an integer, got {seed!r}")


def _apply(name: str, statistic: Statistic, xs: Sequence[float]) -> float:
    result = statistic(xs)
    if not _finite(result):
        raise BootstrapError(f"statistic {name} gave {result!r}, not a finite number")
    return float(result)


def _ends(replicates: list[float], level: float) -> tuple[float, float]:
    ordered = sorted(replicates)
    exact = _fraction(level)
    return nearest_rank(ordered, (1 - exact) / 2), nearest_rank(ordered, (1 + exact) / 2)


def interval(
    sample: Sequence[float],
    statistic: Statistic = statistics.fmean,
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
    _check_settings(level, resamples, seed)

    name = getattr(statistic, "__name__", repr(statistic))
    values.sort()
    rng = random.Random(seed)
    n = len(values)
    estimate = _apply(name, statistic, values)
    replicates = [_apply(name, statistic, [values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples)]
    low, high = _ends(replicates, level)
    return Interval(estimate, low, high, level, n, resamples, seed, name)


def nested_intervals(
    groups: Sequence[Sequence[float]],
    statistics_by_name: Mapping[str, Statistic],
    *,
    level: float = DEFAULT_LEVEL,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Interval]:
    """Two level bootstrap interval of each statistic. `n` is the number of groups, not of values."""
    data = [list(g) for g in groups]
    for g, values in enumerate(data):
        if not values:
            raise BootstrapError(f"group {g} is empty")
        for i, x in enumerate(values):
            if not _finite(x):
                raise BootstrapError(f"value {i} of group {g} is not a finite number: {x!r}")
    if len(data) < MIN_VALUES:
        raise BootstrapError(f"a two level bootstrap interval needs at least {MIN_VALUES} groups, got {len(data)}")
    _check_settings(level, resamples, seed)

    # Sorted at both levels, so the order of the runs and of the requests does not matter.
    data = sorted(sorted(values) for values in data)
    rng = random.Random(seed)
    n = len(data)
    replicates: dict[str, list[float]] = {name: [] for name in statistics_by_name}
    for _ in range(resamples):
        drawn: list[float] = []
        for _ in range(n):
            values = data[rng.randrange(n)]
            size = len(values)
            drawn.extend(values[rng.randrange(size)] for _ in range(size))
        for name, statistic in statistics_by_name.items():
            replicates[name].append(_apply(name, statistic, drawn))
    pooled = [x for values in data for x in values]
    return {
        name: Interval(
            _apply(name, statistic, pooled),
            *_ends(replicates[name], level),
            level,
            n,
            resamples,
            seed,
            name,
            NESTED_METHOD,
        )
        for name, statistic in statistics_by_name.items()
    }
