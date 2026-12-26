"""The bootstrap core, bench/bootstrap.py: a percentile bootstrap interval for one statistic of one
sample, with a seed so the same input always gives the same interval.

Every number in this file is a test fixture. None of them is a measurement.
"""

import math
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import bootstrap  # noqa: E402

FIXTURE = [12.0, 15.5, 11.25, 14.0, 13.5, 16.75, 12.5]


def test_constant_sample_gives_zero_width():
    iv = bootstrap.interval([7.5] * 6, seed=3)
    assert iv.low == iv.high == iv.estimate == 7.5
    assert iv.width == 0


def test_same_seed_gives_the_same_interval():
    a = bootstrap.interval(FIXTURE, seed=11)
    b = bootstrap.interval(list(FIXTURE), seed=11)
    assert a == b


def test_other_seed_gives_another_interval():
    a = bootstrap.interval(FIXTURE, seed=11)
    b = bootstrap.interval(FIXTURE, seed=12)
    assert (a.low, a.high) != (b.low, b.high)
    assert a.estimate == b.estimate


def test_the_interval_does_not_depend_on_the_order_of_the_sample():
    a = bootstrap.interval(FIXTURE, seed=5)
    b = bootstrap.interval(list(reversed(FIXTURE)), seed=5)
    assert a == b


def test_pinned_interval_so_a_change_of_method_is_seen():
    # The values were produced by this module on Dec 26, 2026, under Python 3.11 and 3.13. They pin
    # the resampling and the quantile rule: if either changes, intervals in committed reports would
    # no longer be reproduced from their inputs, and this test says so.
    iv = bootstrap.interval(FIXTURE, seed=0, resamples=1000)
    assert iv.estimate == pytest.approx(statistics.fmean(FIXTURE))
    assert (iv.low, iv.high) == pytest.approx(PINNED, abs=1e-12)


# Also worked out on Dec 26 by a separate script with no import of bootstrap.py: sort the fixture,
# draw 1000 means of 7 values with Random(0).randrange(7), sort them, take values 25 and 975.
PINNED = (12.357142857142858, 15.035714285714286)


@pytest.mark.parametrize(
    "sample",
    [
        FIXTURE,
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [100.0, 101.0, 99.5, 100.5, 98.0, 102.0, 100.0, 99.0],
        [0.2, 0.25, 0.21, 0.4, 0.22],
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_interval_contains_the_sample_statistic(sample, seed):
    iv = bootstrap.interval(sample, seed=seed)
    assert iv.low <= iv.estimate <= iv.high
    assert iv.estimate == pytest.approx(statistics.fmean(sample))


def test_a_wider_sample_gives_a_wider_interval():
    centre = statistics.fmean(FIXTURE)
    wide = [centre + 3 * (x - centre) for x in FIXTURE]
    narrow = bootstrap.interval(FIXTURE, seed=4)
    wider = bootstrap.interval(wide, seed=4)
    assert wider.width > narrow.width
    # With the same seed the same resamples are drawn, so for the mean the width scales exactly.
    assert wider.width == pytest.approx(3 * narrow.width)


def test_a_higher_level_gives_a_wider_interval():
    iv90 = bootstrap.interval(FIXTURE, seed=2, level=0.90)
    iv99 = bootstrap.interval(FIXTURE, seed=2, level=0.99)
    assert iv99.low <= iv90.low and iv90.high <= iv99.high
    assert iv99.width > iv90.width


def test_other_statistic():
    iv = bootstrap.interval(FIXTURE, statistic=statistics.median, seed=1)
    assert iv.estimate == statistics.median(FIXTURE)
    assert iv.low <= iv.estimate <= iv.high
    assert iv.statistic == "median"


def test_interval_records_how_it_was_made():
    iv = bootstrap.interval(FIXTURE, seed=9, resamples=500, level=0.9)
    assert (iv.n, iv.resamples, iv.level, iv.seed, iv.statistic) == (len(FIXTURE), 500, 0.9, 9, "fmean")
    assert iv.method == bootstrap.METHOD


def test_defaults_are_stated():
    iv = bootstrap.interval(FIXTURE)
    assert iv.seed == bootstrap.DEFAULT_SEED
    assert iv.resamples == bootstrap.DEFAULT_RESAMPLES
    assert iv.level == bootstrap.DEFAULT_LEVEL


def test_the_input_is_not_changed():
    sample = list(FIXTURE)
    bootstrap.interval(sample, seed=0)
    assert sample == FIXTURE


@pytest.mark.parametrize("n", [0, 1, bootstrap.MIN_VALUES - 1])
def test_too_few_values_is_an_error_and_not_an_interval(n):
    with pytest.raises(bootstrap.BootstrapError, match="at least"):
        bootstrap.interval(FIXTURE[:n])


def test_minimum_count_gives_an_interval():
    iv = bootstrap.interval(FIXTURE[: bootstrap.MIN_VALUES])
    assert iv.n == bootstrap.MIN_VALUES


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, "1.0", None, True])
def test_a_value_that_is_not_a_finite_number_is_an_error(bad):
    with pytest.raises(bootstrap.BootstrapError, match="value 2"):
        bootstrap.interval([1.0, 2.0, bad, 3.0])


@pytest.mark.parametrize("level", [0, 1, -0.5, 1.5, math.nan])
def test_a_level_outside_zero_and_one_is_an_error(level):
    with pytest.raises(bootstrap.BootstrapError, match="level"):
        bootstrap.interval(FIXTURE, level=level)


@pytest.mark.parametrize("resamples", [0, 1, bootstrap.MIN_RESAMPLES - 1, 2.5])
def test_too_few_resamples_is_an_error(resamples):
    with pytest.raises(bootstrap.BootstrapError, match="resamples"):
        bootstrap.interval(FIXTURE, resamples=resamples)


def test_a_seed_that_is_not_an_integer_is_an_error():
    with pytest.raises(bootstrap.BootstrapError, match="seed"):
        bootstrap.interval(FIXTURE, seed=1.5)


def test_a_statistic_that_gives_no_finite_number_is_an_error():
    with pytest.raises(bootstrap.BootstrapError, match="statistic"):
        bootstrap.interval(FIXTURE, statistic=lambda xs: math.nan)


def test_quantile_rule_on_a_known_list():
    # Nearest rank on the sorted replicates: the q quantile of B values is the ceil(q * B)th value.
    replicates = [float(i) for i in range(1, 11)]
    assert bootstrap.nearest_rank(replicates, 0.025) == 1.0
    assert bootstrap.nearest_rank(replicates, 0.975) == 10.0
    assert bootstrap.nearest_rank(replicates, 0.5) == 5.0
    assert bootstrap.nearest_rank(replicates, 0.05) == 1.0
    assert bootstrap.nearest_rank(replicates, 0.95) == 10.0
    assert bootstrap.nearest_rank(replicates, 0.11) == 2.0
