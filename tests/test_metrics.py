"""Intervals for request metrics, bench/metrics.py, and the two level bootstrap under them.

Throughput is resampled over runs. TTFT and latency percentiles resample runs, then requests inside
each run. The percentile rule must be the one the Go load generator uses, so its table of cases is
shared with internal/stats/stats_test.go.

Every number in this file is a test fixture. None of them is a measurement.
"""

import math
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import bootstrap  # noqa: E402
import metrics  # noqa: E402
from matrix import Cell  # noqa: E402

import runs  # noqa: E402

GO_TEST = ROOT / "internal" / "stats" / "stats_test.go"
CELL = Cell("vllm", 8, "short")
GROUPS = [[10.0, 12.0, 11.0, 15.0], [20.0, 21.0, 25.0, 22.0], [13.0, 12.5, 14.0, 30.0]]

# Copied from TestPercentileNearestRank in the Go tests: values, then (p, expected).
TABLE_VALUES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
TABLE = [(50, 50), (95, 100), (99, 100), (0.1, 10), (100, 100)]


def make_run(name: str, ttft: list[float], tokens_per_s: float, failed: int = 0) -> runs.CellRun:
    """One fixture pass of CELL. Latency is ten times TTFT. The summary agrees with the records."""
    ok = [{"index": i, "ttft_ms": x, "latency_ms": 10 * x, "completion_tokens": 128} for i, x in enumerate(ttft)]
    bad = [
        {"index": len(ok) + i, "ttft_ms": 0, "latency_ms": 0, "completion_tokens": 0, "error": "fixture error"}
        for i in range(failed)
    ]
    summary = {"requests": len(ok) + failed, "errors": failed, "output_tokens_per_s": tokens_per_s}
    for key in ("ttft_ms", "latency_ms"):
        xs = sorted(r[key] for r in ok)
        summary[key] = {f"p{p}": xs[max(1, math.ceil(p / 100 * len(xs))) - 1] for p in (50, 95, 99)} if xs else {}
    return runs.CellRun(run=name, cell=CELL, summary=summary, records=tuple(ok + bad), setup={})


@pytest.fixture
def three_runs() -> list[runs.CellRun]:
    speeds = (100.0, 104.0, 99.0)
    return [make_run(f"r0{i + 1}", g, s) for i, (g, s) in enumerate(zip(GROUPS, speeds, strict=True))]


# The percentile rule


@pytest.mark.parametrize(("p", "want"), TABLE)
def test_percentile_on_the_table_of_the_go_tests(p, want):
    assert metrics.percentile(TABLE_VALUES, p) == want


def test_the_table_is_still_the_one_in_the_go_tests():
    body = GO_TEST.read_text().split("func TestPercentileNearestRank", 1)[1].split("\nfunc ", 1)[0]
    values = re.search(r"xs := \[\]float64\{([^}]*)\}", body)[1]
    assert [float(x) for x in values.split(",")] == TABLE_VALUES
    rows = re.findall(r"^\s*\{([0-9.]+), ([0-9.]+)\},", body, flags=re.MULTILINE)
    assert [(float(p), float(want)) for p, want in rows] == TABLE


def test_percentile_of_unsorted_values_does_not_change_them():
    xs = [30.0, 10.0, 20.0]
    assert metrics.percentile(xs, 50) == 20
    assert xs == [30.0, 10.0, 20.0]


@pytest.mark.parametrize("p", [0.5, 50, 99, 100])
def test_percentile_of_one_value(p):
    assert metrics.percentile([7.0], p) == 7


@pytest.mark.parametrize(("xs", "p"), [([], 50), ([1.0], 101), ([1.0], -1), ([1.0], math.nan)])
def test_percentile_refuses_no_values_and_a_bad_p(xs, p):
    with pytest.raises(metrics.MetricsError):
        metrics.percentile(xs, p)


def test_percentile_uses_the_float_product_of_the_go_code():
    # 7 / 100 * 100 is 7.000000000000001 in floats, so Go takes the 8th value, not the 7th. The three
    # reported percentiles are not affected; this keeps the two rules the same everywhere.
    assert metrics.percentile(list(range(1, 101)), 7) == 8


# The two level bootstrap


def nested(groups, **kw):
    return bootstrap.nested_intervals(groups, {"mean": statistics.fmean}, **kw)["mean"]


def test_nested_estimate_is_the_statistic_of_the_pooled_values():
    iv = nested(GROUPS, seed=1)
    assert iv.estimate == pytest.approx(statistics.fmean([x for g in GROUPS for x in g]))
    assert iv.low <= iv.estimate <= iv.high
    assert (iv.n, iv.statistic, iv.method) == (3, "mean", bootstrap.NESTED_METHOD)


def test_nested_constant_input_gives_zero_width():
    assert nested([[4.0] * 5] * 3).width == 0


def test_nested_same_seed_repeats_and_another_seed_does_not():
    a, b, c = nested(GROUPS, seed=1), nested(GROUPS, seed=1), nested(GROUPS, seed=2)
    assert a == b
    assert (a.low, a.high) != (c.low, c.high)


def test_nested_does_not_depend_on_the_order_of_runs_or_requests():
    shuffled = [list(reversed(g)) for g in reversed(GROUPS)]
    assert nested(GROUPS, seed=3) == nested(shuffled, seed=3)


def test_runs_that_differ_widen_the_interval_even_when_each_run_is_constant():
    # Every run is constant, so only the draw of runs can move the statistic. With 3 runs, 1 resample
    # in 27 draws nothing but the slowest run. That is more than the 2.5 percent cut off at each end,
    # so the ends are the smallest and the largest run.
    iv = nested([[10.0] * 20, [20.0] * 20, [30.0] * 20])
    assert (iv.low, iv.high) == (10.0, 30.0)


def test_requests_are_resampled_inside_a_run_too():
    # The three runs are equal, so only the draw of requests can move the statistic.
    assert nested([[1.0, 2.0, 3.0, 4.0]] * 3).width > 0


def test_nested_pooling_the_requests_as_if_independent_would_be_too_narrow():
    groups = [[x] * 20 for x in (10.0, 20.0, 30.0)]
    pooled = bootstrap.interval([x for g in groups for x in g])
    assert nested(groups).width > 2 * pooled.width


def test_nested_pinned_interval_so_a_change_of_method_is_seen():
    iv = nested(GROUPS, seed=0, resamples=1000)
    assert (iv.low, iv.high) == pytest.approx(PINNED, abs=1e-12)


def separate_nested_means() -> tuple[float, float]:
    """The same method written out again with no call into bootstrap.py."""
    import random

    rng = random.Random(0)
    groups = sorted(sorted(g) for g in GROUPS)
    means = []
    for _ in range(1000):
        drawn = []
        for _ in range(3):
            g = groups[rng.randrange(3)]
            drawn += [g[rng.randrange(len(g))] for _ in range(len(g))]
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return means[24], means[974]


PINNED = separate_nested_means()


def test_nested_refuses_too_few_runs_an_empty_run_and_a_bad_value():
    with pytest.raises(bootstrap.BootstrapError, match="at least 3 groups"):
        nested(GROUPS[:2])
    with pytest.raises(bootstrap.BootstrapError, match="group 1 is empty"):
        nested([[1.0], [], [2.0]])
    with pytest.raises(bootstrap.BootstrapError, match="value 1 of group 2"):
        nested([[1.0], [2.0], [3.0, math.nan]])


@pytest.mark.parametrize("bad", [{"level": 1}, {"resamples": 10}, {"seed": 1.5}])
def test_nested_checks_its_settings_like_the_one_level_interval(bad):
    with pytest.raises(bootstrap.BootstrapError, match=next(iter(bad))):
        nested(GROUPS, **bad)


# The intervals of one cell


def test_throughput_is_an_interval_over_runs(three_runs):
    ci = metrics.cell_intervals(three_runs, seed=5)
    assert ci.throughput == bootstrap.interval([100.0, 104.0, 99.0], seed=5)
    assert ci.throughput.n == 3


def test_request_metrics_estimate_the_percentile_of_all_requests(three_runs):
    ci = metrics.cell_intervals(three_runs)
    pooled = [x for g in GROUPS for x in g]
    assert list(ci.ttft_ms) == list(ci.latency_ms) == ["p50", "p95", "p99"]
    for name, p in (("p50", 50), ("p95", 95), ("p99", 99)):
        assert ci.ttft_ms[name].estimate == metrics.percentile(pooled, p)
        assert ci.latency_ms[name].estimate == 10 * metrics.percentile(pooled, p)
        for iv in (ci.ttft_ms[name], ci.latency_ms[name]):
            assert iv.low <= iv.estimate <= iv.high
            assert (iv.n, iv.statistic) == (3, name)


def test_a_percentile_interval_ends_on_requests_that_happened(three_runs):
    pooled = {x for g in GROUPS for x in g}
    for iv in metrics.cell_intervals(three_runs).ttft_ms.values():
        assert {iv.low, iv.high} <= pooled


def test_higher_percentiles_are_never_below_lower_ones(three_runs):
    t = metrics.cell_intervals(three_runs).ttft_ms
    assert t["p50"].low <= t["p95"].low <= t["p99"].low
    assert t["p50"].high <= t["p95"].high <= t["p99"].high


def test_the_counts_say_what_the_interval_came_from(three_runs):
    ci = metrics.cell_intervals(three_runs)
    assert (ci.cell, ci.runs, ci.requests, ci.failed) == (CELL, ("r01", "r02", "r03"), 12, 0)


def test_failed_requests_are_left_out_and_counted(three_runs):
    # A failed request is written with times of 0. Counting it would pull the percentiles down.
    with_failed = [*three_runs[:2], make_run("r03", GROUPS[2], 99.0, failed=2)]
    a, b = metrics.cell_intervals(three_runs), metrics.cell_intervals(with_failed)
    assert (b.requests, b.failed) == (12, 2)
    assert b.ttft_ms == a.ttft_ms


def test_a_run_with_no_good_request_is_an_error(three_runs):
    with pytest.raises(metrics.MetricsError, match="r03.*no request that succeeded"):
        metrics.cell_intervals([*three_runs[:2], make_run("r03", [], 99.0, failed=2)])


def test_two_runs_are_an_error_and_not_an_interval(three_runs):
    with pytest.raises(bootstrap.BootstrapError, match="at least 3"):
        metrics.cell_intervals(three_runs[:2])


@pytest.mark.parametrize("key", ["ttft_ms", "latency_ms"])
def test_a_summary_that_disagrees_with_its_records_is_an_error(three_runs, key):
    three_runs[1].summary[key]["p95"] += 0.001
    with pytest.raises(metrics.MetricsError, match=f"r02.*{key} p95"):
        metrics.cell_intervals(three_runs)


def test_a_summary_without_percentiles_is_an_error(three_runs):
    three_runs[0].summary["ttft_ms"] = None
    with pytest.raises(metrics.MetricsError, match="r01.*the summary says None"):
        metrics.cell_intervals(three_runs)


def test_runs_of_two_cells_are_an_error(three_runs):
    other = runs.CellRun("r03", Cell("sglang", 8, "short"), three_runs[2].summary, three_runs[2].records, {})
    with pytest.raises(metrics.MetricsError, match="one cell"):
        metrics.cell_intervals([*three_runs[:2], other])


def test_no_runs_is_an_error():
    with pytest.raises(metrics.MetricsError, match="no runs"):
        metrics.cell_intervals([])


def test_settings_reach_every_interval(three_runs):
    ci = metrics.cell_intervals(three_runs, level=0.9, resamples=200, seed=7)
    for iv in (ci.throughput, *ci.ttft_ms.values(), *ci.latency_ms.values()):
        assert (iv.level, iv.resamples, iv.seed) == (0.9, 200, 7)
