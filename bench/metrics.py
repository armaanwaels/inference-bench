"""Intervals for the metrics of one cell over its repeated runs.

Standard library only. Slice 28 puts these in the report.

- Throughput is one number per run (`output_tokens_per_s`), so its interval is the bootstrap of the
  mean over runs.
- TTFT and latency are p50, p95 and p99 of the requests of all runs together. Their interval is the
  two level bootstrap: draw runs, then requests inside each drawn run. The estimate is therefore not
  the average of the per-run percentiles.
- The percentile is nearest rank, computed the way `internal/stats` computes it, so it is always a
  request that happened. An interval end cannot be above the slowest request seen. For p99, with few
  requests in a cell, the upper end is often exactly that request, and the true p99 can be higher.
- Failed requests are written with times of 0. They are left out, as the Go summary does, and counted.

Refused, as `MetricsError`: no runs, runs of different cells, a run with no request that succeeded,
and a summary whose percentiles are not the ones its own records give. Fewer than 3 runs is a
`BootstrapError`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bootstrap  # noqa: E402
from bootstrap import Interval  # noqa: E402
from matrix import Cell  # noqa: E402

from runs import CellRun  # noqa: E402

PERCENTILES = (50, 95, 99)


class MetricsError(ValueError):
    """The runs cannot give the metrics of one cell."""


@dataclass(frozen=True)
class CellIntervals:
    """The intervals of one cell. `requests` counts the ones that succeeded, over all runs."""

    cell: Cell
    runs: tuple[str, ...]
    requests: int
    failed: int
    throughput: Interval
    ttft_ms: dict[str, Interval]
    latency_ms: dict[str, Interval]


def percentile(xs: Sequence[float], p: float) -> float:
    """Nearest rank percentile for p in [0, 100], with the same float product as `stats.Percentile`."""
    if not xs:
        raise MetricsError("percentile of no values")
    if not 0 <= p <= 100:
        raise MetricsError(f"percentile {p} is outside [0, 100]")
    return sorted(xs)[max(1, math.ceil(p / 100 * len(xs))) - 1]


def _times(run: CellRun, key: str) -> list[float]:
    """The times of the requests that succeeded, checked against the run's own summary."""
    xs = [r[key] for r in run.ok_records]
    summary = run.summary[key]
    if not xs:
        raise MetricsError(f"{run.cell.label} in {run.run}: no request that succeeded")
    for p in PERCENTILES:
        got, said = percentile(xs, p), summary.get(f"p{p}") if isinstance(summary, dict) else None
        if got != said:
            raise MetricsError(
                f"{run.cell.label} in {run.run}: {key} p{p} is {got} in the records, the summary says {said}"
            )
    return xs


def cell_intervals(
    cell_runs: Sequence[CellRun],
    *,
    level: float = bootstrap.DEFAULT_LEVEL,
    resamples: int = bootstrap.DEFAULT_RESAMPLES,
    seed: int = bootstrap.DEFAULT_SEED,
) -> CellIntervals:
    """Intervals for one cell from its runs, as grouped by `runs.load_run_set`."""
    if not cell_runs:
        raise MetricsError("no runs")
    cell = cell_runs[0].cell
    if any(cr.cell != cell for cr in cell_runs):
        raise MetricsError("the runs are not all of one cell")
    settings = {"level": level, "resamples": resamples, "seed": seed}
    percentiles = {f"p{p}": partial(percentile, p=p) for p in PERCENTILES}
    ttft = [_times(cr, "ttft_ms") for cr in cell_runs]
    latency = [_times(cr, "latency_ms") for cr in cell_runs]
    return CellIntervals(
        cell=cell,
        runs=tuple(cr.run for cr in cell_runs),
        requests=sum(len(xs) for xs in ttft),
        failed=sum(len(cr.records) - len(cr.ok_records) for cr in cell_runs),
        throughput=bootstrap.interval([cr.summary["output_tokens_per_s"] for cr in cell_runs], **settings),
        ttft_ms=bootstrap.nested_intervals(ttft, percentiles, **settings),
        latency_ms=bootstrap.nested_intervals(latency, percentiles, **settings),
    )
