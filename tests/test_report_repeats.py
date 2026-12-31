"""Slice 28: the repeated runs in the report (bench/report.py), a table with intervals and a chart
with error bars.

The run sets are written into temporary directories with the helpers of tests/test_runs.py. Every
number in them is a test fixture, not a measurement. The last tests read the committed repeats, and
check only that what the report says about them is what the result files say.
"""

import json
import math
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
import report  # noqa: E402
from matrix import Cell  # noqa: E402
from test_runs import fixture_records, fixture_summary, write_cell  # noqa: E402

import runs  # noqa: E402

VLLM = Cell("vllm", 1, "short")
VLLM_OFF = Cell("vllm", 32, "short", prefix_caching=False)
SGLANG = Cell("sglang", 8, "medium")
CELLS = [VLLM, VLLM_OFF, SGLANG]
SPEEDS = (100.0, 104.0, 99.0)
FAST = {"resamples": 200}


def write_pass(root: Path, name: str, speed: float, cells=CELLS, shift: float = 0.0, errors: int = 0) -> None:
    """One fixture pass. Unlike `write_run`, the percentiles in a summary are those of its records."""
    for cell in cells:
        records = fixture_records(cell, cell.requests, errors)
        for r in records:
            if not r.get("error"):
                r["ttft_ms"] += shift
        summary = fixture_summary(cell, errors=errors, output_tokens_per_s=speed)
        for key in ("ttft_ms", "latency_ms"):
            xs = sorted(r[key] for r in records if not r.get("error"))
            summary[key] = {f"p{p}": xs[max(1, math.ceil(p / 100 * len(xs))) - 1] for p in (50, 95, 99)}
        write_cell(root / name, cell, summary=summary, records=records)


@pytest.fixture
def three(tmp_path: Path) -> Path:
    root = tmp_path / "repeats"
    for i, speed in enumerate(SPEEDS):
        write_pass(root, f"r0{i + 1}", speed, shift=float(i))
    return root


def rows(text: str) -> list[list[str]]:
    lines = [line for line in text.splitlines() if line.startswith(("| vllm |", "| sglang |"))]
    return [[part.strip() for part in line.strip("|").split("|")] for line in lines]


def header(text: str) -> list[str]:
    line = next(line for line in text.splitlines() if line.startswith("| Engine |"))
    return [part.strip() for part in line.strip("|").split("|")]


# No run set, no change


def test_no_directory_gives_nothing(tmp_path: Path):
    assert report.load_repeats(tmp_path / "repeats") is None
    assert report.repeats_section(None) == ""


def report_dir(tmp_path: Path, monkeypatch) -> Path:
    """A copy of the committed one-run-per-cell files, as the results directory of the report."""
    results = tmp_path / "results"
    results.mkdir()
    for path in (ROOT / "results").glob("*.json"):
        shutil.copy(path, results / path.name)
    monkeypatch.setattr(report, "RESULTS", results)
    return results


def test_without_repeats_the_report_is_the_single_run_report(tmp_path: Path, monkeypatch):
    results = report_dir(tmp_path, monkeypatch)
    report.main()
    text = (results / "summary.md").read_text()
    summaries, cold = report.load()
    assert text == report.table(summaries) + report.cold_start_table(cold) + report.environment_block(cold)
    assert "Repeated runs" not in text
    assert not (results / report.REPEATS_CHART).exists()


# The table with intervals


def test_one_row_per_cell_in_the_order_of_the_single_run_table(three: Path):
    text = report.repeats_section(report.load_repeats(three, **FAST))
    assert "## Repeated runs" in text
    assert [r[:4] for r in rows(text)] == [
        ["sglang", "on", "medium", "8"],
        ["vllm", "off", "short", "32"],
        ["vllm", "on", "short", "1"],
    ]


def test_every_number_is_the_interval_of_that_cell(three: Path):
    text = report.repeats_section(report.load_repeats(three))
    row = dict(zip(header(text), rows(text)[2], strict=True))
    want = metrics.cell_intervals(runs.load_run_set(three).cells[VLLM])

    def shown(iv, digits):
        return f"{iv.estimate:.{digits}f} [{iv.low:.{digits}f}, {iv.high:.{digits}f}]"

    assert row["Runs"] == "3"
    assert row["Requests"] == str(3 * VLLM.requests)
    assert row["Failed"] == "0"
    assert row["Output tok/s"] == shown(want.throughput, 1) == "101.0 [99.0, 104.0]"
    assert row["TTFT p50 ms"] == shown(want.ttft_ms["p50"], 0)
    assert row["TTFT p95 ms"] == shown(want.ttft_ms["p95"], 0)
    assert row["TTFT p99 ms"] == shown(want.ttft_ms["p99"], 0)
    assert row["Latency p95 ms"] == shown(want.latency_ms["p95"], 0)


def test_the_text_says_how_the_intervals_were_made(three: Path):
    text = report.repeats_section(report.load_repeats(three, **FAST))
    assert "95% bootstrap interval" in text
    assert "200 resamples, seed 0" in text
    assert "3 passes (r01, r02, r03)" in text
    assert "vllm 0.20.2" in text and "sglang 0.5.2" in text
    assert "at commit fixture" in text


def test_failed_requests_are_shown(tmp_path: Path):
    for i, speed in enumerate(SPEEDS):
        write_pass(tmp_path, f"r0{i + 1}", speed, cells=[SGLANG], errors=i)
    row = rows(report.repeats_section(report.load_repeats(tmp_path, **FAST)))[0]
    assert row[4:7] == ["3", str(3 * SGLANG.requests - 3), "3"]


# Too few runs is said, and no number is shown


@pytest.mark.parametrize("count", [1, 2])
def test_too_few_passes_give_no_number(tmp_path: Path, count: int):
    for i in range(count):
        write_pass(tmp_path, f"r0{i + 1}", SPEEDS[i])
    repeats = report.load_repeats(tmp_path, **FAST)
    text = report.repeats_section(repeats)
    assert repeats.intervals == {}
    assert rows(text) == []
    assert f"{count} pass" in text and "at least 3" in text
    assert "100.0" not in text and "104.0" not in text


def test_a_cell_with_too_few_runs_is_named_and_the_others_keep_their_rows(three: Path):
    for suffix in ("json", "jsonl"):
        (three / "r02" / f"vllm-short-c32-nocache.{suffix}").unlink()
    repeats = report.load_repeats(three, **FAST)
    text = report.repeats_section(repeats)
    assert set(repeats.intervals) == {VLLM, SGLANG}
    assert len(rows(text)) == 2
    line = next(line for line in text.splitlines() if line.startswith("No interval, fewer than 3 runs: "))
    assert f"{VLLM_OFF.label} (2)" in line
    # A cell that no pass has is named too. The fixture has 3 of the 21 cells.
    assert f"{Cell('vllm', 1, 'long').label} (0)" in line
    assert VLLM.label not in line and SGLANG.label not in line


# Bad input stops the report


def test_a_damaged_run_set_stops_the_report(tmp_path: Path, monkeypatch):
    results = report_dir(tmp_path, monkeypatch)
    write_pass(results / "repeats", "r01", 100.0)
    (results / "repeats" / "r01" / "vllm-short-c1.jsonl").unlink()
    with pytest.raises(SystemExit, match="report: .*vllm-short-c1"):
        report.main()
    assert not (results / "summary.md").exists()


def test_a_summary_that_disagrees_with_its_records_stops_the_report(three: Path):
    path = three / "r02" / "vllm-short-c1.json"
    summary = json.loads(path.read_text())
    summary["ttft_ms"]["p95"] += 1
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="p95"):
        report.load_repeats(three, **FAST)


# The chart


def test_error_bars_are_the_interval_ends(three: Path):
    series = report.repeats_series(report.load_repeats(three))
    # Prefix caching off is left out, as in the single-run chart.
    assert sorted(series) == ["sglang medium", "vllm short"]
    xs, ys, below, above = series["vllm short"]
    assert (xs, ys, below, above) == ([1], [101.0], [2.0], [3.0])


def test_main_adds_the_section_and_a_second_chart(tmp_path: Path, monkeypatch):
    results = report_dir(tmp_path, monkeypatch)
    for i, speed in enumerate(SPEEDS):
        write_pass(results / "repeats", f"r0{i + 1}", speed)
    report.main()
    text = (results / "summary.md").read_text()
    summaries, cold = report.load()
    assert text.startswith(report.table(summaries) + report.cold_start_table(cold))
    assert text.count("## Repeated runs") == 1
    assert (results / report.REPEATS_CHART).stat().st_size > 1000


def test_no_second_chart_without_an_interval(tmp_path: Path, monkeypatch):
    results = report_dir(tmp_path, monkeypatch)
    write_pass(results / "repeats", "r01", 100.0)
    report.main()
    assert "## Repeated runs" in (results / "summary.md").read_text()
    assert not (results / report.REPEATS_CHART).exists()


# The single-run table keeps its caveat once there are two tables


def test_the_section_points_out_that_the_first_table_is_one_run_per_cell(three: Path):
    text = report.repeats_section(report.load_repeats(three, **FAST))
    assert "one run per cell" in text


# The committed repeats


def test_the_committed_repeats_can_be_reported():
    repeats = report.load_repeats(ROOT / "results" / "repeats", resamples=100)
    text = report.repeats_section(repeats)
    with_interval = [c for c, crs in repeats.run_set.cells.items() if len(crs) >= 3]
    assert len(rows(text)) == len(with_interval)
    assert ", ".join(repeats.run_set.runs) in text
