"""Run sets, bench/runs.py: read results/repeats/rNN/, group the files by cell, and refuse to mix runs
that were not set up the same way.

The run sets here are written into a temporary directory by `write_run`. Their shape (the keys of a
summary file and of a per-request record) is taken from the committed one-run-per-cell file
results/vllm-short-c8.json and from internal/loadgen/run.go. Every number they hold is a test
fixture. None of them is a measurement.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

from matrix import Cell, matrix  # noqa: E402

import runs  # noqa: E402

TEMPLATE = json.loads((ROOT / "results" / "vllm-short-c8.json").read_text())
VERSIONS = {"vllm": "0.20.2", "sglang": "0.5.2"}
TWO_CELLS = [Cell("vllm", 1, "short"), Cell("sglang", 8, "medium")]


def stem(cell: Cell) -> str:
    return f"{cell.engine}-{cell.bucket}-c{cell.concurrency}" + ("" if cell.prefix_caching else "-nocache")


def fixture_summary(cell: Cell, *, errors: int = 0, **override) -> dict:
    s = json.loads(json.dumps(TEMPLATE))
    s.update(
        engine=cell.engine,
        bucket=cell.bucket,
        concurrency=cell.concurrency,
        prefix_caching=cell.prefix_caching,
        requests=cell.requests,
        errors=errors,
        output_tokens_per_s=100.0 + cell.concurrency,
        commit="fixture",
    )
    s["environment"] = dict(s["environment"], engine=cell.engine, engine_version=VERSIONS[cell.engine])
    flags = ["-m", f"{cell.engine}.fixture", "--model", s["model"]]
    s["server_flags"] = flags + ([] if cell.prefix_caching else ["--no-enable-prefix-caching"])
    for key, value in override.items():
        if key in s["environment"] and key not in s:
            s["environment"][key] = value
        else:
            s[key] = value
    return s


def fixture_records(cell: Cell, n: int, errors: int = 0) -> list[dict]:
    out = []
    for i in range(n):
        r = {
            "index": i,
            "engine": cell.engine,
            "bucket": cell.bucket,
            "concurrency": cell.concurrency,
            "ttft_ms": 50.0 + i,
            "latency_ms": 1000.0 + 10 * i,
            "prompt_tokens": 40,
            "completion_tokens": 128,
        }
        if i < errors:
            r.update(ttft_ms=0, latency_ms=0, completion_tokens=0, error="fixture error")
        out.append(r)
    return out


def write_cell(run_dir: Path, cell: Cell, *, summary: dict | None = None, records: list[dict] | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    s = summary if summary is not None else fixture_summary(cell)
    recs = records if records is not None else fixture_records(cell, s["requests"], s["errors"])
    (run_dir / f"{stem(cell)}.json").write_text(json.dumps(s, indent=2))
    (run_dir / f"{stem(cell)}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def write_run(root: Path, name: str, cells: list[Cell], coldstart: bool = True) -> Path:
    run_dir = root / name
    for cell in cells:
        write_cell(run_dir, cell)
    if coldstart:
        (run_dir / "coldstart-vllm-pc.json").write_text(json.dumps({"engine": "vllm", "server_ready_s": 1.0}))
    return run_dir


@pytest.fixture
def two_runs(tmp_path: Path) -> Path:
    for name in ("r01", "r02"):
        write_run(tmp_path, name, TWO_CELLS)
    return tmp_path


# Loading and grouping


def test_two_runs_group_by_cell(two_runs: Path):
    rs = runs.load_run_set(two_runs)
    assert rs.runs == ("r01", "r02")
    assert list(rs.cells) == [Cell("vllm", 1, "short"), Cell("sglang", 8, "medium")]
    for cell, cell_runs in rs.cells.items():
        assert [cr.run for cr in cell_runs] == ["r01", "r02"]
        assert all(cr.cell == cell for cr in cell_runs)
        assert all(len(cr.records) == cell.requests for cr in cell_runs)


def test_cells_come_in_matrix_order(tmp_path: Path):
    cells = list(reversed(matrix()))
    write_run(tmp_path, "r01", cells)
    rs = runs.load_run_set(tmp_path)
    assert list(rs.cells) == matrix()
    assert rs.missing == {"r01": ()}
    assert rs.complete_cells() == matrix()


def test_runs_come_in_number_order(tmp_path: Path):
    for name in ("r10", "r02", "r01"):
        write_run(tmp_path, name, TWO_CELLS)
    assert runs.load_run_set(tmp_path).runs == ("r01", "r02", "r10")


def test_records_keep_their_fields_and_order(two_runs: Path):
    cr = runs.load_run_set(two_runs).cells[Cell("vllm", 1, "short")][0]
    assert [r["index"] for r in cr.records] == list(range(8))
    assert cr.records[3]["ttft_ms"] == 53.0
    assert cr.records[3]["latency_ms"] == 1030.0
    assert cr.summary["output_tokens_per_s"] == 101.0


def test_failed_requests_are_kept_and_counted(tmp_path: Path):
    cell = Cell("vllm", 1, "short")
    write_cell(tmp_path / "r01", cell, summary=fixture_summary(cell, errors=2))
    cr = runs.load_run_set(tmp_path).cells[cell][0]
    assert len(cr.records) == 8
    assert len(cr.ok_records) == 6
    assert all("error" not in r for r in cr.ok_records)


def test_setup_is_recorded(two_runs: Path):
    cr = runs.load_run_set(two_runs).cells[Cell("sglang", 8, "medium")][0]
    assert cr.setup["model"] == TEMPLATE["model"]
    assert cr.setup["dtype"] == TEMPLATE["dtype"]
    assert cr.setup["gpu"] == TEMPLATE["gpu"]
    assert cr.setup["engine_version"] == "0.5.2"
    assert cr.setup["max_tokens"] == TEMPLATE["max_tokens"]
    assert cr.setup["model_revision"] == TEMPLATE["environment"]["model_revision"]
    assert cr.setup["server_flags"] == ("-m", "sglang.fixture", "--model", TEMPLATE["model"])
    assert set(cr.setup) == set(runs.SETUP_FIELDS)


def test_nocache_cell_is_its_own_cell(tmp_path: Path):
    on, off = Cell("vllm", 32, "long"), Cell("vllm", 32, "long", prefix_caching=False)
    write_run(tmp_path, "r01", [on, off])
    rs = runs.load_run_set(tmp_path)
    assert list(rs.cells) == [on, off]
    assert rs.cells[off][0].summary["prefix_caching"] is False


def test_the_input_files_are_not_changed(two_runs: Path):
    before = {p: p.read_bytes() for p in sorted(two_runs.rglob("*")) if p.is_file()}
    runs.load_run_set(two_runs)
    after = {p: p.read_bytes() for p in sorted(two_runs.rglob("*")) if p.is_file()}
    assert before == after


# Missing cells


def test_missing_cells_are_listed_per_run(tmp_path: Path):
    write_run(tmp_path, "r01", TWO_CELLS)
    write_run(tmp_path, "r02", TWO_CELLS[:1])
    rs = runs.load_run_set(tmp_path)
    full = matrix()
    assert rs.missing["r01"] == tuple(c for c in full if c not in TWO_CELLS)
    assert rs.missing["r02"] == tuple(c for c in full if c != TWO_CELLS[0])
    assert rs.complete_cells() == [TWO_CELLS[0]]
    assert [cr.run for cr in rs.cells[TWO_CELLS[1]]] == ["r01"]


def test_expected_cells_can_be_narrowed(two_runs: Path):
    rs = runs.load_run_set(two_runs, expected=TWO_CELLS)
    assert rs.missing == {"r01": (), "r02": ()}


def test_describe_lists_runs_cells_and_missing(tmp_path: Path):
    write_run(tmp_path, "r01", TWO_CELLS)
    write_run(tmp_path, "r02", TWO_CELLS[:1])
    text = runs.describe(runs.load_run_set(tmp_path, expected=TWO_CELLS))
    assert "2 runs (r01, r02)" in text
    assert "vllm c=1 short: 2 runs" in text
    assert "sglang c=8 medium: 1 run" in text
    assert "r02 is missing: sglang c=8 medium" in text


# Refusals: mixing runs that were not set up the same way


@pytest.mark.parametrize(
    "field, value",
    [
        ("model", "Qwen/Qwen2.5-0.5B-Instruct"),
        ("dtype", "float16"),
        ("gpu", "A10"),
        ("engine_version", "0.35.0"),
        ("model_revision", "0000000000000000000000000000000000000000"),
        ("max_tokens", 64),
        ("server_flags", ["-m", "vllm.fixture", "--model", "other"]),
    ],
)
def test_a_run_set_up_differently_is_refused(two_runs: Path, field: str, value):
    cell = TWO_CELLS[0]
    write_cell(two_runs / "r02", cell, summary=fixture_summary(cell, **{field: value}))
    with pytest.raises(runs.RunSetError) as err:
        runs.load_run_set(two_runs)
    message = str(err.value)
    assert field in message
    assert "r01" in message and "r02" in message
    assert "vllm c=1 short" in message


def test_one_engine_version_per_engine_across_cells(tmp_path: Path):
    a, b = Cell("vllm", 1, "short"), Cell("vllm", 8, "short")
    write_cell(tmp_path / "r01", a)
    write_cell(tmp_path / "r01", b, summary=fixture_summary(b, engine_version="0.35.0"))
    with pytest.raises(runs.RunSetError, match="engine_version"):
        runs.load_run_set(tmp_path)


def test_one_model_across_engines(tmp_path: Path):
    a, b = TWO_CELLS
    write_cell(tmp_path / "r01", a)
    write_cell(tmp_path / "r01", b, summary=fixture_summary(b, model="other/model"))
    with pytest.raises(runs.RunSetError, match="model"):
        runs.load_run_set(tmp_path)


def test_commit_and_timestamp_may_differ(two_runs: Path):
    cell = TWO_CELLS[0]
    write_cell(
        two_runs / "r02", cell, summary=fixture_summary(cell, commit="abc1234", timestamp_utc="2027-01-01T00:00:00Z")
    )
    assert len(runs.load_run_set(two_runs).cells[cell]) == 2


# Refusals: bad input


def test_no_run_directory_is_an_error(tmp_path: Path):
    with pytest.raises(runs.RunSetError, match="no run directories"):
        runs.load_run_set(tmp_path)


def test_missing_root_is_an_error(tmp_path: Path):
    with pytest.raises(runs.RunSetError, match="not a directory"):
        runs.load_run_set(tmp_path / "absent")


def test_a_run_with_no_cells_is_an_error(two_runs: Path):
    (two_runs / "r03").mkdir()
    with pytest.raises(runs.RunSetError, match="r03 has no cell files"):
        runs.load_run_set(two_runs)


@pytest.mark.parametrize("name", ["r1", "r001", "run01", "r00", "R01"])
def test_a_directory_that_is_not_a_run_is_an_error(two_runs: Path, name: str):
    (two_runs / name).mkdir()
    with pytest.raises(runs.RunSetError, match="not a run directory"):
        runs.load_run_set(two_runs)


def test_a_stray_file_is_an_error(two_runs: Path):
    (two_runs / "r01" / "notes.txt").write_text("x")
    with pytest.raises(runs.RunSetError, match="notes.txt"):
        runs.load_run_set(two_runs)


def test_records_without_a_summary_are_an_error(two_runs: Path):
    (two_runs / "r01" / "vllm-short-c1.json").unlink()
    with pytest.raises(runs.RunSetError, match="no summary"):
        runs.load_run_set(two_runs)


def test_a_summary_without_records_is_an_error(two_runs: Path):
    (two_runs / "r01" / "vllm-short-c1.jsonl").unlink()
    with pytest.raises(runs.RunSetError, match="no per-request records"):
        runs.load_run_set(two_runs)


def test_a_cell_outside_the_matrix_is_an_error(tmp_path: Path):
    write_cell(
        tmp_path / "r01", Cell("vllm", 4, "short"), summary=fixture_summary(Cell("vllm", 8, "short"), concurrency=4)
    )
    with pytest.raises(runs.RunSetError, match="not a cell of the matrix"):
        runs.load_run_set(tmp_path)


def test_a_file_name_that_disagrees_with_its_summary_is_an_error(tmp_path: Path):
    cell = Cell("vllm", 1, "short")
    write_cell(tmp_path / "r01", cell, summary=fixture_summary(cell, bucket="long"))
    with pytest.raises(runs.RunSetError, match="bucket"):
        runs.load_run_set(tmp_path)


def test_a_summary_missing_a_field_is_an_error(two_runs: Path):
    path = two_runs / "r01" / "vllm-short-c1.json"
    s = json.loads(path.read_text())
    del s["latency_ms"]
    path.write_text(json.dumps(s))
    with pytest.raises(runs.RunSetError, match="latency_ms"):
        runs.load_run_set(two_runs)


def test_a_summary_without_an_engine_version_is_an_error(two_runs: Path):
    path = two_runs / "r01" / "vllm-short-c1.json"
    s = json.loads(path.read_text())
    del s["environment"]["engine_version"]
    path.write_text(json.dumps(s))
    with pytest.raises(runs.RunSetError, match="engine_version"):
        runs.load_run_set(two_runs)


def test_a_summary_that_is_not_json_is_an_error(two_runs: Path):
    (two_runs / "r01" / "vllm-short-c1.json").write_text("{not json")
    with pytest.raises(runs.RunSetError, match="vllm-short-c1.json"):
        runs.load_run_set(two_runs)


def test_a_record_line_that_is_not_json_is_an_error(two_runs: Path):
    with (two_runs / "r01" / "vllm-short-c1.jsonl").open("a") as f:
        f.write("{oops\n")
    with pytest.raises(runs.RunSetError, match="line 9"):
        runs.load_run_set(two_runs)


def test_record_count_must_match_the_summary(tmp_path: Path):
    cell = Cell("vllm", 1, "short")
    write_cell(tmp_path / "r01", cell, records=fixture_records(cell, 7))
    with pytest.raises(runs.RunSetError, match="7 records, summary says 8"):
        runs.load_run_set(tmp_path)


def test_error_count_must_match_the_summary(tmp_path: Path):
    cell = Cell("vllm", 1, "short")
    write_cell(tmp_path / "r01", cell, records=fixture_records(cell, 8, errors=1))
    with pytest.raises(runs.RunSetError, match="1 failed records, summary says 0"):
        runs.load_run_set(tmp_path)


def test_a_record_from_another_cell_is_an_error(tmp_path: Path):
    cell = Cell("vllm", 1, "short")
    recs = fixture_records(cell, 8)
    recs[5]["concurrency"] = 8
    write_cell(tmp_path / "r01", cell, records=recs)
    with pytest.raises(runs.RunSetError, match="line 6"):
        runs.load_run_set(tmp_path)


@pytest.mark.parametrize("field", ["ttft_ms", "latency_ms", "completion_tokens", "index"])
def test_a_record_missing_a_field_is_an_error(tmp_path: Path, field: str):
    cell = Cell("vllm", 1, "short")
    recs = fixture_records(cell, 8)
    del recs[0][field]
    write_cell(tmp_path / "r01", cell, records=recs)
    with pytest.raises(runs.RunSetError, match=field):
        runs.load_run_set(tmp_path)


@pytest.mark.parametrize("value", [float("nan"), -1.0, "12", None, True])
def test_a_record_time_that_is_not_a_finite_non_negative_number_is_an_error(tmp_path: Path, value):
    cell = Cell("vllm", 1, "short")
    recs = fixture_records(cell, 8)
    recs[2]["latency_ms"] = value
    write_cell(tmp_path / "r01", cell, records=recs)
    with pytest.raises(runs.RunSetError, match="latency_ms"):
        runs.load_run_set(tmp_path)


def test_command_line_prints_the_description(two_runs: Path, capsys):
    assert runs.main([str(two_runs)]) == 0
    assert "2 runs (r01, r02)" in capsys.readouterr().out


def test_command_line_exits_2_on_bad_input(tmp_path: Path, capsys):
    assert runs.main([str(tmp_path)]) == 2
    assert "no run directories" in capsys.readouterr().err


# The committed repeats


def test_the_committed_repeats_load():
    """Once the workflow has committed results/repeats/, it must load as one run set."""
    root = ROOT / "results" / "repeats"
    if not root.exists():
        pytest.skip("results/repeats/ is not committed yet (no repeats request has run)")
    rs = runs.load_run_set(root)
    assert rs.runs
    assert all(len(cell_runs) >= 1 for cell_runs in rs.cells.values())
