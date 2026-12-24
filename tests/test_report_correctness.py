"""Slice 23a: the correctness section of the report (bench/report.py).

The section is built from the comparison.json files that bench/correctness_run.py writes under
results/correctness/<cell>/. The fixtures here are made by running the runner against the mock,
so they have the real file format. Every number in them is a test fixture, not a measurement,
and they live in pytest's temporary directories, never in results/.
"""

import contextlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness_run as runner  # noqa: E402
import matrix  # noqa: E402
import mock_server  # noqa: E402
import report  # noqa: E402

VLLM_NEW = matrix.CorrectnessCell("vllm", "0.35.0", "default", "greedy")
VLLM_NEW_EXACT = matrix.CorrectnessCell("vllm", "0.35.0", "deterministic", "greedy")
VLLM_PIN = matrix.CorrectnessCell("vllm", "0.20.2", "default", "greedy")
SGLANG_PIN_GREEDY = matrix.CorrectnessCell("sglang", "0.5.2", "default", "greedy")
SGLANG_PIN_SEEDED = matrix.CorrectnessCell("sglang", "0.5.2", "default", "seeded")
CONDITIONS = ["b4-f1", "b16-f1", "b1-f8", "b1-f32", "b1-f8-s1", "b1-f8-s1-g4"]


def starts(script=None):
    parsed = mock_server.parse_script(script or {})

    @contextlib.contextmanager
    def start(number):
        with mock_server.MockServer(script=parsed, instance=number) as server:
            yield runner.Running(url=server.url, ready_s=1.0, details={"command": ["mock", str(number)]})

    return start


def make(out, cells, script=None):
    runner.run_mode(cells, start=starts(script), out_dir=out, model=mock_server.DEFAULT_MODEL)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Clean cells, a batch-dependent cell, one that changes across restarts, and a reported only cell.

    The SGLang pin runs both profiles in one call, as the real runner does, so only its first
    profile (greedy) has a cold record.
    """
    out = tmp_path_factory.mktemp("results") / "correctness"
    make(out, [VLLM_NEW])
    make(out, [VLLM_NEW_EXACT], {"batch_fault": {"from_position": 3, "batch_size_above": 4}})
    make(out, [VLLM_PIN], {"restart_fault": {"from_position": 2}})
    make(out, [SGLANG_PIN_GREEDY, SGLANG_PIN_SEEDED])
    return out


def rows(text):
    return [line for line in text.splitlines() if line.startswith("| vllm") or line.startswith("| sglang")]


def row(text, cell):
    found = [
        r for r in rows(text) if r.startswith(f"| {cell.engine} | {cell.version} | {cell.mode} | {cell.profile} |")
    ]
    assert len(found) == 1, found
    return [part.strip() for part in found[0].strip("|").split("|")]


def header(text):
    line = next(line for line in text.splitlines() if line.startswith("| Engine | Version"))
    return [part.strip() for part in line.strip("|").split("|")]


# No files, no section


def test_no_correctness_directory_gives_no_section(tmp_path):
    assert report.correctness_section(tmp_path / "correctness") == ""


def test_an_empty_correctness_directory_gives_no_section(tmp_path):
    (tmp_path / "correctness").mkdir()
    assert report.correctness_section(tmp_path / "correctness") == ""


def test_the_written_summary_is_unchanged_without_correctness_files(tmp_path, monkeypatch, results):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    (tmp_path / "vllm-short-c1.json").write_text(json.dumps(summary()))
    report.main()
    without = (tmp_path / "summary.md").read_text()
    assert "Correctness" not in without
    summaries, cold = report.load()
    assert without == report.table(summaries) + report.cold_start_table(cold) + report.environment_block(cold)


def test_the_written_summary_gains_the_section_when_files_exist(tmp_path, monkeypatch, results):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    (tmp_path / "vllm-short-c1.json").write_text(json.dumps(summary()))
    (tmp_path / "correctness").mkdir()
    for cell in (VLLM_NEW,):
        (tmp_path / "correctness" / cell.name).mkdir()
        source = results / cell.name / "comparison.json"
        (tmp_path / "correctness" / cell.name / "comparison.json").write_text(source.read_text())
    report.main()
    text = (tmp_path / "summary.md").read_text()
    assert "## Correctness" in text
    assert text.index("## Correctness") > text.index("| Engine | Prefix cache")
    assert len(rows(report.correctness_section(tmp_path / "correctness"))) == 1


# The table


def test_one_row_per_cell_in_engine_version_mode_profile_order(results):
    text = report.correctness_section(results)
    assert "## Correctness" in text
    assert [r.split("|")[1:5] for r in rows(text)] == [
        [" sglang ", " 0.5.2 ", " default ", " greedy "],
        [" sglang ", " 0.5.2 ", " default ", " seeded "],
        [" vllm ", " 0.20.2 ", " default ", " greedy "],
        [" vllm ", " 0.35.0 ", " default ", " greedy "],
        [" vllm ", " 0.35.0 ", " deterministic ", " greedy "],
    ]


def test_versions_sort_as_numbers_not_as_text(tmp_path, results):
    out = tmp_path / "correctness"
    for cell in (VLLM_NEW, VLLM_PIN):
        (out / cell.name).mkdir(parents=True)
        (out / cell.name / "comparison.json").write_text((results / cell.name / "comparison.json").read_text())
    versions = [r.split("|")[2].strip() for r in rows(report.correctness_section(out))]
    assert versions == ["0.20.2", "0.35.0"]


def test_there_is_one_column_per_condition_in_the_order_run(results):
    columns = header(report.correctness_section(results))
    assert columns[:5] == ["Engine", "Version", "Mode", "Profile", "Verdict"]
    assert columns[5:7] == ["Restart", "Cold"]
    assert columns[7 : 7 + len(CONDITIONS)] == CONDITIONS
    assert columns[-2:] == ["Largest logprob gap", "On mismatch"]


def test_a_clean_cell_passes_with_no_differences(results):
    cells = dict(
        zip(
            header(report.correctness_section(results)), row(report.correctness_section(results), VLLM_NEW), strict=True
        )
    )
    assert cells["Verdict"] == "pass"
    assert cells["Restart"] == "0 of 14 differ"
    assert cells["Cold"] == "match, match"
    for name in CONDITIONS:
        assert cells[name].startswith("0 of ") and cells[name].endswith(" differ")
    assert cells["On mismatch"] == "fail"


def test_a_batch_dependent_cell_names_the_condition_and_the_first_position(results):
    text = report.correctness_section(results)
    cells = dict(zip(header(text), row(text, VLLM_NEW_EXACT), strict=True))
    comparison = json.loads((results / VLLM_NEW_EXACT.name / "comparison.json").read_text())
    b16 = next(c for c in comparison["conditions"] if c["condition"]["name"] == "b16-f1")
    assert cells["Verdict"] == "fail"
    assert cells["b16-f1"] == f"{b16['counts']['mismatch']} of {b16['counts']['outputs']} differ, from token 3"
    assert b16["counts"]["mismatch"] > 0
    assert cells["b4-f1"].startswith("0 of ")
    assert cells["Restart"] == "0 of 14 differ"


def test_a_cell_that_changes_across_restarts_shows_it_in_the_restart_column(results):
    text = report.correctness_section(results)
    cells = dict(zip(header(text), row(text, VLLM_PIN), strict=True))
    assert cells["Verdict"] == "fail"
    assert cells["Restart"] == "14 of 14 differ, from token 2"
    assert all(cells[name].startswith("0 of ") for name in CONDITIONS)


def test_a_cell_without_a_cold_record_says_not_recorded(results):
    text = report.correctness_section(results)
    cells = dict(zip(header(text), row(text, SGLANG_PIN_SEEDED), strict=True))
    assert cells["Cold"] == "not recorded, not recorded"
    greedy = dict(zip(header(text), row(text, SGLANG_PIN_GREEDY), strict=True))
    assert greedy["Cold"] == "match, match"
    assert greedy["On mismatch"] == "fail"


def test_a_reported_only_cell_says_so_and_gives_the_reason(results):
    text = report.correctness_section(results)
    cells = dict(zip(header(text), row(text, SGLANG_PIN_SEEDED), strict=True))
    assert cells["On mismatch"] == "report only"
    assert "SGLang 0.5.2 drops the per-request seed outside deterministic mode (SGLang 48474)" in text


def test_failed_requests_and_missing_references_are_counted_next_to_mismatches():
    entry = {
        "counts": {"outputs": 16, "match": 10, "mismatch": 3, "failed": 2, "no_reference": 1},
        "first_position": 5,
    }
    assert report.counts_text(entry) == "3 of 16 differ, from token 5, 2 failed, 1 no reference"
    assert (
        report.counts_text(
            {
                **entry,
                "counts": {**entry["counts"], "mismatch": 0, "failed": 0, "no_reference": 0},
                "first_position": None,
            }
        )
        == "0 of 16 differ"
    )


def test_the_logprob_gap_is_the_largest_over_conditions_and_restart():
    comparison = {
        "stability": {"restart": {"largest_logprob_gap": 0.002}},
        "conditions": [
            {"largest_logprob_gap": None},
            {"largest_logprob_gap": 0.0123456},
            {"largest_logprob_gap": 0.01},
        ],
    }
    assert report.largest_gap(comparison) == pytest.approx(0.0123456)
    assert report.largest_gap({"stability": None, "conditions": [{"largest_logprob_gap": None}]}) is None


def test_a_condition_a_cell_did_not_run_is_marked(tmp_path, results):
    out = tmp_path / "correctness"
    for cell in (VLLM_NEW, VLLM_PIN):
        (out / cell.name).mkdir(parents=True)
        doc = json.loads((results / cell.name / "comparison.json").read_text())
        if cell is VLLM_PIN:
            doc["conditions"] = [c for c in doc["conditions"] if c["condition"]["name"] != "b1-f32"]
        (out / cell.name / "comparison.json").write_text(json.dumps(doc))
    text = report.correctness_section(out)
    cells = dict(zip(header(text), row(text, VLLM_PIN), strict=True))
    assert cells["b1-f32"] == "not run"


# What the section says around the table


def test_the_section_states_the_prompt_set_settings_and_one_run_per_cell(results):
    text = report.correctness_section(results)
    comparison = json.loads((results / VLLM_NEW.name / "comparison.json").read_text())
    prompt_set = comparison["reference"]["prompt_set"]
    assert f"{prompt_set['name']} (sha256 {prompt_set['sha256'][:12]})" in text
    assert f"max_tokens {comparison['reference']['settings']['max_tokens']}" in text
    assert "One run of the suite per cell" in text
    assert "prefix caching off" in text


def test_both_vllm_versions_in_one_table_carry_the_backend_note(results):
    assert "Transformers backend" in report.correctness_section(results)


def test_one_vllm_version_alone_has_no_backend_note(tmp_path, results):
    out = tmp_path / "correctness"
    (out / VLLM_NEW.name).mkdir(parents=True)
    (out / VLLM_NEW.name / "comparison.json").write_text((results / VLLM_NEW.name / "comparison.json").read_text())
    assert "Transformers backend" not in report.correctness_section(out)


def test_an_incomplete_cell_is_listed_and_not_counted(tmp_path, results):
    out = tmp_path / "correctness"
    (out / VLLM_NEW.name).mkdir(parents=True)
    (out / VLLM_NEW.name / "comparison.json").write_text((results / VLLM_NEW.name / "comparison.json").read_text())
    (out / VLLM_PIN.name).mkdir()
    (out / VLLM_PIN.name / "reference-1.json").write_text("{}")
    text = report.correctness_section(out)
    assert len(rows(text)) == 1
    assert f"Incomplete, no comparison.json: {VLLM_PIN.name}" in text


def test_only_incomplete_cells_still_give_a_section_that_says_so(tmp_path):
    out = tmp_path / "correctness"
    (out / VLLM_PIN.name).mkdir(parents=True)
    text = report.correctness_section(out)
    assert "## Correctness" in text and rows(text) == []
    assert f"Incomplete, no comparison.json: {VLLM_PIN.name}" in text


# Refusals: a damaged file is an error, never a silent gap


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda doc: "not json", "cannot be read"),
        (lambda doc: {**doc, "format": "something-else"}, "not a correctness-comparison-v1 file"),
        (lambda doc: {**doc, "verdict": "maybe"}, "verdict"),
        (
            lambda doc: {
                **doc,
                "reference": {
                    **doc["reference"],
                    "engine": {"name": "vllm", "version": "0.35.0", "mode": "deterministic"},
                },
            },
            "does not match its directory",
        ),
    ],
)
def test_a_damaged_comparison_is_refused(tmp_path, results, change, message):
    out = tmp_path / "correctness"
    (out / VLLM_NEW.name).mkdir(parents=True)
    doc = change(json.loads((results / VLLM_NEW.name / "comparison.json").read_text()))
    (out / VLLM_NEW.name / "comparison.json").write_text(doc if isinstance(doc, str) else json.dumps(doc))
    with pytest.raises(ValueError, match=message):
        report.correctness_section(out)


def test_main_stops_with_a_message_on_a_damaged_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    (tmp_path / "vllm-short-c1.json").write_text(json.dumps(summary()))
    (tmp_path / "correctness" / VLLM_NEW.name).mkdir(parents=True)
    (tmp_path / "correctness" / VLLM_NEW.name / "comparison.json").write_text("not json")
    with pytest.raises(SystemExit, match="cannot be read"):
        report.main()
    assert not (tmp_path / "summary.md").exists()


def test_load_ignores_the_correctness_directory(tmp_path, monkeypatch, results):
    """Cell summaries are the JSON files at the top of results/ only."""
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    (tmp_path / "vllm-short-c1.json").write_text(json.dumps(summary()))
    (tmp_path / "correctness" / VLLM_NEW.name).mkdir(parents=True)
    (tmp_path / "correctness" / VLLM_NEW.name / "comparison.json").write_text(
        (results / VLLM_NEW.name / "comparison.json").read_text()
    )
    summaries, cold = report.load()
    assert len(summaries) == 1 and cold == []


def summary():
    return {
        "engine": "vllm",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "dtype": "bfloat16",
        "gpu": "L4",
        "bucket": "short",
        "concurrency": 1,
        "prefix_caching": True,
        "output_tokens_per_s": 50.0,
        "max_tokens": 128,
        "commit": "abc1234",
        "timestamp_utc": "2026-09-22T00:00:00Z",
        "ttft_ms": {"p50": 90.0, "p95": 140.0, "p99": 180.0},
        "latency_ms": {"p95": 900.0},
    }
