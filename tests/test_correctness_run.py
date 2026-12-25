"""Slice 22a: the runner that sends every correctness pass of one engine mode (bench/correctness_run.py).

It starts the engine twice, sends the reference passes and the condition passes of both sampling
profiles, and writes one directory of result files per correctness cell. Modal is not involved:
the server is the mock, in this process for the pass tests and as a real child process for the
start and stop tests. Every number here is a test fixture, not a measurement.
"""

import contextlib
import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness_client as client  # noqa: E402
import correctness_run as runner  # noqa: E402
import matrix  # noqa: E402
import mock_server  # noqa: E402

GREEDY = matrix.CorrectnessCell("vllm", "0.35.0", "default", "greedy")
SEEDED = matrix.CorrectnessCell("vllm", "0.35.0", "default", "seeded")
EXACT = matrix.CorrectnessCell("vllm", "0.35.0", "deterministic", "greedy")
CONDITIONS = ["b4-f1", "b16-f1", "b1-f8", "b1-f32", "b1-f8-s1", "b1-f8-s1-g4"]
FILES = sorted(["reference-1", "reference-2", "comparison", "server", *CONDITIONS])


class MockStarts:
    """Stands in for the engine starts: each start is a new mock with its own instance number."""

    def __init__(self, script=None, dies_after_checks=None):
        self.script = mock_server.parse_script(script or {})
        self.dies_after_checks = dies_after_checks
        self.events = []
        self.seen = []

    @contextlib.contextmanager
    def __call__(self, number):
        self.events.append(f"start {number}")
        with mock_server.MockServer(script=self.script, instance=number) as server:
            checks = []

            def check():
                checks.append(1)
                if self.dies_after_checks is not None and len(checks) > self.dies_after_checks:
                    raise runner.EngineError("engine exited with code 1")

            yield runner.Running(url=server.url, ready_s=1.5, details={"command": ["mock", str(number)]}, check=check)
            self.seen.append(server.completions_seen)
        self.events.append(f"stop {number}")


def run(tmp_path, cells, starts=None, **options):
    starts = starts or MockStarts()
    out = tmp_path / "out"
    comparisons = runner.run_mode(cells, start=starts, out_dir=out, model=mock_server.DEFAULT_MODEL, **options)
    return out, comparisons, starts


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# The passes and the files


def test_both_profiles_share_two_starts_and_each_cell_gets_every_file(tmp_path):
    out, comparisons, starts = run(tmp_path, [GREEDY, SEEDED])
    assert starts.events == ["start 1", "stop 1", "start 2", "stop 2"]
    assert sorted(p.name for p in out.iterdir()) == sorted([GREEDY.name, SEEDED.name])
    for cell, comparison in zip((GREEDY, SEEDED), comparisons, strict=True):
        assert sorted(p.stem for p in (out / cell.name).iterdir()) == FILES
        assert read(out / cell.name / "comparison.json") == comparison
        assert comparison["verdict"] == "pass"
        assert [c["condition"]["name"] for c in comparison["conditions"]] == CONDITIONS
        assert comparison["reference"]["engine"] == cell.engine_record()
        assert comparison["reference"]["settings"]["profile"] == cell.profile
        assert comparison["reference"]["settings"]["max_tokens"] == matrix.CORRECTNESS_MAX_TOKENS


def test_only_the_first_request_of_a_process_is_recorded_as_cold(tmp_path):
    out, comparisons, _ = run(tmp_path, [GREEDY, SEEDED])
    for number in (1, 2):
        assert read(out / GREEDY.name / f"reference-{number}.json")["cold"] is not None
        assert read(out / SEEDED.name / f"reference-{number}.json")["cold"] is None
    assert [c["verdict"] for c in comparisons[0]["stability"]["cold"]] == ["match", "match"]
    assert [c["verdict"] for c in comparisons[1]["stability"]["cold"]] == ["not_recorded", "not_recorded"]


def test_the_second_process_gets_the_reference_passes_only(tmp_path):
    _, _, starts = run(tmp_path, [GREEDY, SEEDED])
    assert starts.seen[1] == 2 * matrix.CORRECTNESS_PROMPTS + 1
    assert starts.seen[0] > starts.seen[1]


def test_the_server_file_says_what_ran(tmp_path):
    environment = {"engine_version": "0.35.0", "gpu_name": "fixture"}
    out, _, _ = run(tmp_path, [GREEDY], environment=environment, commit="abc1234")
    server = read(out / GREEDY.name / "server.json")
    assert server["format"] == "correctness-server-v1"
    assert server["cell"] == GREEDY.name
    assert server["engine"] == GREEDY.engine_record()
    assert server["prefix_caching"] is False
    assert server["commit"] == "abc1234"
    assert server["environment"] == environment
    assert server["processes"] == [
        {"number": 1, "ready_s": 1.5, "command": ["mock", "1"]},
        {"number": 2, "ready_s": 1.5, "command": ["mock", "2"]},
    ]


# What the files show when the engine is wrong


def test_a_batch_dependent_engine_fails_the_comparison_and_the_run_still_finishes(tmp_path):
    starts = MockStarts({"batch_fault": {"from_position": 3, "batch_size_above": 4}})
    _, comparisons, _ = run(tmp_path, [GREEDY], starts)
    verdicts = {c["condition"]["name"]: c["verdict"] for c in comparisons[0]["conditions"]}
    assert comparisons[0]["verdict"] == "fail"
    assert [name for name, verdict in verdicts.items() if verdict == "fail"] == ["b16-f1"]
    assert comparisons[0]["stability"]["verdict"] == "pass"


def test_output_that_changes_between_processes_shows_as_a_restart_difference_only(tmp_path):
    """The conditions are compared with the reference pass of their own process."""
    _, comparisons, _ = run(tmp_path, [GREEDY], MockStarts({"restart_fault": {"from_position": 2}}))
    assert comparisons[0]["stability"]["restart"]["verdict"] == "fail"
    assert {c["verdict"] for c in comparisons[0]["conditions"]} == {"pass"}


# When the run must stop


def test_an_engine_that_dies_stops_the_run_and_leaves_no_comparison(tmp_path):
    starts = MockStarts(dies_after_checks=3)
    with pytest.raises(runner.EngineError, match="exited"):
        run(tmp_path, [GREEDY], starts)
    files = {p.stem for p in (tmp_path / "out" / GREEDY.name).iterdir()}
    assert "reference-1" in files
    assert "comparison" not in files, "a directory without comparison.json is incomplete"
    assert starts.events == ["start 1"]


def test_a_reference_pass_with_no_answer_at_all_stops_the_run(tmp_path):
    every = list(range(1, 2 * matrix.CORRECTNESS_PROMPTS))
    starts = MockStarts({"faults": [{"kind": "http_500", "requests": every}]})
    with pytest.raises(runner.EngineError, match="no request of the reference pass"):
        run(tmp_path, [GREEDY], starts)
    assert starts.events == ["start 1"]


def test_some_failed_requests_do_not_stop_the_run_and_are_not_matches(tmp_path):
    _, comparisons, _ = run(tmp_path, [GREEDY], MockStarts({"faults": [{"kind": "http_500", "requests": [3]}]}))
    assert comparisons[0]["verdict"] == "fail"
    assert comparisons[0]["reference"]["summary"]["failed"] == 1


@pytest.mark.parametrize(
    ("cells", "message"),
    [([], "no cells"), ([GREEDY, EXACT], "same engine"), ([GREEDY, GREEDY], "twice")],
)
def test_cells_that_cannot_share_a_server_are_refused_before_any_start(tmp_path, cells, message):
    starts = MockStarts()
    with pytest.raises(ValueError, match=message):
        run(tmp_path, cells, starts)
    assert starts.events == []


def test_another_installed_version_is_refused_before_any_start(tmp_path):
    starts = MockStarts()
    with pytest.raises(ValueError, match=r"0\.20\.2"):
        run(tmp_path, [GREEDY], starts, environment={"engine_version": "0.20.2"})
    assert starts.events == []


def test_results_that_exist_are_never_overwritten(tmp_path):
    (tmp_path / "out" / GREEDY.name).mkdir(parents=True)
    starts = MockStarts()
    with pytest.raises(FileExistsError):
        run(tmp_path, [GREEDY], starts)
    assert starts.events == []


def test_the_passes_are_the_ones_the_estimate_counts():
    assert len(runner.CONDITIONS) == len(matrix.CORRECTNESS_CONDITIONS)
    assert runner.CONDITIONS == client.CONDITIONS + client.NEIGHBOUR_CONDITIONS


# The environment of the server process


def test_each_process_gets_its_own_empty_cache_directories(tmp_path):
    first = runner.server_env("vllm", "default", tmp_path / "1", base={"PATH": "/bin"})
    second = runner.server_env("vllm", "default", tmp_path / "2", base={"PATH": "/bin"})
    assert first["PATH"] == "/bin"
    for name in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"):
        assert first[name] != second[name]
        assert list(Path(first[name]).iterdir()) == []


def test_a_cache_directory_that_has_files_is_refused(tmp_path):
    used = runner.server_env("vllm", "default", tmp_path, base={})
    (Path(used["TRITON_CACHE_DIR"]) / "kernel").write_text("x")
    with pytest.raises(FileExistsError):
        runner.server_env("vllm", "default", tmp_path, base={})


def test_the_mode_sets_its_variable_and_default_mode_never_inherits_it(tmp_path):
    inherited = {"VLLM_BATCH_INVARIANT": "1"}
    exact = runner.server_env("vllm", "deterministic", tmp_path / "1", base={})
    assert exact["VLLM_BATCH_INVARIANT"] == "1"
    assert "VLLM_BATCH_INVARIANT" not in runner.server_env("vllm", "default", tmp_path / "2", base=inherited)


# Starting and stopping a real process


@pytest.fixture
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def mock_command(port):
    return [sys.executable, str(ROOT / "bench" / "mock_server.py"), "--port", str(port)]


def answers(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def test_engine_starts_gives_a_ready_server_and_stops_it(port):
    start = runner.engine_starts("vllm", "deterministic", mock_command(port), port, poll_s=0.05)
    with start(1) as running:
        assert running.url == f"http://127.0.0.1:{port}"
        assert answers(port)
        running.check()
        assert running.ready_s > 0
        assert running.details == {
            "command": mock_command(port),
            "mode_env": {"VLLM_BATCH_INVARIANT": "1"},
            "empty_cache_dirs": ["VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"],
            "server_warmup": "engine default",
        }
    assert not answers(port)


def test_a_server_that_exits_before_it_is_ready_is_an_error(port):
    start = runner.engine_starts("vllm", "default", [sys.executable, "-c", "raise SystemExit(3)"], port, poll_s=0.05)
    with pytest.raises(runner.EngineError, match="code 3"), start(1):
        pass


def test_a_server_that_never_gets_ready_is_stopped_at_the_limit(port):
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    start = runner.engine_starts("vllm", "default", command, port, poll_s=0.05, ready_limit_s=0.3)
    with pytest.raises(runner.EngineError, match="not ready"), start(1):
        pass


def test_check_notices_a_server_that_died(port):
    start = runner.engine_starts("vllm", "default", mock_command(port), port, poll_s=0.05)
    with start(1) as running:
        running.process.kill()
        running.process.wait()
        with pytest.raises(runner.EngineError, match="exited"):
            running.check()


def test_a_port_that_already_answers_is_refused(port):
    """Otherwise the second reference pass could reach the first process and always agree with it."""
    with mock_server.MockServer(port=port):
        start = runner.engine_starts("vllm", "default", mock_command(port), port, poll_s=0.05)
        with pytest.raises(runner.EngineError, match="already"), start(1):
            pass


def test_a_child_that_outlives_its_parent_is_stopped_too(port):
    """Engines run workers in child processes. One left behind would keep the GPU memory."""
    parent = f"import subprocess, sys, time\nsubprocess.Popen({mock_command(port)!r})\ntime.sleep(60)\n"
    start = runner.engine_starts("vllm", "default", [sys.executable, "-c", parent], port, poll_s=0.05)
    with start(1):
        assert answers(port)
    assert not answers(port)


def test_the_whole_run_works_against_real_processes(tmp_path, port):
    start = runner.engine_starts("vllm", "default", mock_command(port), port, poll_s=0.05)
    comparisons = runner.run_mode([GREEDY], start=start, out_dir=tmp_path, model=mock_server.DEFAULT_MODEL)
    assert comparisons[0]["verdict"] == "pass"
    assert not answers(port)
