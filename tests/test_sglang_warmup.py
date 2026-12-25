"""Slice 23b: the cold record of an SGLang correctness run must be the first request of its process.

SGLang (0.5.2 and 1.0.0) answers /v1/models before it has sent itself its warm-up request, so a
runner that only waits for /v1/models can take its cold record second. The runner starts SGLang
correctness servers with --skip-server-warmup, the same flag in both versions, and records that in
server.json. The mock can act like SGLang here: with --self-warmup it sends itself one completion
request when it starts and answers /v1/models only once that request has its number, and with
--skip-server-warmup it does not. Every number here is a test fixture, not a measurement.
"""

import json
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness_run as runner  # noqa: E402
import engine_server  # noqa: E402
import matrix  # noqa: E402
import mock_server  # noqa: E402

SKIP = "--skip-server-warmup"
COLD = {"cold_fault": {"from_position": 5}}
SGLANG_GREEDY = matrix.CorrectnessCell("sglang", "1.0.0", "default", "greedy")
VLLM_GREEDY = matrix.CorrectnessCell("vllm", "0.35.0", "default", "greedy")


@pytest.fixture
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def mock_command(port, *extra, script=None):
    command = [sys.executable, str(ROOT / "bench" / "mock_server.py"), "--port", str(port), *extra]
    return command + (["--script", str(script)] if script else [])


def script_file(tmp_path, raw):
    path = tmp_path / "script.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def models(url):
    with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as response:
        return response.status


def cold_verdicts(comparison):
    return [c["verdict"] for c in comparison["stability"]["cold"]]


# The command


@pytest.mark.parametrize("mode", matrix.MODES)
def test_the_sglang_correctness_command_skips_the_warm_up(mode):
    plain = engine_server.server_command("sglang", prefix_caching=False, mode=mode)
    assert engine_server.correctness_command("sglang", mode) == [*plain, SKIP]


@pytest.mark.parametrize("mode", matrix.MODES)
def test_the_vllm_correctness_command_is_the_server_command(mode):
    assert engine_server.correctness_command("vllm", mode) == engine_server.server_command("vllm", False, mode)


def test_the_performance_commands_keep_the_warm_up():
    for engine in ("vllm", "sglang"):
        for caching in (True, False):
            assert SKIP not in engine_server.server_command(engine, prefix_caching=caching)


def test_the_warm_up_choice_is_written_down_for_each_engine():
    assert engine_server.server_warmup("sglang") == "skipped with --skip-server-warmup"
    assert engine_server.server_warmup("vllm") == "engine default"
    with pytest.raises(ValueError):
        engine_server.server_warmup("tgi")


def test_the_correctness_app_starts_its_servers_with_the_correctness_command():
    source = (ROOT / "bench" / "modal_correctness.py").read_text(encoding="utf-8")
    assert "engine_server.server_command(" not in source
    assert source.count("engine_server.correctness_command(") == 2  # the GPU run and the image check


# The mock acting like SGLang


def test_a_mock_that_warms_itself_up_has_served_a_request_before_models_answers():
    with mock_server.MockServer(self_warmup=True) as server:
        assert models(server.url) == 200
        assert server.completions_seen == 1
        assert server.wait_for_warmup(timeout=5)
        assert server.completions_seen == 1


def test_a_mock_told_to_skip_its_warm_up_serves_nothing_of_its_own():
    with mock_server.MockServer(self_warmup=True, skip_warmup=True) as server:
        assert models(server.url) == 200
        assert server.wait_for_warmup(timeout=5)
        assert server.completions_seen == 0


def test_a_plain_mock_sends_no_warm_up():
    with mock_server.MockServer() as server:
        assert models(server.url) == 200
        assert server.completions_seen == 0


def ask(url):
    body = json.dumps({"model": mock_server.DEFAULT_MODEL, "prompt": "a b c", "max_tokens": 12, "temperature": 0})
    request = urllib.request.Request(
        f"{url}/v1/completions", data=body.encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())["choices"][0]["text"]


def test_the_warm_up_takes_the_cold_fault_of_the_process():
    with mock_server.MockServer() as clean:
        expected = ask(clean.url)
    cold = mock_server.parse_script(COLD)
    with mock_server.MockServer(script=cold, self_warmup=True) as warmed:
        assert warmed.wait_for_warmup(timeout=5)
        assert ask(warmed.url) == expected
    with mock_server.MockServer(script=cold, self_warmup=True, skip_warmup=True) as skipped:
        assert skipped.wait_for_warmup(timeout=5)
        assert ask(skipped.url) != expected


# The runner


def test_an_sglang_command_without_the_flag_is_refused_before_anything_starts(port):
    with pytest.raises(ValueError, match="--skip-server-warmup"):
        runner.engine_starts("sglang", "default", mock_command(port, "--self-warmup"), port, poll_s=0.05)


def test_the_choice_is_in_the_details_of_each_process(port):
    start = runner.engine_starts("sglang", "default", mock_command(port, "--self-warmup", SKIP), port, poll_s=0.05)
    with start(1) as running:
        assert running.details["server_warmup"] == "skipped with --skip-server-warmup"
    start = runner.engine_starts("vllm", "default", mock_command(port), port, poll_s=0.05)
    with start(1) as running:
        assert running.details["server_warmup"] == "engine default"


def test_a_warm_up_left_on_hides_a_cold_fault(tmp_path, port):
    """The problem: a server that warms itself up takes the first request, so the cold record is clean."""
    script = script_file(tmp_path, COLD)
    start = runner.engine_starts(
        "vllm", "default", mock_command(port, "--self-warmup", script=script), port, poll_s=0.05
    )
    comparisons = runner.run_mode([VLLM_GREEDY], start=start, out_dir=tmp_path / "out", model=mock_server.DEFAULT_MODEL)
    assert cold_verdicts(comparisons[0]) == ["match", "match"]


def test_with_the_warm_up_skipped_the_cold_record_is_the_first_request(tmp_path, port):
    script = script_file(tmp_path, COLD)
    command = mock_command(port, "--self-warmup", SKIP, script=script)
    start = runner.engine_starts("sglang", "default", command, port, poll_s=0.05)
    out = tmp_path / "out"
    comparisons = runner.run_mode([SGLANG_GREEDY], start=start, out_dir=out, model=mock_server.DEFAULT_MODEL)
    assert cold_verdicts(comparisons[0]) == ["mismatch", "mismatch"]
    assert [c["first_position"] for c in comparisons[0]["stability"]["cold"]] == [5, 5]
    server = json.loads((out / SGLANG_GREEDY.name / "server.json").read_text(encoding="utf-8"))
    assert [p["server_warmup"] for p in server["processes"]] == ["skipped with --skip-server-warmup"] * 2
    assert all(SKIP in p["command"] for p in server["processes"])


def test_a_clean_sglang_like_server_passes_with_the_warm_up_skipped(tmp_path, port):
    start = runner.engine_starts("sglang", "default", mock_command(port, "--self-warmup", SKIP), port, poll_s=0.05)
    comparisons = runner.run_mode(
        [SGLANG_GREEDY], start=start, out_dir=tmp_path / "out", model=mock_server.DEFAULT_MODEL
    )
    assert comparisons[0]["verdict"] == "pass"
    assert cold_verdicts(comparisons[0]) == ["match", "match"]


# The image check


def test_the_image_check_builds_the_sglang_commands_with_the_flag(tmp_path):
    import shutil

    mc = pytest.importorskip("modal_correctness")
    copy = tmp_path / "inference-bench"
    for name in mc.IMAGE_FILES:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, copy / name)
    report = mc.image_check(
        "sglang", "1.0.0", root=copy, installed=lambda name: "1.0.0", try_import=lambda name: (0, "")
    )
    assert report["ok"], report
    assert report["correctness_flags"]
