"""The real Go load generator (cmd/loadgen) against the scripted mock server.

The end to end tests need a built load generator:

- When the environment variable LOADGEN_BIN is set, they use that binary, and a missing binary is
  a failure. The CI workflow loadgen-mock builds the binary first and sets it, so in CI these tests
  can never be skipped by accident.
- Otherwise they try `go build`, and skip when Go cannot build here. The autopilot's cloud run is
  such a place: go.mod asks for a newer Go than it has, and the toolchain download is refused.

The last tests in this file only read the Makefile and the CI workflow, so they run everywhere.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import metrics  # noqa: E402
import mock_server  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "loadgen-mock.yml"
ALLOWED_ACTIONS = {"actions/checkout", "actions/setup-go", "actions/setup-python"}

REQUESTS = 8
WARMUP = 2
MAX_TOKENS = 16


@pytest.fixture(scope="module")
def loadgen(tmp_path_factory):
    """Path to a load generator binary: LOADGEN_BIN if set, else a fresh `go build`, else skip."""
    named = os.environ.get("LOADGEN_BIN")
    if named:
        path = Path(named).resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            pytest.fail(f"LOADGEN_BIN is set to {named}, which is not an executable file")
        return path
    go = shutil.which("go")
    if go is None:
        pytest.skip("go is not installed, and LOADGEN_BIN is not set")
    out = tmp_path_factory.mktemp("loadgen") / "loadgen"
    try:
        proc = subprocess.run(
            [go, "build", "-o", str(out), "./cmd/loadgen"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("go build took longer than 300 seconds")
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        pytest.skip(f"go cannot build the load generator here: {lines[-1] if lines else 'no output'}")
    return out


def run_loadgen(binary, server, out_dir, concurrency=1, max_tokens=MAX_TOKENS, extra=()):
    """Run one cell against the mock. Returns the finished process."""
    args = [
        str(binary),
        "-base-url",
        server.url,
        "-model",
        mock_server.DEFAULT_MODEL,
        "-engine",
        "mock",
        "-bucket",
        "short",
        "-concurrency",
        str(concurrency),
        "-requests",
        str(REQUESTS),
        "-warmup",
        str(WARMUP),
        "-max-tokens",
        str(max_tokens),
        "-out",
        str(out_dir),
        "-timeout",
        "30s",
        *extra,
    ]
    return subprocess.run(args, capture_output=True, text=True, timeout=120)


def read_outputs(out_dir, stem):
    summary = json.loads((out_dir / f"{stem}.json").read_text())
    records = [json.loads(line) for line in (out_dir / f"{stem}.jsonl").read_text().splitlines()]
    return summary, records


@pytest.mark.parametrize("concurrency", [1, 4])
def test_clean_run_against_the_mock(loadgen, tmp_path, concurrency):
    with mock_server.MockServer() as server:
        proc = run_loadgen(loadgen, server, tmp_path, concurrency=concurrency)
        seen = server.completions_seen
    assert proc.returncode == 0, proc.stderr
    summary, records = read_outputs(tmp_path, f"mock-short-c{concurrency}")

    # The summary printed on stdout is the one written to the file.
    assert json.loads(proc.stdout) == summary
    assert summary["engine"] == "mock"
    assert summary["model"] == mock_server.DEFAULT_MODEL
    assert summary["bucket"] == "short"
    assert summary["concurrency"] == concurrency
    assert summary["prefix_caching"] is True
    assert summary["requests"] == REQUESTS
    assert summary["errors"] == 0
    assert summary["max_tokens"] == MAX_TOKENS
    # The mock never stops early, like an engine run with ignore_eos.
    assert summary["output_tokens"] == REQUESTS * MAX_TOKENS
    assert summary["ttft_ms"]["count"] == REQUESTS
    assert summary["latency_ms"]["count"] == REQUESTS
    assert summary["wall_seconds"] > 0
    # Warmup requests reach the server but are left out of the records.
    assert seen == WARMUP + REQUESTS

    assert sorted(r["index"] for r in records) == list(range(REQUESTS))
    for r in records:
        assert "error" not in r
        assert r["completion_tokens"] == MAX_TOKENS
        assert r["prompt_tokens"] > 0
        assert 0 <= r["ttft_ms"] <= r["latency_ms"]
    mean_prompt = sum(r["prompt_tokens"] for r in records) / REQUESTS
    assert summary["mean_prompt_tokens"] == pytest.approx(mean_prompt)
    # bench/metrics.py computes the same percentiles from the records as the Go code did, exactly.
    for key in ("ttft_ms", "latency_ms"):
        for p in metrics.PERCENTILES:
            assert metrics.percentile([r[key] for r in records], p) == summary[key][f"p{p}"]


def test_prefix_caching_off_is_written_with_its_own_name(loadgen, tmp_path):
    with mock_server.MockServer() as server:
        proc = run_loadgen(loadgen, server, tmp_path, extra=["-prefix-caching=false"])
    assert proc.returncode == 0, proc.stderr
    summary, _ = read_outputs(tmp_path, "mock-short-c1-nocache")
    assert summary["prefix_caching"] is False
    assert not (tmp_path / "mock-short-c1.json").exists()


# What the Go client says for each fault, read from internal/openai/stream.go. A cut stream ends
# in a read error or in a missing usage frame, depending on where the cut falls, so only the fact
# of an error is checked for it.
FAULT_MESSAGES = {
    "http_500": "http 500",
    "no_usage": "no completion_tokens",
    "empty_stream": "no text",
    "cut_stream": "",
}


@pytest.mark.parametrize("kind", sorted(FAULT_MESSAGES))
def test_a_scripted_fault_is_one_error_and_exit_code_3(loadgen, tmp_path, kind):
    # One request in flight, so the server numbers requests in the order the client sends them.
    # Number WARMUP + 3 is the measured request with index 2.
    script = mock_server.parse_script({"faults": [{"kind": kind, "requests": [WARMUP + 3]}]})
    with mock_server.MockServer(script=script) as server:
        proc = run_loadgen(loadgen, server, tmp_path)
    assert proc.returncode == 3, proc.stderr
    summary, records = read_outputs(tmp_path, "mock-short-c1")
    assert summary["requests"] == REQUESTS
    assert summary["errors"] == 1
    assert summary["output_tokens"] == (REQUESTS - 1) * MAX_TOKENS
    assert summary["ttft_ms"]["count"] == REQUESTS - 1
    failed = [r for r in records if r.get("error")]
    assert [r["index"] for r in failed] == [2]
    assert FAULT_MESSAGES[kind] in failed[0]["error"]


def test_scripted_delays_show_in_the_measured_times(loadgen, tmp_path):
    # Lower bounds only, so a slow machine cannot make this fail.
    ttft_ms, per_token_ms, max_tokens = 40, 3, 8
    script = mock_server.parse_script({"ttft_ms": ttft_ms, "per_token_ms": per_token_ms})
    with mock_server.MockServer(script=script) as server:
        proc = run_loadgen(loadgen, server, tmp_path, max_tokens=max_tokens)
    assert proc.returncode == 0, proc.stderr
    summary, _ = read_outputs(tmp_path, "mock-short-c1")
    assert summary["ttft_ms"]["min"] >= ttft_ms
    assert summary["latency_ms"]["min"] >= ttft_ms + (max_tokens - 1) * per_token_ms


def test_a_missing_loadgen_bin_is_a_failure_not_a_skip(tmp_path):
    # Runs this file's fixture in a child pytest with LOADGEN_BIN pointing at nothing.
    env = {**os.environ, "LOADGEN_BIN": str(tmp_path / "missing")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{Path(__file__)}::test_prefix_caching_off_is_written_with_its_own_name",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "LOADGEN_BIN is set" in proc.stdout
    assert "skipped" not in proc.stdout


# The Makefile and the CI workflow. These run everywhere.


def test_make_mock_starts_the_mock_server():
    if shutil.which("make") is None:
        pytest.skip("make is not installed")
    proc = subprocess.run(["make", "-n", "mock"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "bench/mock_server.py" in proc.stdout
    proc = subprocess.run(
        ["make", "-n", "mock", "MOCK_ARGS=--script s.json"], cwd=ROOT, capture_output=True, text=True, timeout=30
    )
    assert "bench/mock_server.py --script s.json" in proc.stdout


def workflow_text():
    assert WORKFLOW.is_file(), f"{WORKFLOW.relative_to(ROOT)} is missing"
    return WORKFLOW.read_text()


def test_workflow_runs_on_push_only():
    text = workflow_text()
    assert re.search(r"^on:\s*\[push\]\s*$", text, re.MULTILINE), "the trigger must be exactly: on: [push]"
    for trigger in ("pull_request", "schedule", "workflow_dispatch", "workflow_run", "repository_dispatch"):
        assert trigger not in text, f"{trigger} is not allowed"


def test_workflow_uses_only_the_allowed_actions():
    uses = re.findall(r"^\s*(?:-\s*)?uses:\s*([^\s@]+)@\S+\s*$", workflow_text(), re.MULTILINE)
    assert uses, "no actions found"
    assert set(uses) <= ALLOWED_ACTIONS, set(uses) - ALLOWED_ACTIONS
    assert {"actions/checkout", "actions/setup-go", "actions/setup-python"} <= set(uses)


def test_workflow_has_a_time_limit_read_only_rights_and_no_secrets():
    text = workflow_text()
    assert re.search(r"^\s+timeout-minutes:\s*\d+\s*$", text, re.MULTILINE)
    assert re.search(r"^permissions:\s*\n\s+contents:\s*read\s*$", text, re.MULTILINE)
    assert "secrets." not in text
    assert "set -x" not in text
    assert not re.search(r"\b(printenv|env\s*$)", text, re.MULTILINE)


def test_workflow_builds_the_binary_and_requires_it_in_this_test():
    text = workflow_text()
    assert "go build -o build/loadgen ./cmd/loadgen" in text
    assert "LOADGEN_BIN: build/loadgen" in text
    assert "tests/test_loadgen_mock.py" in text
