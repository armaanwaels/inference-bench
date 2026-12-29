"""Slice 27a: the cold and warm runner for vLLM issue 40896 (bench/cold_warm.py).

One arm is one fresh server that gets the whole prompt set twice. The server is the mock, whose
cold fault stands in for the issue. The mock has no prefix cache, so the cache counters are given
by hand here. Every number is a test fixture, not a measurement.
"""

import contextlib
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import cold_warm  # noqa: E402
import correctness_run as runner  # noqa: E402
import matrix  # noqa: E402
import mock_server  # noqa: E402

VERSION = matrix.CURRENT_RELEASES["vllm"]
ARMS = {arm.name: arm for arm in cold_warm.ARMS}
FILES = ["cache.json", "comparison.json", "first.json", "second.json", "server.json"]


class MockStart:
    """One engine start: a new mock. dies_after counts the calls of check that still succeed."""

    def __init__(self, script=None, dies_after=None):
        self.script = mock_server.parse_script(script or {})
        self.dies_after = dies_after
        self.numbers = []
        self.seen = None

    @contextlib.contextmanager
    def __call__(self, number):
        self.numbers.append(number)
        with mock_server.MockServer(script=self.script, instance=number) as server:
            checks = []

            def check():
                checks.append(1)
                if self.dies_after is not None and len(checks) > self.dies_after:
                    raise runner.EngineError("engine exited with code 1")

            yield runner.Running(url=server.url, ready_s=1.5, details={"command": ["mock"]}, check=check)
            self.seen = server.completions_seen


def counts(*hits):
    """A stand-in for read_counters that gives these hit counts one after another."""
    left = [None if h is None else {"hits": float(h), "queries": 5000.0} for h in hits]
    return lambda url: left.pop(0)


def run(tmp_path, arm="cache-on", start=None, hits=(0, 64, 640), **options):
    start = start or MockStart()
    out = tmp_path / "out"
    options.setdefault("settle_s", 0)
    result = cold_warm.run_arm(
        ARMS[arm], VERSION, start=start, out_dir=out, model=mock_server.DEFAULT_MODEL, counters=counts(*hits), **options
    )
    return out / cold_warm.cell_name(ARMS[arm], VERSION), result, start


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# The arms


def test_the_arms_are_cache_on_cache_off_and_batch_invariant_with_the_cache_on():
    assert [(a.name, a.mode, a.prefix_caching) for a in cold_warm.ARMS] == [
        ("cache-on", "default", True),
        ("cache-off", "default", False),
        ("batch-invariant", "deterministic", True),
    ]


@pytest.mark.parametrize("arm", cold_warm.ARMS, ids=lambda a: a.name)
def test_each_command_names_its_cache_setting_exactly_once(arm):
    """Named even when it is the default, so a change of the default cannot change an arm."""
    flags = [part for part in cold_warm.arm_command(arm) if "prefix-caching" in part]
    assert flags == ["--enable-prefix-caching" if arm.prefix_caching else "--no-enable-prefix-caching"]


# The passes and the files


def test_one_server_gets_the_prompt_set_twice_and_nothing_else(tmp_path):
    out, result, start = run(tmp_path)
    assert start.numbers == [1]
    assert start.seen == 28  # 14 prompts, twice: no extra cold request, which would warm the cache
    assert sorted(p.name for p in out.iterdir()) == FILES
    assert read(out / "cache.json") == result
    assert read(out / "first.json")["engine"] == {"name": "vllm", "version": VERSION, "mode": "default"}


def test_equal_passes_are_exact(tmp_path):
    _, result, _ = run(tmp_path)
    assert result["cold_equals_warm"] == "exact"
    assert result["counts"]["match"] == 14
    assert result["largest_logprob_gap"] == 0.0


def test_a_different_cold_request_is_found_with_its_prompt_and_position(tmp_path):
    out, result, _ = run(tmp_path, start=MockStart({"cold_fault": {"from_position": 5}}))
    assert result["cold_equals_warm"] == "tokens differ"
    assert result["mismatched_prompts"] == ["short-01"]
    restart = read(out / "comparison.json")["stability"]["restart"]
    assert (restart["counts"]["mismatch"], restart["first_position"]) == (1, 5)


def test_equal_tokens_with_another_logprob_are_not_exact(tmp_path, monkeypatch):
    """The thread of 40896 reports this case most: a check of tokens alone would call it a pass."""
    calls = []
    real = mock_server.token_logprob

    def drift(prompt, seed, position, token):
        calls.append(1)
        # 14 prompts of 64 tokens in the first pass, so later calls belong to the second one.
        return real(prompt, seed, position, token) - (0.25 if len(calls) > 14 * 64 else 0.0)

    monkeypatch.setattr(mock_server, "token_logprob", drift)
    out, result, _ = run(tmp_path)
    assert result["cold_equals_warm"] == "logprobs differ"
    assert result["largest_logprob_gap"] == pytest.approx(0.25)
    assert read(out / "comparison.json")["verdict"] == "pass"


def test_a_failed_request_leaves_the_question_open(tmp_path):
    out, result, _ = run(tmp_path, start=MockStart({"faults": [{"kind": "http_500", "requests": [20]}]}))
    assert result["cold_equals_warm"] == "unknown"
    assert result["counts"]["failed"] == 1
    assert (out / "comparison.json").exists()


def test_a_mismatch_counts_even_when_another_request_failed(tmp_path):
    script = {"cold_fault": {"from_position": 5}, "faults": [{"kind": "http_500", "requests": [20]}]}
    _, result, _ = run(tmp_path, start=MockStart(script))
    assert result["cold_equals_warm"] == "tokens differ"


# Did the cache do what the arm says


@pytest.mark.parametrize(
    ("arm", "hits", "wanted"),
    [
        ("cache-on", (0, 64, 640), True),
        ("batch-invariant", (0, 0, 640), True),
        ("cache-on", (0, 64, 64), False),  # the second pass never read the cache: the arm shows nothing
        ("cache-off", (0, 0, 0), True),
        ("cache-off", (0, 0, 64), False),
        ("cache-off", (0, 64, 64), False),
        ("cache-on", (0, None, 640), None),
        ("cache-off", (None, None, None), None),
        ("cache-on", (0, 640, 64), None),  # a counter that went down belongs to another process
    ],
)
def test_the_counter_says_whether_the_arm_holds(tmp_path, arm, hits, wanted):
    _, result, _ = run(tmp_path, arm=arm, hits=hits)
    assert result["cache_as_intended"] is wanted


def test_a_cache_that_was_used_before_the_first_pass_is_not_a_fresh_server(tmp_path):
    _, result, _ = run(tmp_path, hits=(10, 64, 640))
    assert result["cache_as_intended"] is False


def test_the_hits_of_each_pass_are_recorded(tmp_path):
    _, result, _ = run(tmp_path, hits=(0, 64, 640))
    assert result["hit_tokens"] == {"before": 0.0, "first": 64.0, "second": 576.0}
    assert result["counters"][2] == {"hits": 640.0, "queries": 5000.0}


def test_the_counter_is_read_after_a_pause(tmp_path, monkeypatch):
    """vLLM answers the request before it updates the counters."""
    pauses = []
    monkeypatch.setattr(cold_warm.time, "sleep", pauses.append)
    run(tmp_path, settle_s=2.0)
    assert pauses.count(2.0) == 2


METRICS = """# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 128.0
vllm:prefix_cache_hits_total{engine="1",model_name="m"} 1.5e+02
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 900.0
vllm:prefix_cache_hits_created{engine="0",model_name="m"} 1.7e+09
vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 7.0
"""


def test_the_counters_add_up_over_engines_and_skip_other_names():
    assert cold_warm.parse_counters(METRICS) == {"hits": 278.0, "queries": 900.0}


@pytest.mark.parametrize("text", ["", "vllm:prefix_cache_hits_total 3.0\n", METRICS.replace(" 128.0", " many")])
def test_metrics_without_both_counters_are_unknown_and_never_zero(text):
    assert cold_warm.parse_counters(text) is None


@pytest.fixture
def metrics_server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200 if self.path == "/metrics" else 404)
            self.end_headers()
            self.wfile.write(METRICS.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_read_counters_reads_the_metrics_page(metrics_server):
    assert cold_warm.read_counters(metrics_server) == {"hits": 278.0, "queries": 900.0}


def test_a_server_without_metrics_gives_none():
    with mock_server.MockServer() as server:
        assert cold_warm.read_counters(server.url) is None


# What stops an arm


def test_an_engine_that_dies_stops_the_arm_and_leaves_no_comparison(tmp_path):
    with pytest.raises(runner.EngineError):
        run(tmp_path, start=MockStart(dies_after=1))
    out = tmp_path / "out" / cold_warm.cell_name(ARMS["cache-on"], VERSION)
    assert not (out / "comparison.json").exists()


def test_a_first_pass_with_no_answer_stops_the_arm(tmp_path):
    script = {"faults": [{"kind": "http_500", "requests": list(range(1, 29))}]}
    start = MockStart(script)
    with pytest.raises(runner.EngineError, match="no request"):
        run(tmp_path, start=start)


def test_results_that_exist_are_never_overwritten(tmp_path):
    run(tmp_path)
    start = MockStart()
    with pytest.raises(FileExistsError):
        run(tmp_path, start=start)
    assert start.numbers == []


def test_another_installed_version_is_refused_before_the_start(tmp_path):
    start = MockStart()
    with pytest.raises(ValueError, match="0.20.2 is installed"):
        run(tmp_path, start=start, environment={"engine_version": "0.20.2"})
    assert start.numbers == []


def test_the_server_file_says_what_ran(tmp_path):
    out, _, _ = run(tmp_path, arm="batch-invariant", commit="abc1234", environment={"engine_version": VERSION})
    server = read(out / "server.json")
    assert server["prefix_caching"] is True
    assert server["arm"] == "batch-invariant"
    assert server["engine"] == {"name": "vllm", "version": VERSION, "mode": "deterministic"}
    assert server["commit"] == "abc1234"
    assert server["process"] == {"ready_s": 1.5, "command": ["mock"]}


def test_an_arm_runs_against_a_real_process(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [sys.executable, str(ROOT / "bench" / "mock_server.py"), "--port", str(port)]
    start = runner.engine_starts("vllm", "default", command, port, poll_s=0.05)
    result = cold_warm.run_arm(
        ARMS["cache-off"], VERSION, start=start, out_dir=tmp_path, model=mock_server.DEFAULT_MODEL, settle_s=0
    )
    assert result["cold_equals_warm"] == "exact"
    assert result["cache_as_intended"] is None  # the mock has no metrics
