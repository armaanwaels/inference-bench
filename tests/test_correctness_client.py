"""Slice 16: the correctness client, reference pass.

The reference pass sends every prompt of a pinned prompt set alone (one prompt per request, one
request in flight) and records, for each prompt, the output tokens, their hash, the text and its
hash, and the logprob of each chosen token as the engine returns it. A request that fails is
recorded as a failure with no hash, so a later comparison can never count it as a match.

Every test runs against the mock server on 127.0.0.1 with an ephemeral port. The expected
outputs come from the mock's pure token function, not from any engine.
"""

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness  # noqa: E402
import correctness_client as client  # noqa: E402
import mock_server  # noqa: E402

PROMPTS = correctness.load_prompt_set("correctness_v1")
SETTINGS = client.Settings(model=mock_server.DEFAULT_MODEL, max_tokens=8, seed=7)


def expected_tokens(prompt, settings=SETTINGS):
    return mock_server.generate_tokens(prompt, settings.seed, settings.max_tokens)


def idle(server, timeout=5.0):
    """A `between` hook: wait until the mock has no request in flight (see the Dec 8 edit)."""

    def wait():
        deadline = time.monotonic() + timeout
        while server.in_flight != 0:
            if time.monotonic() > deadline:
                raise AssertionError("the mock still has a request in flight")
            time.sleep(0.002)

    return wait


def run_pass(script=None, prompts=PROMPTS, settings=SETTINGS):
    with mock_server.MockServer(script=script) as server:
        return client.reference_pass(server.url, prompts, settings, between=idle(server))


# The request


def test_request_body_is_one_prompt_greedy_seeded_with_logprobs_and_no_stream():
    body = client.request_body("Hello", SETTINGS)
    assert body == {
        "model": mock_server.DEFAULT_MODEL,
        "prompt": "Hello",
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 7,
        "logprobs": 1,
        "stream": False,
    }


def test_settings_refuse_values_that_cannot_be_compared():
    with pytest.raises(ValueError):
        client.Settings(model="m", max_tokens=0)
    with pytest.raises(ValueError):
        client.Settings(model="m", max_tokens=8, temperature=-1.0)
    with pytest.raises(ValueError):
        client.Settings(model="", max_tokens=8)


# The reference pass against a clean mock


def test_every_prompt_has_one_record_in_order():
    records = run_pass()
    assert [r["id"] for r in records] == [p.id for p in PROMPTS]
    assert [r["bucket"] for r in records] == [p.bucket for p in PROMPTS]
    assert all(r["status"] == "ok" for r in records)


def test_records_hold_tokens_hashes_text_and_logprobs_from_the_engine():
    records = run_pass()
    for prompt, record in zip(PROMPTS, records, strict=True):
        tokens = expected_tokens(prompt.prompt)
        assert record["tokens"] == tokens
        assert record["token_count"] == len(tokens)
        assert record["token_hash"] == correctness.hash_tokens(tokens)
        assert record["text"] == "".join(tokens)
        assert record["text_hash"] == correctness.hash_text("".join(tokens))
        assert record["logprobs"] == [
            mock_server.token_logprob(prompt.prompt, SETTINGS.seed, n, t) for n, t in enumerate(tokens)
        ]
        assert record["finish_reason"] == "length"
        assert record["error"] is None


def test_records_hold_the_prompt_token_count_the_engine_reports():
    # The Dec 10 plan edit: the long prompts were sized in words, so the engine's own count is kept.
    records = run_pass()
    for prompt, record in zip(PROMPTS, records, strict=True):
        assert record["prompt_tokens"] == mock_server.count_prompt_tokens(prompt.prompt)


def test_a_response_without_usage_is_still_ok_with_a_null_prompt_token_count():
    script = mock_server.parse_script({"faults": [{"kind": "no_usage", "requests": [1]}]})
    records = run_pass(script=script, prompts=PROMPTS[:1])
    assert records[0]["status"] == "ok"
    assert records[0]["prompt_tokens"] is None


def test_the_pass_is_one_request_in_flight_so_an_in_flight_fault_never_fires():
    # Output changes from position 0 when two or more requests are in flight. One at a time,
    # it must never change.
    script = mock_server.parse_script({"batch_fault": {"from_position": 0, "in_flight_above": 1}})
    records = run_pass(script=script)
    assert [r["token_hash"] for r in records] == [correctness.hash_tokens(expected_tokens(p.prompt)) for p in PROMPTS]


def test_the_seed_reaches_the_engine():
    other = client.Settings(model=mock_server.DEFAULT_MODEL, max_tokens=8, seed=8)
    a = run_pass(prompts=PROMPTS[:2])
    b = run_pass(prompts=PROMPTS[:2], settings=other)
    assert [r["token_hash"] for r in a] != [r["token_hash"] for r in b]


# Failures are failures, never matches


def test_an_http_500_is_a_failed_record_with_no_hash():
    script = mock_server.parse_script({"faults": [{"kind": "http_500", "requests": [3]}]})
    records = run_pass(script=script)
    failed = records[2]
    assert failed["id"] == PROMPTS[2].id
    assert failed["status"] == "failed"
    assert "500" in failed["error"]
    for key in (
        "tokens",
        "token_hash",
        "text",
        "text_hash",
        "logprobs",
        "token_count",
        "finish_reason",
        "prompt_tokens",
    ):
        assert failed[key] is None
    assert all(r["status"] == "ok" for n, r in enumerate(records) if n != 2)


def test_a_cut_body_is_a_failed_record():
    script = mock_server.parse_script({"faults": [{"kind": "cut_stream", "requests": [1]}]})
    records = run_pass(script=script, prompts=PROMPTS[:2])
    assert records[0]["status"] == "failed"
    assert records[0]["token_hash"] is None
    assert records[1]["status"] == "ok"


def test_no_server_is_a_failed_record_for_every_prompt():
    with mock_server.MockServer() as server:
        url = server.url
    records = client.reference_pass(url, PROMPTS[:2], SETTINGS, timeout=2)
    assert [r["status"] for r in records] == ["failed", "failed"]
    assert all(r["token_hash"] is None for r in records)


@pytest.mark.parametrize(
    "response, reason",
    [
        ({}, "choices"),
        ({"choices": []}, "one choice"),
        ({"choices": [{"text": "a", "logprobs": None}, {"text": "b", "logprobs": None}]}, "one choice"),
        ({"choices": [{"text": " a", "logprobs": None, "finish_reason": "length"}]}, "logprobs"),
        (
            {"choices": [{"text": " a", "logprobs": {"tokens": [" a"], "token_logprobs": []}, "finish_reason": "x"}]},
            "token_logprobs",
        ),
        (
            {"choices": [{"text": " a", "logprobs": {"tokens": [1], "token_logprobs": [-0.1]}, "finish_reason": "x"}]},
            "tokens",
        ),
        (
            {"choices": [{"text": 5, "logprobs": {"tokens": [" a"], "token_logprobs": [-0.1]}, "finish_reason": "x"}]},
            "text",
        ),
        (
            {
                "choices": [
                    {"text": " a", "logprobs": {"tokens": [" a"], "token_logprobs": ["x"]}, "finish_reason": "x"}
                ]
            },
            "token_logprobs",
        ),
    ],
)
def test_a_response_in_the_wrong_shape_is_a_failed_record(response, reason):
    record = client.record_from_response(PROMPTS[0], response)
    assert record["status"] == "failed"
    assert reason in record["error"]
    assert record["token_hash"] is None


def test_a_missing_logprob_from_the_engine_is_kept_as_null():
    response = {
        "choices": [
            {
                "text": " a b",
                "logprobs": {"tokens": [" a", " b"], "token_logprobs": [None, -0.5]},
                "finish_reason": "stop",
            }
        ]
    }
    record = client.record_from_response(PROMPTS[0], response)
    assert record["status"] == "ok"
    assert record["logprobs"] == [None, -0.5]
    assert record["token_hash"] == correctness.hash_tokens([" a", " b"])


# The result file


def test_result_document_names_its_format_prompts_settings_engine_and_counts():
    script = mock_server.parse_script({"faults": [{"kind": "http_500", "requests": [1]}]})
    records = run_pass(script=script)
    engine = {"name": "mock", "version": "test", "mode": "default"}
    doc = client.result_document(records, "correctness_v1", SETTINGS, engine)
    assert doc["format"] == client.FORMAT
    assert doc["pass"] == "reference"
    assert doc["condition"] == {"batch_size": 1, "in_flight": 1}
    assert doc["prompt_set"] == correctness.prompt_set_record("correctness_v1")
    assert doc["settings"] == {
        "model": mock_server.DEFAULT_MODEL,
        "max_tokens": 8,
        "profile": "greedy",
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 7,
    }
    assert doc["engine"] == engine
    assert doc["expectation"] == {"mismatch": "fail", "reason": "greedy output must not change"}
    assert doc["summary"] == {"prompts": len(PROMPTS), "ok": len(PROMPTS) - 1, "failed": 1}
    assert doc["records"] == records
    json.dumps(doc)  # the whole document is plain JSON


def test_result_document_refuses_records_that_do_not_cover_the_prompt_set():
    records = run_pass(prompts=PROMPTS[:3])
    with pytest.raises(ValueError, match="prompt set"):
        client.result_document(records, "correctness_v1", SETTINGS, {})


# The command


def test_command_writes_the_result_file_and_exits_zero_when_every_request_succeeded(tmp_path):
    out = tmp_path / "ref.json"
    with mock_server.MockServer() as server:
        code = client.main(
            ["reference", "--url", server.url, "--model", mock_server.DEFAULT_MODEL, "--max-tokens", "8",
             "--seed", "7", "--engine", "mock", "--engine-version", "test", "--mode", "default", "--out", str(out)]
        )  # fmt: skip
    assert code == 0
    doc = json.loads(out.read_text())
    assert doc["summary"] == {"prompts": len(PROMPTS), "ok": len(PROMPTS), "failed": 0}
    assert doc["engine"] == {"name": "mock", "version": "test", "mode": "default"}
    assert doc["records"][0]["token_hash"] == correctness.hash_tokens(expected_tokens(PROMPTS[0].prompt))


def test_command_still_writes_the_file_and_exits_one_when_a_request_failed(tmp_path):
    out = tmp_path / "ref.json"
    script = mock_server.parse_script({"faults": [{"kind": "http_500", "requests": [2]}]})
    with mock_server.MockServer(script=script) as server:
        code = client.main(
            ["reference", "--url", server.url, "--model", mock_server.DEFAULT_MODEL, "--max-tokens", "8",
             "--engine", "mock", "--out", str(out)]
        )  # fmt: skip
    assert code == 1
    doc = json.loads(out.read_text())
    assert doc["summary"]["failed"] == 1
    assert doc["engine"] == {"name": "mock", "version": None, "mode": None}
