"""Slice 17: condition passes and the comparison with the reference pass.

A condition pass sends the same prompts with the same settings as the reference pass, but several
prompts per request (batch size) or several requests at once (in flight). Every output is compared
with the reference output of the same prompt. A condition passes only when every output matches;
a failed request, or a prompt whose reference failed, is never a match. A mismatch is reported
with the first token position that differs. The largest logprob gap is reported next to the hash
verdict, over the positions where the tokens still agree.

Every test runs against the mock server on 127.0.0.1 with an ephemeral port. The batch fault of
the mock changes every output token from a chosen position on, so the expected position is known.
"""

import copy
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness  # noqa: E402
import correctness_client as client  # noqa: E402
import correctness_compare as compare  # noqa: E402
import mock_server  # noqa: E402

PROMPTS = correctness.load_prompt_set("correctness_v1")
SETTINGS = client.Settings(model=mock_server.DEFAULT_MODEL, max_tokens=8, seed=7)
ENGINE = {"name": "mock", "version": "test", "mode": "default"}
C = client.Condition


def idle(server, timeout=5.0):
    """A `between` hook: wait until the mock has no request in flight (see the Dec 8 edit)."""

    def wait():
        deadline = time.monotonic() + timeout
        while server.in_flight != 0:
            if time.monotonic() > deadline:
                raise AssertionError("the mock still has a request in flight")
            time.sleep(0.002)

    return wait


def reference_doc(server, settings=SETTINGS, engine=ENGINE):
    records = client.reference_pass(server.url, PROMPTS, settings, between=idle(server))
    return client.result_document(records, "correctness_v1", settings, engine)


def condition_doc(server, condition, settings=SETTINGS, engine=ENGINE):
    idle(server)()
    records, observed = client.condition_pass(server.url, PROMPTS, settings, condition, between=idle(server))
    return client.result_document(records, "correctness_v1", settings, engine, condition=condition, observed=observed)


def run_all(script=None, conditions=client.CONDITIONS):
    with mock_server.MockServer(script=script) as server:
        reference = reference_doc(server)
        others = [condition_doc(server, condition) for condition in conditions]
    return reference, others


def by_name(comparison):
    return {c["condition"]["name"]: c for c in comparison["conditions"]}


# Conditions and the requests they send


def test_the_planned_conditions_are_batch_4_and_16_and_8_and_32_in_flight():
    assert client.CONDITIONS == (C(4, 1), C(16, 1), C(1, 8), C(1, 32))
    assert [c.name for c in client.CONDITIONS] == ["b4-f1", "b16-f1", "b1-f8", "b1-f32"]


@pytest.mark.parametrize("bad", [(0, 1), (1, 0), (True, 1), (1, 2.0), (-4, 1)])
def test_a_condition_needs_whole_numbers_of_at_least_one(bad):
    with pytest.raises(ValueError):
        client.Condition(*bad)


@pytest.mark.parametrize(
    "condition, total",
    [(C(1, 1), 14), (C(4, 1), 16), (C(16, 1), 16), (C(1, 8), 14), (C(1, 32), 32), (C(4, 8), 32)],
)
def test_items_cycle_the_prompts_to_fill_every_batch_and_the_window(condition, total):
    items = client.condition_items(PROMPTS, condition)
    assert len(items) == total
    assert total % condition.batch_size == 0
    # Every prompt is sent at least once, in prompt set order, and copies follow in the same order.
    assert [p.id for p, _ in items[: len(PROMPTS)]] == [p.id for p in PROMPTS]
    for k, (prompt, copy_number) in enumerate(items):
        assert prompt.id == PROMPTS[k % len(PROMPTS)].id
        assert copy_number == k // len(PROMPTS)


def test_a_batch_request_sends_the_prompt_list_and_a_batch_of_one_sends_a_plain_prompt():
    assert client.batch_body(["a", "b"], SETTINGS)["prompt"] == ["a", "b"]
    assert client.batch_body(["a"], SETTINGS) == client.request_body("a", SETTINGS)


def test_condition_records_name_their_copy_and_request():
    with mock_server.MockServer() as server:
        records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, C(4, 1), between=idle(server))
    assert [r["request"] for r in records] == [k // 4 for k in range(16)]
    assert [r["copy"] for r in records] == [0] * 14 + [1, 1]
    assert observed == {"requests": 4, "max_in_flight": 1}
    # usage.prompt_tokens covers the whole batch, so it is not given to any one prompt.
    assert all(r["prompt_tokens"] is None for r in records)
    assert all(r["status"] == "ok" for r in records)


def test_the_client_reaches_the_window_it_was_asked_for():
    script = mock_server.parse_script({"ttft_ms": 150})
    with mock_server.MockServer(script=script) as server:
        _, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, C(1, 8))
    assert observed["requests"] == 14
    assert observed["max_in_flight"] == 8


def test_result_document_of_a_condition_pass_names_the_condition_and_what_was_observed():
    with mock_server.MockServer() as server:
        doc = condition_doc(server, C(16, 1))
    assert doc["format"] == client.FORMAT
    assert doc["pass"] == "condition"
    assert doc["condition"] == {"batch_size": 16, "in_flight": 1}
    assert doc["observed"] == {"requests": 1, "max_in_flight": 1}
    assert doc["summary"] == {"prompts": 16, "ok": 16, "failed": 0}


def test_result_document_of_a_condition_pass_refuses_records_in_another_order():
    with mock_server.MockServer() as server:
        records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, C(4, 1))
    with pytest.raises(ValueError):
        client.result_document(records[::-1], "correctness_v1", SETTINGS, ENGINE, condition=C(4, 1), observed=observed)


# Batch responses in the wrong shape are failures for every prompt of the batch


@pytest.mark.parametrize(
    "choices",
    [
        "one choice for two prompts",
        "duplicate index",
        "index out of range",
    ],
)
def test_a_batch_response_in_the_wrong_shape_fails_every_prompt_of_the_batch(choices):
    good = mock_server.plain_response(
        mock_server.parse_request({"prompt": [PROMPTS[0].prompt, PROMPTS[1].prompt], "max_tokens": 4, "logprobs": 1})
    )
    bad = copy.deepcopy(good)
    if choices == "one choice for two prompts":
        bad["choices"] = bad["choices"][:1]
    elif choices == "duplicate index":
        bad["choices"][1]["index"] = 0
    else:
        bad["choices"][1]["index"] = 2
    records = client.records_from_batch(PROMPTS[:2], bad)
    assert [r["status"] for r in records] == ["failed", "failed"]
    assert all(r["token_hash"] is None for r in records)
    ok = client.records_from_batch(PROMPTS[:2], good)
    assert [r["status"] for r in ok] == ["ok", "ok"]


def test_batch_choices_are_matched_to_prompts_by_index_not_by_order():
    good = mock_server.plain_response(
        mock_server.parse_request({"prompt": [PROMPTS[0].prompt, PROMPTS[1].prompt], "max_tokens": 4, "logprobs": 1})
    )
    swapped = copy.deepcopy(good)
    swapped["choices"].reverse()
    assert client.records_from_batch(PROMPTS[:2], swapped) == client.records_from_batch(PROMPTS[:2], good)


# The comparison against a clean mock and against scripted faults


def test_the_clean_mock_gives_zero_mismatches_in_every_condition():
    reference, others = run_all()
    result = compare.comparison(reference, others)
    assert result["verdict"] == "pass"
    for entry in result["conditions"]:
        assert entry["verdict"] == "pass"
        assert entry["counts"]["mismatch"] == 0
        assert entry["counts"]["failed"] == 0
        assert entry["counts"]["match"] == entry["counts"]["outputs"]
        assert entry["first_position"] is None
        assert entry["mismatched_prompts"] == []
        assert entry["largest_logprob_gap"] == 0.0


def test_the_batch_size_fault_is_caught_in_the_right_condition_at_the_right_position():
    script = mock_server.parse_script({"batch_fault": {"from_position": 3, "batch_size_above": 4}})
    reference, others = run_all(script)
    result = by_name(compare.comparison(reference, others))
    assert result["b4-f1"]["verdict"] == "pass"
    assert result["b1-f8"]["verdict"] == "pass"
    assert result["b1-f32"]["verdict"] == "pass"
    b16 = result["b16-f1"]
    assert b16["verdict"] == "fail"
    assert b16["counts"]["mismatch"] == 16
    assert b16["first_position"] == 3
    assert b16["mismatched_prompts"] == sorted(p.id for p in PROMPTS)
    assert {r["first_position"] for r in b16["records"]} == {3}


def test_the_in_flight_fault_is_caught_at_32_in_flight_and_not_at_8():
    # The mock holds each request 300 ms, so 32 requests sent together overlap. Output changes from
    # position 2 on for a request that arrives while more than 16 are being served. With 8 in flight
    # the mock can count at most 16 (8 being served and 8 just answered), so that one stays clean.
    script = mock_server.parse_script({"ttft_ms": 300, "batch_fault": {"from_position": 2, "in_flight_above": 16}})
    reference, others = run_all(script, conditions=(C(1, 8), C(1, 32)))
    result = by_name(compare.comparison(reference, others))
    assert result["b1-f8"]["verdict"] == "pass"
    f32 = result["b1-f32"]
    assert f32["verdict"] == "fail"
    assert f32["counts"]["mismatch"] >= 1
    assert f32["first_position"] == 2
    assert {r["first_position"] for r in f32["records"] if r["verdict"] == "mismatch"} == {2}


def test_a_failed_request_in_a_condition_is_a_failure_never_a_match():
    with mock_server.MockServer() as server:
        reference = reference_doc(server)
    script = mock_server.parse_script({"faults": [{"kind": "http_500", "requests": [2]}]})
    with mock_server.MockServer(script=script) as server:
        other = condition_doc(server, C(4, 1))
    entry = compare.comparison(reference, [other])["conditions"][0]
    assert entry["verdict"] == "fail"
    # Request 2 is the second batch of four prompts.
    assert entry["counts"]["failed"] == 4
    assert entry["counts"]["match"] == 12
    assert [r["verdict"] for r in entry["records"][4:8]] == ["failed"] * 4


def test_a_prompt_whose_reference_failed_is_never_a_match():
    script = mock_server.parse_script({"faults": [{"kind": "http_500", "requests": [1]}]})
    with mock_server.MockServer(script=script) as server:
        reference = reference_doc(server)
        other = condition_doc(server, C(4, 1))
    entry = compare.comparison(reference, [other])["conditions"][0]
    assert entry["verdict"] == "fail"
    first = [r for r in entry["records"] if r["id"] == PROMPTS[0].id]
    assert [r["verdict"] for r in first] == ["no_reference", "no_reference"]
    assert entry["counts"]["no_reference"] == 2


# Logprob gaps, on hand-made documents (fixtures, not engine numbers)


def fixture_pair(ref_logprobs, other_tokens, other_logprobs):
    tokens = [" a", " b", " c", " d"]
    ref = {
        "format": client.FORMAT,
        "pass": "reference",
        "condition": {"batch_size": 1, "in_flight": 1},
        "prompt_set": {"name": "fixture", "sha256": "f" * 64},
        "settings": SETTINGS.record(),
        "engine": ENGINE,
        "records": [
            {
                "id": "short-01",
                "status": "ok",
                "tokens": tokens,
                "token_hash": correctness.hash_tokens(tokens),
                "logprobs": ref_logprobs,
            }
        ],
    }
    other = copy.deepcopy(ref)
    other["pass"] = "condition"
    other["condition"] = {"batch_size": 4, "in_flight": 1}
    other["records"][0].update(
        {
            "tokens": other_tokens,
            "token_hash": correctness.hash_tokens(other_tokens),
            "logprobs": other_logprobs,
            "copy": 0,
            "request": 0,
        }
    )
    return ref, other


def test_matching_tokens_with_different_logprobs_pass_and_report_the_gap():
    ref, other = fixture_pair([-0.5, -1.0, None, -2.0], [" a", " b", " c", " d"], [-0.5, -1.25, -3.0, -2.0])
    entry = compare.comparison(ref, [other])["conditions"][0]
    assert entry["verdict"] == "pass"
    assert entry["records"][0]["verdict"] == "match"
    # Position 2 has no reference logprob, so it is skipped, not read as zero.
    assert entry["largest_logprob_gap"] == pytest.approx(0.25)


def test_the_logprob_gap_of_a_mismatch_covers_only_positions_before_the_first_difference():
    ref, other = fixture_pair([-0.5, -1.0, -1.0, -2.0], [" a", " x", " c", " d"], [-0.75, -9.0, -1.0, -2.0])
    entry = compare.comparison(ref, [other])["conditions"][0]
    record = entry["records"][0]
    assert record["verdict"] == "mismatch"
    assert record["first_position"] == 1
    assert record["logprob_gap"] == pytest.approx(0.25)


def test_no_comparable_logprob_gives_a_null_gap():
    ref, other = fixture_pair([None, None, None, None], [" a", " b", " c", " d"], [-1.0, -1.0, -1.0, -1.0])
    entry = compare.comparison(ref, [other])["conditions"][0]
    assert entry["records"][0]["logprob_gap"] is None
    assert entry["largest_logprob_gap"] is None


# Only like with like is compared


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["settings"].update(seed=8),
        lambda d: d["settings"].update(max_tokens=9),
        lambda d: d["prompt_set"].update(sha256="0" * 64),
        lambda d: d["engine"].update(mode="batch_invariant"),
        lambda d: d["engine"].update(version="other"),
        lambda d: d.update(format="correctness-result-v0"),
    ],
)
def test_documents_that_differ_in_settings_prompts_engine_or_format_are_refused(change):
    ref, other = fixture_pair([-1.0] * 4, [" a", " b", " c", " d"], [-1.0] * 4)
    change(other)
    with pytest.raises(ValueError):
        compare.comparison(ref, [other])


def test_the_reference_must_be_a_reference_pass():
    ref, other = fixture_pair([-1.0] * 4, [" a", " b", " c", " d"], [-1.0] * 4)
    with pytest.raises(ValueError):
        compare.comparison(other, [other])


def test_a_condition_record_for_a_prompt_the_reference_does_not_have_is_refused():
    ref, other = fixture_pair([-1.0] * 4, [" a", " b", " c", " d"], [-1.0] * 4)
    other["records"][0]["id"] = "short-99"
    with pytest.raises(ValueError):
        compare.comparison(ref, [other])


# The text report and the commands


def test_the_text_report_names_each_condition_its_verdict_and_first_position():
    script = mock_server.parse_script({"batch_fault": {"from_position": 3, "batch_size_above": 4}})
    reference, others = run_all(script, conditions=(C(4, 1), C(16, 1)))
    text = compare.render(compare.comparison(reference, others))
    lines = {line.split()[0]: line for line in text.splitlines() if line.startswith("b")}
    assert "pass" in lines["b4-f1"]
    assert "fail" in lines["b16-f1"]
    assert "first position 3" in lines["b16-f1"]
    assert "mock test default" in text


def write(tmp_path, name, doc):
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path


def test_condition_command_writes_a_condition_result_file(tmp_path):
    out = tmp_path / "b4.json"
    with mock_server.MockServer() as server:
        code = client.main(
            ["condition", "--url", server.url, "--model", "mock-model", "--max-tokens", "8", "--seed", "7"]
            + ["--batch-size", "4", "--in-flight", "1", "--engine", "mock", "--out", str(out)]
        )
    assert code == 0
    doc = json.loads(out.read_text())
    assert doc["pass"] == "condition"
    assert doc["condition"] == {"batch_size": 4, "in_flight": 1}
    assert doc["started_at"] and doc["finished_at"]


def test_compare_command_exits_zero_on_a_clean_run_and_one_on_a_caught_fault(tmp_path, capsys):
    reference, clean = run_all(conditions=(C(16, 1),))
    script = mock_server.parse_script({"batch_fault": {"from_position": 3, "batch_size_above": 4}})
    _, faulty = run_all(script, conditions=(C(16, 1),))
    ref_path = write(tmp_path, "ref.json", reference)
    out = tmp_path / "comparison.json"
    assert compare.main([str(ref_path), str(write(tmp_path, "clean.json", clean[0])), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "pass"
    assert compare.main([str(ref_path), str(write(tmp_path, "faulty.json", faulty[0])), "--out", str(out)]) == 1
    saved = json.loads(out.read_text())
    assert saved["format"] == compare.FORMAT
    assert saved["verdict"] == "fail"
    assert "first position 3" in capsys.readouterr().out


def test_compare_command_exits_two_when_the_files_cannot_be_compared(tmp_path):
    ref, other = fixture_pair([-1.0] * 4, [" a", " b", " c", " d"], [-1.0] * 4)
    other["settings"]["seed"] = 99
    assert compare.main([str(write(tmp_path, "r.json", ref)), str(write(tmp_path, "o.json", other))]) == 2
