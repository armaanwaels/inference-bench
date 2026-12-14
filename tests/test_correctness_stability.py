"""Slice 18a: two reference passes in two fresh server processes, and cold requests.

A condition mismatch means "differs with batching" only if the prompt gives the same output alone,
every time. So the reference pass runs twice, each time in a fresh server process, and the two
passes are compared (vLLM 58899: output that changes across restarts). In a fresh process the
first prompt is sent once before the pass and recorded as the cold request, and it is compared
with the warm record of the same prompt (vLLM 40896: a cold request that differs from its warm
repeats).

The mock has two scripted faults for this: restart_fault (output from a position on depends on
the server process, given as `instance`) and cold_fault (the first request a process serves
differs from a position on). The tests check that the comparison tells these apart from each
other and from the batch fault.

Every test runs against the mock server on 127.0.0.1 with an ephemeral port.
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
import correctness_compare as compare  # noqa: E402
import mock_server  # noqa: E402

PROMPTS = correctness.load_prompt_set("correctness_v1")
IDS = sorted(p.id for p in PROMPTS)
SETTINGS = client.Settings(model=mock_server.DEFAULT_MODEL, max_tokens=8, seed=7)
ENGINE = {"name": "mock", "version": "test", "mode": "default"}
RESTART = {"restart_fault": {"from_position": 2}}
COLD = {"cold_fault": {"from_position": 5}}
BATCH = {"batch_fault": {"from_position": 3, "batch_size_above": 4}}


def idle(server, timeout=5.0):
    def wait():
        deadline = time.monotonic() + timeout
        while server.in_flight != 0:
            if time.monotonic() > deadline:
                raise AssertionError("the mock still has a request in flight")
            time.sleep(0.002)

    return wait


def script(raw=None):
    return mock_server.parse_script(raw or {})


def fresh_reference(raw=None, instance=1, condition=None):
    """A reference pass in a fresh mock process, with its cold request. Optionally a condition pass too."""
    with mock_server.MockServer(script=script(raw), instance=instance) as server:
        cold, records = client.fresh_reference_pass(server.url, PROMPTS, SETTINGS, between=idle(server))
        doc = client.result_document(records, "correctness_v1", SETTINGS, ENGINE, cold=cold)
        if condition is None:
            return doc
        idle(server)()
        records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, condition, between=idle(server))
        other = client.result_document(
            records, "correctness_v1", SETTINGS, ENGINE, condition=condition, observed=observed
        )
        return doc, other


def ask(server, prompt="one two three", seed=7, max_tokens=8):
    body = {"model": "m", "prompt": prompt, "max_tokens": max_tokens, "seed": seed, "logprobs": 1}
    return client.send(server.url, body)["choices"][0]["logprobs"]["tokens"]


# The mock faults


def test_restart_fault_output_differs_between_processes_from_its_position_and_is_stable_within_one():
    with mock_server.MockServer(script=script(RESTART), instance=1) as one:
        a1, a2 = ask(one), ask(one)
    with mock_server.MockServer(script=script(RESTART), instance=2) as two:
        b = ask(two)
    assert a1 == a2
    assert a1[:2] == b[:2]
    assert all(x != y for x, y in zip(a1[2:], b[2:], strict=True))


def test_a_process_with_the_same_instance_gives_the_same_output_again():
    outputs = []
    for _ in range(2):
        with mock_server.MockServer(script=script(RESTART), instance=5) as server:
            outputs.append(ask(server))
    assert outputs[0] == outputs[1]


def test_cold_fault_changes_only_the_first_request_of_a_process():
    with mock_server.MockServer() as clean:
        expected = ask(clean)
    with mock_server.MockServer(script=script(COLD)) as server:
        first, second = ask(server), ask(server)
    assert second == expected
    assert first[:5] == expected[:5]
    assert all(x != y for x, y in zip(first[5:], expected[5:], strict=True))


def test_the_mock_reports_the_instance_it_was_given():
    with mock_server.MockServer(instance=42) as server:
        assert server.instance == 42


@pytest.mark.parametrize(
    "raw",
    [
        {"restart_fault": {}},
        {"cold_fault": {}},
        {"restart_fault": {"from_position": -1}},
        {"cold_fault": {"from_position": 1, "requests": [1]}},
        {"restart_fault": []},
    ],
)
def test_bad_restart_and_cold_faults_are_refused(raw):
    with pytest.raises(mock_server.ScriptError):
        mock_server.parse_script(raw)


# The client


def test_a_fresh_reference_pass_sends_the_first_prompt_once_more_before_the_pass():
    with mock_server.MockServer(instance=1) as server:
        cold, records = client.fresh_reference_pass(server.url, PROMPTS, SETTINGS, between=idle(server))
        assert server.completions_seen == len(PROMPTS) + 1
    assert cold["id"] == PROMPTS[0].id
    assert cold["status"] == "ok"
    assert [r["id"] for r in records] == [p.id for p in PROMPTS]


def test_the_reference_document_holds_the_cold_record_or_null():
    doc = fresh_reference()
    assert doc["cold"]["id"] == PROMPTS[0].id
    with mock_server.MockServer() as server:
        records = client.reference_pass(server.url, PROMPTS, SETTINGS, between=idle(server))
    assert client.result_document(records, "correctness_v1", SETTINGS, ENGINE)["cold"] is None


def test_a_cold_record_must_be_the_first_prompt_and_only_on_a_reference_pass():
    doc = fresh_reference()
    wrong = {**doc["cold"], "id": PROMPTS[1].id}
    with pytest.raises(ValueError):
        client.result_document(doc["records"], "correctness_v1", SETTINGS, ENGINE, cold=wrong)
    condition = client.Condition(4, 1)
    with mock_server.MockServer() as server:
        records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, condition, between=idle(server))
    with pytest.raises(ValueError):
        client.result_document(
            records, "correctness_v1", SETTINGS, ENGINE, condition=condition, observed=observed, cold=doc["cold"]
        )


# Telling the cases apart


def test_two_clean_processes_are_stable_and_both_cold_requests_match():
    result = compare.stability(fresh_reference(instance=1), fresh_reference(instance=2))
    assert result["verdict"] == "pass"
    assert result["restart"]["verdict"] == "pass"
    assert result["unstable_prompts"] == []
    assert [(c["pass"], c["verdict"]) for c in result["cold"]] == [("first", "match"), ("second", "match")]


def test_a_restart_fault_shows_as_unstable_between_passes_not_as_cold():
    result = compare.stability(fresh_reference(RESTART, 1), fresh_reference(RESTART, 2))
    assert result["verdict"] == "fail"
    assert result["restart"]["verdict"] == "fail"
    assert result["restart"]["first_position"] == 2
    assert result["unstable_prompts"] == IDS
    assert [c["verdict"] for c in result["cold"]] == ["match", "match"]


def test_a_cold_fault_shows_as_cold_not_as_unstable_between_passes():
    result = compare.stability(fresh_reference(COLD, 1), fresh_reference(COLD, 2))
    assert result["verdict"] == "fail"
    assert result["restart"]["verdict"] == "pass"
    assert result["unstable_prompts"] == []
    assert [(c["verdict"], c["first_position"], c["id"]) for c in result["cold"]] == [
        ("mismatch", 5, PROMPTS[0].id),
        ("mismatch", 5, PROMPTS[0].id),
    ]


def test_a_batching_fault_with_stable_references_is_put_down_to_batching():
    first, other = fresh_reference(BATCH, 1, condition=client.Condition(16, 1))
    second = fresh_reference(BATCH, 2)
    result = compare.comparison(first, [other], second_reference=second)
    entry = result["conditions"][0]
    assert result["stability"]["verdict"] == "pass"
    assert entry["verdict"] == "fail"
    assert entry["batching_prompts"] == IDS
    assert entry["unstable_prompts"] == []


def test_a_condition_mismatch_on_an_unstable_prompt_is_not_put_down_to_batching():
    raw = {**RESTART, **BATCH}
    first, other = fresh_reference(raw, 1, condition=client.Condition(16, 1))
    second = fresh_reference(raw, 2)
    result = compare.comparison(first, [other], second_reference=second)
    entry = result["conditions"][0]
    assert result["verdict"] == "fail"
    assert entry["unstable_prompts"] == IDS
    assert entry["batching_prompts"] == []


def test_without_a_second_reference_there_is_no_stability_section():
    first, other = fresh_reference(BATCH, 1, condition=client.Condition(16, 1))
    result = compare.comparison(first, [other])
    assert result["stability"] is None
    assert result["conditions"][0]["batching_prompts"] is None
    assert result["conditions"][0]["unstable_prompts"] is None


def test_a_pass_without_a_cold_record_is_reported_as_not_recorded_and_does_not_fail():
    first = fresh_reference(instance=1)
    second = {**fresh_reference(instance=2), "cold": None}
    result = compare.stability(first, second)
    assert [c["verdict"] for c in result["cold"]] == ["match", "not_recorded"]
    assert result["verdict"] == "pass"


def test_a_failed_cold_request_is_never_a_match():
    first = fresh_reference(instance=1)
    second = fresh_reference(instance=2)
    second["cold"] = client.failed_record(PROMPTS[0], "HTTP 500: scripted")
    result = compare.stability(first, second)
    assert result["cold"][1]["verdict"] == "failed"
    assert result["verdict"] == "fail"


@pytest.mark.parametrize("change", ["pass", "settings", "engine"])
def test_a_second_reference_that_is_not_like_the_first_is_refused(change):
    first, second = fresh_reference(instance=1), fresh_reference(instance=2)
    if change == "pass":
        second["pass"] = "condition"
    elif change == "settings":
        second["settings"] = {**second["settings"], "seed": 8}
    else:
        second["engine"] = {**second["engine"], "mode": "deterministic"}
    with pytest.raises(ValueError):
        compare.stability(first, second)


def test_the_text_report_has_a_restart_line_and_a_cold_line_per_pass():
    first, second = fresh_reference(COLD, 1), fresh_reference(COLD, 2)
    text = compare.render(compare.comparison(first, [], second_reference=second))
    assert "restart  pass" in text
    assert f"cold first   mismatch  prompt {PROMPTS[0].id}; first position 5" in text
    assert f"cold second  mismatch  prompt {PROMPTS[0].id}; first position 5" in text
    assert text.endswith("verdict: fail")


# The commands


def write(tmp_path, name, doc):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_reference_command_with_fresh_server_records_the_cold_request(tmp_path):
    out = tmp_path / "ref.json"
    with mock_server.MockServer(instance=1) as server:
        code = client.main(
            ["reference", "--url", server.url, "--model", "m", "--max-tokens", "4", "--fresh-server", "--out", str(out)]
        )
        assert server.completions_seen == len(PROMPTS) + 1
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert doc["cold"]["id"] == PROMPTS[0].id


def test_compare_command_takes_a_second_reference_without_condition_files(tmp_path, capsys):
    clean = [write(tmp_path, f"c{n}.json", fresh_reference(instance=n)) for n in (1, 2)]
    assert compare.main([str(clean[0]), "--second-reference", str(clean[1])]) == 0
    faulty = [write(tmp_path, f"r{n}.json", fresh_reference(RESTART, n)) for n in (1, 2)]
    assert compare.main([str(faulty[0]), "--second-reference", str(faulty[1])]) == 1
    assert "restart  fail" in capsys.readouterr().out


def test_compare_command_needs_a_condition_file_or_a_second_reference(tmp_path, capsys):
    path = write(tmp_path, "ref.json", fresh_reference())
    assert compare.main([str(path)]) == 2
    assert "nothing to compare" in capsys.readouterr().err
