"""Slice 18b: shuffled prompt order and background traffic.

A batch-dependent defect may depend on what else is in the batch, not only on how big it is. So a
condition pass can send its prompts in an order shuffled with a recorded seed, and can keep
background requests of other lengths running next to it, so that the batch around a prompt
changes. Background outputs are never compared; only the prompts of the pass are.

The mock has a scripted fault for this: neighbour_fault (a request accepted while another request
with a different max_tokens is being served gets output that differs from a position on). The
tests check that this fault is caught with background traffic and not without, and that the seed
reproduces the order.

Every test runs against the mock server on 127.0.0.1 with an ephemeral port.
"""

import json
import sys
import threading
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
NEIGHBOUR = {"neighbour_fault": {"from_position": 4}, "per_token_ms": 2}


def idle(server, timeout=5.0):
    def wait():
        deadline = time.monotonic() + timeout
        while server.in_flight != 0:
            if time.monotonic() > deadline:
                raise AssertionError("the mock still has a request in flight")
            time.sleep(0.002)

    return wait


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.002)


def ask(server, max_tokens=8, prompt="one two three"):
    body = {"model": "m", "prompt": prompt, "max_tokens": max_tokens, "seed": 7, "logprobs": 1}
    return client.send(server.url, body)["choices"][0]["logprobs"]["tokens"]


def clean(max_tokens=8, prompt="one two three"):
    return [str(t) for t in mock_server.generate_tokens(prompt, 7, max_tokens)]


def run(raw, conditions):
    """Reference pass, then each condition pass, on one mock. Returns the comparison."""
    with mock_server.MockServer(script=mock_server.parse_script(raw)) as server:
        records = client.reference_pass(server.url, PROMPTS, SETTINGS, between=idle(server))
        reference = client.result_document(records, "correctness_v1", SETTINGS, ENGINE)
        others = []
        for condition in conditions:
            idle(server)()
            records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, condition)
            others.append(
                client.result_document(
                    records, "correctness_v1", SETTINGS, ENGINE, condition=condition, observed=observed
                )
            )
    return compare.comparison(reference, others), others


# The mock fault


def test_neighbour_fault_changes_a_request_served_next_to_one_with_another_length():
    script = mock_server.parse_script({"neighbour_fault": {"from_position": 3}, "per_token_ms": 20})
    with mock_server.MockServer(script=script) as server:
        assert ask(server) == clean()
        # The mock counts a request out a moment after its answer, so wait before the next one.
        idle(server)()
        long_answer = {}
        thread = threading.Thread(target=lambda: long_answer.setdefault("tokens", ask(server, max_tokens=30)))
        thread.start()
        wait_for(lambda: server.in_flight == 1)
        tokens = ask(server)
        thread.join()
    expected = clean()
    assert tokens[:3] == expected[:3]
    assert all(a != b for a, b in zip(tokens[3:], expected[3:], strict=True))
    # The long request arrived alone, so it is clean.
    assert long_answer["tokens"] == clean(max_tokens=30)


def test_neighbour_fault_leaves_requests_of_the_same_length_alone():
    script = mock_server.parse_script({"neighbour_fault": {"from_position": 0}, "per_token_ms": 20})
    with mock_server.MockServer(script=script) as server:
        thread = threading.Thread(target=lambda: ask(server, max_tokens=8, prompt="another prompt"))
        thread.start()
        wait_for(lambda: server.in_flight == 1)
        tokens = ask(server, max_tokens=8)
        thread.join()
    assert tokens == clean()


@pytest.mark.parametrize(
    "entry",
    [
        [],
        {},
        {"from_position": -1},
        {"from_position": True},
        {"from_position": 1, "extra": 2},
    ],
)
def test_bad_neighbour_fault_entries_are_refused(entry):
    with pytest.raises(mock_server.ScriptError, match="neighbour_fault"):
        mock_server.parse_script({"neighbour_fault": entry})


# Conditions with a shuffled order and background traffic


def test_the_planned_neighbour_conditions_are_shuffled_with_and_without_background():
    assert [c.name for c in client.NEIGHBOUR_CONDITIONS] == ["b1-f8-s1", "b1-f8-s1-g4"]


def test_a_condition_record_names_order_seed_and_background_only_when_set():
    plain = client.Condition(4, 1)
    assert plain.record() == {"batch_size": 4, "in_flight": 1}
    assert plain.name == "b4-f1"
    full = client.Condition(1, 8, order_seed=3, background=2)
    assert full.record() == {"batch_size": 1, "in_flight": 8, "order_seed": 3, "background": 2}
    assert full.name == "b1-f8-s3-g2"
    assert client.Condition(**full.record()) == full
    assert client.Condition(1, 1, background=5).name == "b1-f1-g5"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"background": -1},
        {"background": True},
        {"background": 1.5},
        {"order_seed": True},
        {"order_seed": "1"},
        {"order_seed": -1},
    ],
)
def test_bad_order_seed_or_background_is_refused(kwargs):
    with pytest.raises(ValueError):
        client.Condition(1, 8, **kwargs)


def test_the_seed_reproduces_the_order_and_a_shuffle_keeps_every_output():
    plain = client.condition_items(PROMPTS, client.Condition(1, 8))
    first = client.condition_items(PROMPTS, client.Condition(1, 8, order_seed=1))
    again = client.condition_items(PROMPTS, client.Condition(1, 8, order_seed=1))
    other = client.condition_items(PROMPTS, client.Condition(1, 8, order_seed=2))
    key = [(p.id, copy) for p, copy in first]
    assert key == [(p.id, copy) for p, copy in again]
    assert key != [(p.id, copy) for p, copy in plain]
    assert key != [(p.id, copy) for p, copy in other]
    assert sorted(key) == sorted((p.id, copy) for p, copy in plain)


def test_a_shuffled_batch_condition_still_fills_every_batch():
    items = client.condition_items(PROMPTS, client.Condition(16, 1, order_seed=5))
    assert len(items) == 16
    assert len({(p.id, copy) for p, copy in items}) == 16


def test_background_prompts_and_outputs_have_other_lengths_than_the_pass():
    lengths = {len(p.prompt.split()) for p in PROMPTS}
    bodies = [client.background_body(n, SETTINGS) for n in range(6)]
    assert {len(body["prompt"].split()) for body in bodies}.isdisjoint(lengths)
    assert len({len(body["prompt"].split()) for body in bodies}) >= 2
    assert all(body["max_tokens"] != SETTINGS.max_tokens for body in bodies)
    assert all(body["model"] == SETTINGS.model for body in bodies)
    # The same request number always gives the same body.
    assert client.background_body(4, SETTINGS) == client.background_body(4, SETTINGS)


def test_records_of_a_shuffled_pass_follow_the_seeded_order():
    condition = client.Condition(1, 1, order_seed=9)
    with mock_server.MockServer() as server:
        records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, condition, between=idle(server))
    expected = [(p.id, copy) for p, copy in client.condition_items(PROMPTS, condition)]
    assert [(r["id"], r["copy"]) for r in records] == expected
    assert [r["request"] for r in records] == list(range(len(records)))
    assert "background" not in observed
    doc = client.result_document(records, "correctness_v1", SETTINGS, ENGINE, condition=condition, observed=observed)
    assert doc["condition"] == {"batch_size": 1, "in_flight": 1, "order_seed": 9}


def test_result_document_refuses_a_shuffled_pass_in_unshuffled_order():
    condition = client.Condition(1, 1, order_seed=9)
    plain = client.condition_items(PROMPTS, client.Condition(1, 1))
    records = [{**client.failed_record(p, "x"), "copy": copy, "request": n} for n, (p, copy) in enumerate(plain)]
    with pytest.raises(ValueError, match="in order"):
        client.result_document(records, "correctness_v1", SETTINGS, ENGINE, condition=condition, observed={})


def test_background_traffic_runs_next_to_the_pass_and_is_not_recorded():
    condition = client.Condition(1, 1, background=3)
    script = mock_server.parse_script({"per_token_ms": 2})
    with mock_server.MockServer(script=script) as server:
        records, observed = client.condition_pass(server.url, PROMPTS, SETTINGS, condition)
        seen = server.completions_seen
    background = observed["background"]
    assert background["streams"] == 3
    assert background["requests"] >= 3
    assert background["failed"] == 0
    assert background["max_tokens"] == 2 * SETTINGS.max_tokens
    assert observed["requests"] == len(PROMPTS)
    assert seen == len(PROMPTS) + background["requests"]
    assert len(records) == len(PROMPTS)
    assert {r["id"] for r in records} == {p.id for p in PROMPTS}


def test_a_background_failure_is_counted_and_never_becomes_a_pass_record():
    condition = client.Condition(1, 1, background=1)
    with mock_server.MockServer() as server:
        url = server.url
    # The server is gone: every request fails, background included.
    records, observed = client.condition_pass(url, PROMPTS[:2], SETTINGS, condition, timeout=2)
    assert all(r["status"] == "failed" for r in records)
    assert observed["background"]["failed"] >= 1
    assert observed["background"]["failed"] == observed["background"]["requests"]


def test_the_clean_mock_gives_zero_mismatches_with_shuffling_and_background():
    result, _ = run({"per_token_ms": 2}, client.NEIGHBOUR_CONDITIONS)
    assert result["verdict"] == "pass"
    for entry in result["conditions"]:
        assert entry["counts"]["match"] == entry["counts"]["outputs"]


def test_the_neighbour_fault_is_caught_with_background_traffic_and_not_without():
    result, others = run(NEIGHBOUR, client.NEIGHBOUR_CONDITIONS)
    without, with_background = result["conditions"]
    assert without["condition"]["name"] == "b1-f8-s1"
    assert without["verdict"] == "pass"
    assert without["counts"]["mismatch"] == 0
    assert with_background["condition"]["name"] == "b1-f8-s1-g4"
    assert with_background["verdict"] == "fail"
    assert with_background["counts"]["mismatch"] >= 1
    assert with_background["counts"]["failed"] == 0
    assert with_background["first_position"] == 4
    assert {r["first_position"] for r in with_background["records"] if r["verdict"] == "mismatch"} == {4}
    assert others[1]["observed"]["background"]["failed"] == 0
    assert "b1-f8-s1-g4 fail" in compare.render(result)


# The command


def test_condition_command_takes_an_order_seed_and_background_streams(tmp_path):
    out = tmp_path / "cond.json"
    with mock_server.MockServer(script=mock_server.parse_script({"per_token_ms": 1})) as server:
        code = client.main(
            [
                "condition",
                "--url",
                server.url,
                "--model",
                mock_server.DEFAULT_MODEL,
                "--max-tokens",
                "8",
                "--seed",
                "7",
                "--batch-size",
                "1",
                "--in-flight",
                "4",
                "--order-seed",
                "3",
                "--background",
                "2",
                "--out",
                str(out),
            ]
        )
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["condition"] == {"batch_size": 1, "in_flight": 4, "order_seed": 3, "background": 2}
    expected = [(p.id, copy) for p, copy in client.condition_items(PROMPTS, client.Condition(1, 4, order_seed=3))]
    assert [(r["id"], r["copy"]) for r in doc["records"]] == expected
    assert doc["observed"]["background"]["streams"] == 2
