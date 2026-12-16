"""Slice 19: sampling profiles.

Two profiles: greedy (temperature 0) and seeded sampling (temperature above 0 with a fixed seed).
The profile is part of the settings of every result file, so files of different profiles are
never compared. Each result file also says what a mismatch means for its engine: "fail", or
"report" where the engine is known to drop the seed (SGLang default mode before 1.0.0, slice 15).

The mock honours temperature, top_p and the seed. Its new script key drop_seed stands for an
engine that drops the per-request seed: a sampled request then gets a fresh random seed.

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
MODEL = mock_server.DEFAULT_MODEL
GREEDY = client.Settings.for_profile("greedy", model=MODEL, max_tokens=8, seed=7)
SEEDED = client.Settings.for_profile("seeded", model=MODEL, max_tokens=8, seed=7)
ENGINE = {"name": "mock", "version": "test", "mode": "default"}


def idle(server, timeout=5.0):
    def wait():
        deadline = time.monotonic() + timeout
        while server.in_flight != 0:
            if time.monotonic() > deadline:
                raise AssertionError("the mock still has a request in flight")
            time.sleep(0.002)

    return wait


def tokens(server, **fields):
    body = {"model": "m", "prompt": "one two three", "max_tokens": 8, "logprobs": 1, **fields}
    return client.send(server.url, body)["choices"][0]["logprobs"]["tokens"]


def status_of(server, **fields):
    body = {"model": "m", "prompt": "one two three", "max_tokens": 4, **fields}
    try:
        client.send(server.url, body)
    except client.urllib.error.HTTPError as error:
        return error.code
    return 200


# The mock


def test_mock_seeded_sampling_repeats_with_the_same_seed_and_not_with_another():
    with mock_server.MockServer() as server:
        a = tokens(server, temperature=0.8, top_p=0.95, seed=1)
        assert tokens(server, temperature=0.8, top_p=0.95, seed=1) == a
        assert tokens(server, temperature=0.8, top_p=0.95, seed=2) != a


def test_mock_sampling_settings_change_the_output():
    with mock_server.MockServer() as server:
        greedy = tokens(server, temperature=0, seed=1)
        sampled = tokens(server, temperature=0.8, top_p=0.95, seed=1)
        assert sampled != greedy
        assert tokens(server, temperature=0.8, top_p=0.5, seed=1) != sampled
        assert tokens(server, temperature=1.0, top_p=0.95, seed=1) != sampled


def test_mock_missing_temperature_is_greedy_so_older_requests_keep_their_output():
    clean = [str(t) for t in mock_server.generate_tokens("one two three", 7, 8)]
    with mock_server.MockServer() as server:
        assert tokens(server, seed=7) == clean
        assert tokens(server, seed=7, temperature=0) == clean
        assert tokens(server, seed=7, temperature=0.0, top_p=0.5) == clean


@pytest.mark.parametrize(
    "fields",
    [
        {"temperature": -0.1},
        {"temperature": "hot"},
        {"temperature": True},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_p": "x"},
        {"top_p": False},
    ],
)
def test_mock_refuses_bad_sampling_fields(fields):
    with mock_server.MockServer() as server:
        assert status_of(server, **fields) == 400


def test_mock_drop_seed_makes_sampled_output_unrepeatable_and_leaves_greedy_alone():
    script = mock_server.parse_script({"drop_seed": True})
    clean = [str(t) for t in mock_server.generate_tokens("one two three", 7, 8)]
    with mock_server.MockServer(script=script) as server:
        sampled = [tuple(tokens(server, temperature=0.8, top_p=0.95, seed=7)) for _ in range(3)]
        assert len(set(sampled)) == 3
        assert tokens(server, temperature=0, seed=7) == clean
        assert tokens(server, seed=7) == clean


@pytest.mark.parametrize("value", [1, "yes", None, {}])
def test_drop_seed_must_be_true_or_false(value):
    with pytest.raises(mock_server.ScriptError, match="drop_seed"):
        mock_server.parse_script({"drop_seed": value})


def test_drop_seed_false_changes_nothing():
    assert mock_server.parse_script({"drop_seed": False}).drop_seed is False
    assert mock_server.parse_script({}).drop_seed is False


# Profiles and settings


def test_profiles():
    assert set(client.PROFILES) == {"greedy", "seeded"}
    assert client.PROFILES["greedy"] == {"temperature": 0.0, "top_p": 1.0}
    assert client.PROFILES["seeded"]["temperature"] > 0
    assert 0 < client.PROFILES["seeded"]["top_p"] <= 1


def test_settings_for_profile_and_record():
    assert GREEDY.temperature == 0.0 and GREEDY.top_p == 1.0 and GREEDY.profile == "greedy"
    assert SEEDED.temperature == client.PROFILES["seeded"]["temperature"]
    assert SEEDED.top_p == client.PROFILES["seeded"]["top_p"]
    assert SEEDED.profile == "seeded"
    assert SEEDED.record() == {
        "model": MODEL,
        "max_tokens": 8,
        "profile": "seeded",
        "temperature": SEEDED.temperature,
        "top_p": SEEDED.top_p,
        "seed": 7,
    }
    assert client.Settings(model="m", max_tokens=8, temperature=0.3).profile == "custom"
    assert client.Settings(model="m", max_tokens=8).profile == "greedy"
    with pytest.raises(ValueError, match="profile"):
        client.Settings.for_profile("hot", model="m", max_tokens=8)


@pytest.mark.parametrize("top_p", [0, -0.5, 1.01, float("nan"), True, "1"])
def test_settings_refuse_a_bad_top_p(top_p):
    with pytest.raises(ValueError, match="top_p"):
        client.Settings(model="m", max_tokens=8, top_p=top_p)


def test_request_bodies_carry_the_profile_settings():
    for settings in (GREEDY, SEEDED):
        body = client.request_body("hello", settings)
        assert (body["temperature"], body["top_p"], body["seed"]) == (settings.temperature, settings.top_p, 7)
        batch = client.batch_body(["a", "b"], settings)
        assert (batch["temperature"], batch["top_p"], batch["seed"]) == (settings.temperature, settings.top_p, 7)
        background = client.background_body(0, settings)
        assert (background["temperature"], background["top_p"]) == (settings.temperature, settings.top_p)


# What a mismatch means


@pytest.mark.parametrize(
    "settings, engine, rule",
    [
        (GREEDY, {"name": "sglang", "version": "0.5.2", "mode": "default"}, "fail"),
        (GREEDY, {"name": "vllm", "version": "0.20.2", "mode": "default"}, "fail"),
        (SEEDED, {"name": "vllm", "version": "0.20.2", "mode": "default"}, "fail"),
        (SEEDED, {"name": "vllm", "version": "0.35.0", "mode": "batch_invariant"}, "fail"),
        (SEEDED, {"name": "sglang", "version": "0.5.2", "mode": "default"}, "report"),
        (SEEDED, {"name": "sglang", "version": "0.5.23", "mode": "default"}, "report"),
        (SEEDED, {"name": "sglang", "version": "1.0.0", "mode": "default"}, "fail"),
        (SEEDED, {"name": "sglang", "version": "1.0.1", "mode": "default"}, "fail"),
        (SEEDED, {"name": "sglang", "version": "1.2", "mode": "default"}, "fail"),
        (SEEDED, {"name": "sglang", "version": "0.5.23", "mode": "deterministic"}, "fail"),
        (SEEDED, {"name": "sglang", "version": "main", "mode": "default"}, "fail"),
        (SEEDED, {"name": "sglang", "version": None, "mode": "default"}, "fail"),
        (SEEDED, {"name": None, "version": None, "mode": None}, "fail"),
        (SEEDED, ENGINE, "fail"),
    ],
)
def test_expectation(settings, engine, rule):
    result = client.expectation(settings, engine)
    assert set(result) == {"mismatch", "reason"}
    assert result["mismatch"] == rule
    assert isinstance(result["reason"], str) and result["reason"]


def test_report_reason_names_the_sglang_seed_issue():
    reason = client.expectation(SEEDED, {"name": "sglang", "version": "0.5.23", "mode": "default"})["reason"]
    assert "48474" in reason


# End to end on the mock


B4_F1 = (client.Condition(4, 1),)


def run(script, settings, conditions=B4_F1):
    with mock_server.MockServer(script=mock_server.parse_script(script)) as server:
        records = client.reference_pass(server.url, PROMPTS, settings, between=idle(server))
        reference = client.result_document(records, "correctness_v1", settings, ENGINE)
        others = []
        for condition in conditions:
            idle(server)()
            records, observed = client.condition_pass(server.url, PROMPTS, settings, condition)
            others.append(
                client.result_document(
                    records, "correctness_v1", settings, ENGINE, condition=condition, observed=observed
                )
            )
    return reference, others


def test_result_document_records_profile_and_expectation():
    reference, (other,) = run({}, SEEDED)
    for doc in (reference, other):
        assert doc["settings"]["profile"] == "seeded"
        assert doc["expectation"] == client.expectation(SEEDED, ENGINE)


def test_seeded_profile_on_the_clean_mock_matches_in_every_condition():
    reference, others = run({}, SEEDED, client.CONDITIONS)
    result = compare.comparison(reference, others)
    assert result["verdict"] == "pass"
    assert result["reference"]["expectation"] == {"mismatch": "fail", "reason": reference["expectation"]["reason"]}


def test_seeded_profile_catches_a_server_that_drops_the_seed():
    reference, others = run({"drop_seed": True}, SEEDED)
    result = compare.comparison(reference, others)
    assert result["verdict"] == "fail"
    assert result["conditions"][0]["counts"]["mismatch"] == len(others[0]["records"])


def test_greedy_profile_is_blind_to_a_dropped_seed():
    reference, others = run({"drop_seed": True}, GREEDY)
    assert compare.comparison(reference, others)["verdict"] == "pass"


def test_files_of_different_profiles_are_not_compared():
    reference, _ = run({}, GREEDY)
    _, others = run({}, SEEDED)
    with pytest.raises(ValueError, match="settings differs"):
        compare.comparison(reference, others)


# The command


def test_command_takes_a_profile(tmp_path):
    out = tmp_path / "ref.json"
    with mock_server.MockServer() as server:
        argv = ["reference", "--url", server.url, "--model", MODEL, "--max-tokens", "4", "--seed", "3"]
        argv += ["--engine", "sglang", "--engine-version", "0.5.23", "--mode", "default"]
        assert client.main([*argv, "--profile", "seeded", "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["settings"]["profile"] == "seeded"
    assert doc["settings"]["temperature"] == client.PROFILES["seeded"]["temperature"]
    assert doc["settings"]["seed"] == 3
    assert doc["expectation"]["mismatch"] == "report"


def test_command_default_profile_is_greedy_and_unknown_profiles_are_refused(tmp_path):
    out = tmp_path / "ref.json"
    with mock_server.MockServer() as server:
        argv = ["reference", "--url", server.url, "--model", MODEL, "--max-tokens", "4", "--out", str(out)]
        assert client.main(argv) == 0
        assert json.loads(out.read_text(encoding="utf-8"))["settings"]["profile"] == "greedy"
        with pytest.raises(SystemExit) as stop:
            client.main([*argv, "--profile", "hot"])
        assert stop.value.code == 2
        with pytest.raises(SystemExit) as stop:
            client.main([*argv, "--temperature", "0.5"])
        assert stop.value.code == 2
