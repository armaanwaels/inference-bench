"""The mock server's batches, token lists and seeds, and the scripted batch-dependent fault.

- "prompt" may be a list of strings: one choice per prompt, each with its "index", and usage
  summed over the batch. A list with "stream": true is refused, so a client never gets an answer
  in a shape it did not ask for.
- "logprobs": N returns the token list of each choice ("tokens", "token_logprobs",
  "text_offset", "top_logprobs"). The correctness suite hashes that list.
- "seed" applies to every prompt of a batch.
- The script key "batch_fault" changes the output from a chosen token position on when the batch
  size or the number of requests in flight passes a limit. This is the defect the correctness
  suite exists to catch.
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import mock_server  # noqa: E402
from test_mock_streaming import Stream  # noqa: E402

PROMPTS = [f"prompt number {n} about {word}" for n, word in enumerate(mock_server.VOCAB[:16])]


def send(server, payload, timeout=10):
    """One call. Returns (status, parsed JSON for a plain call or a Stream for a stream)."""
    payload = {"model": mock_server.DEFAULT_MODEL, "max_tokens": 8, **payload}
    request = urllib.request.Request(
        server.url + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if payload.get("stream"):
                return response.status, Stream(response)
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def ok(server, **payload):
    status, answer = send(server, payload)
    assert status == 200, answer
    return answer


def texts(answer):
    return [choice["text"] for choice in answer["choices"]]


def scripted(script):
    return mock_server.MockServer(script=mock_server.parse_script(script))


@pytest.fixture()
def server():
    with mock_server.MockServer() as running:
        yield running


# Prompt lists.


def test_a_list_gives_one_choice_per_prompt_in_order(server):
    answer = ok(server, prompt=PROMPTS[:4])
    assert [choice["index"] for choice in answer["choices"]] == [0, 1, 2, 3]
    assert all(choice["finish_reason"] == "length" for choice in answer["choices"])
    assert texts(answer) == [texts(ok(server, prompt=p))[0] for p in PROMPTS[:4]]


@pytest.mark.parametrize("size", [1, 4, 16])
def test_clean_mode_is_identical_across_batch_sizes(server, size):
    alone = [texts(ok(server, prompt=p, max_tokens=12))[0] for p in PROMPTS[:size]]
    assert texts(ok(server, prompt=PROMPTS[:size], max_tokens=12)) == alone


def test_usage_is_summed_over_the_batch(server):
    answer = ok(server, prompt=["one two", "three four five"], max_tokens=6)
    assert answer["usage"] == {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17}


def test_the_seed_applies_to_every_prompt_of_a_batch(server):
    seeded = texts(ok(server, prompt=PROMPTS[:3], seed=11))
    assert seeded == [texts(ok(server, prompt=p, seed=11))[0] for p in PROMPTS[:3]]
    assert seeded != texts(ok(server, prompt=PROMPTS[:3], seed=12))
    assert seeded == texts(ok(server, prompt=PROMPTS[:3], seed=11))


def test_a_list_of_one_is_still_a_list_answer(server):
    single = ok(server, prompt=PROMPTS[0])
    listed = ok(server, prompt=[PROMPTS[0]])
    assert texts(single) == texts(listed)
    assert listed["choices"][0]["index"] == 0


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": []},
        {"prompt": ["a", 5]},
        {"prompt": [[1, 2, 3]]},
        {"prompt": ["a", None]},
    ],
)
def test_bad_prompt_lists_give_400(server, fields):
    status, answer = send(server, fields)
    assert status == 400
    assert answer["error"]["message"]


def test_a_list_with_streaming_is_refused_not_answered_in_another_shape(server):
    status, answer = send(server, {"prompt": ["a", "b"], "stream": True})
    assert status == 400
    assert "not supported" in answer["error"]["message"]


def test_a_refused_list_gets_no_request_number(server):
    send(server, {"prompt": []})
    ok(server, prompt=["a", "b"])
    assert server.completions_seen == 1


# Token lists through logprobs.


def test_logprobs_returns_the_token_list_of_each_choice(server):
    answer = ok(server, prompt=PROMPTS[:2], logprobs=1, max_tokens=7)
    for choice in answer["choices"]:
        logprobs = choice["logprobs"]
        assert len(logprobs["tokens"]) == 7
        assert "".join(logprobs["tokens"]) == choice["text"]
        assert len(logprobs["token_logprobs"]) == 7
        assert all(isinstance(value, float) and value <= 0 for value in logprobs["token_logprobs"])
        # The mock has no alternatives, so each entry holds only the chosen token.
        assert logprobs["top_logprobs"] == [
            {token: value} for token, value in zip(logprobs["tokens"], logprobs["token_logprobs"], strict=True)
        ]


def test_text_offsets_point_at_each_token(server):
    choice = ok(server, prompt=PROMPTS[0], logprobs=0, max_tokens=6)["choices"][0]
    logprobs = choice["logprobs"]
    assert logprobs["top_logprobs"] is None
    for token, offset in zip(logprobs["tokens"], logprobs["text_offset"], strict=True):
        assert choice["text"][offset : offset + len(token)] == token


def test_logprobs_are_the_same_for_the_same_request(server):
    first = ok(server, prompt=PROMPTS[0], logprobs=2)["choices"][0]["logprobs"]
    second = ok(server, prompt=PROMPTS[0], logprobs=2)["choices"][0]["logprobs"]
    assert first == second


def test_without_logprobs_the_field_is_null(server):
    assert ok(server, prompt=PROMPTS[0])["choices"][0]["logprobs"] is None
    assert ok(server, prompt=PROMPTS[0], logprobs=None)["choices"][0]["logprobs"] is None


def test_streamed_logprobs_add_up_to_the_plain_ones():
    with mock_server.MockServer(tokens_per_chunk=3) as running:
        plain = ok(running, prompt=PROMPTS[0], logprobs=1, max_tokens=8)["choices"][0]["logprobs"]
        status, stream = send(running, {"prompt": PROMPTS[0], "logprobs": 1, "max_tokens": 8, "stream": True})
    assert status == 200
    joined = {"tokens": [], "token_logprobs": [], "text_offset": [], "top_logprobs": []}
    for frame in stream.text_frames:
        for key in joined:
            joined[key] += frame["choices"][0]["logprobs"][key]
    assert joined == plain


@pytest.mark.parametrize("value", [-1, 21, "1", True, 1.5])
def test_bad_logprobs_give_400(server, value):
    status, answer = send(server, {"prompt": "x", "logprobs": value})
    assert status == 400
    assert "logprobs" in answer["error"]["message"]


# The batch fault in the script.


def test_batch_fault_is_parsed():
    script = mock_server.parse_script(
        {"batch_fault": {"from_position": 3, "batch_size_above": 4, "in_flight_above": 2}}
    )
    assert script.batch_fault == mock_server.BatchFault(from_position=3, batch_size_above=4, in_flight_above=2)
    assert mock_server.parse_script({}).batch_fault is None


@pytest.mark.parametrize(
    "fault",
    [
        "yes",
        {"batch_size_above": 4},  # no from_position
        {"from_position": 2},  # no limit
        {"from_position": -1, "batch_size_above": 4},
        {"from_position": 2, "batch_size_above": 0},
        {"from_position": 2, "in_flight_above": 0},
        {"from_position": 2, "batch_size_above": True},
        {"from_position": 2, "batch_size_above": 4, "when": "always"},
    ],
)
def test_bad_batch_fault_is_refused(fault):
    with pytest.raises(mock_server.ScriptError, match="batch_fault"):
        mock_server.parse_script({"batch_fault": fault})


def test_batch_fault_decision():
    fault = mock_server.BatchFault(from_position=0, batch_size_above=4, in_flight_above=2)
    assert not fault.applies(batch_size=4, in_flight=2)
    assert fault.applies(batch_size=5, in_flight=1)
    assert fault.applies(batch_size=1, in_flight=3)
    only_batch = mock_server.BatchFault(from_position=0, batch_size_above=1)
    assert not only_batch.applies(batch_size=1, in_flight=100)


@pytest.mark.parametrize("start", [0, 3, 7])
def test_diverged_tokens_differ_at_every_position_from_the_start_on(start):
    clean = mock_server.generate_tokens("hello world", seed=3, count=10)
    diverged = mock_server.generate_tokens("hello world", seed=3, count=10, diverge_from=start)
    assert diverged[:start] == clean[:start]
    assert all(a != b for a, b in zip(diverged[start:], clean[start:], strict=True))
    assert diverged == mock_server.generate_tokens("hello world", seed=3, count=10, diverge_from=start)


def first_difference(a, b):
    """The first token position where two texts differ, or None."""
    for position, (x, y) in enumerate(zip(a.split(), b.split(), strict=True)):
        if x != y:
            return position
    return None


@pytest.mark.parametrize("start", [0, 3])
def test_batch_size_fault_changes_output_from_the_stated_position(start):
    with scripted({"batch_fault": {"from_position": start, "batch_size_above": 4}}) as running:
        reference = [texts(ok(running, prompt=p, max_tokens=10))[0] for p in PROMPTS]
        at_limit = texts(ok(running, prompt=PROMPTS[:4], max_tokens=10))
        above = texts(ok(running, prompt=PROMPTS, max_tokens=10))
    assert at_limit == reference[:4]
    for got, want in zip(above, reference, strict=True):
        assert first_difference(got, want) == start
        assert all(x != y for x, y in zip(got.split()[start:], want.split()[start:], strict=True))


def test_batch_fault_past_the_end_of_the_output_changes_nothing():
    with scripted({"batch_fault": {"from_position": 8, "batch_size_above": 1}}) as running:
        reference = [texts(ok(running, prompt=p, max_tokens=8))[0] for p in PROMPTS[:4]]
        assert texts(ok(running, prompt=PROMPTS[:4], max_tokens=8)) == reference


def test_batch_fault_shows_in_the_token_list():
    with scripted({"batch_fault": {"from_position": 2, "batch_size_above": 1}}) as running:
        alone = ok(running, prompt=PROMPTS[0], logprobs=0)["choices"][0]
        batched = ok(running, prompt=PROMPTS[:2], logprobs=0)["choices"][0]
    assert batched["logprobs"]["tokens"][:2] == alone["logprobs"]["tokens"][:2]
    assert batched["logprobs"]["tokens"][2:] != alone["logprobs"]["tokens"][2:]
    assert "".join(batched["logprobs"]["tokens"]) == batched["text"]


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.005)


def test_requests_one_at_a_time_are_never_in_flight_together():
    with scripted({"batch_fault": {"from_position": 0, "in_flight_above": 1}}) as running:
        answers = []
        for _ in range(5):
            answers.append(texts(ok(running, prompt=PROMPTS[0]))[0])
            # The server counts a request out after its last byte is sent, so the client can get
            # its answer a moment before that. Wait for the count, so the next request is alone.
            wait_for(lambda: running.in_flight == 0)
    assert len(set(answers)) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_in_flight_fault_changes_the_request_that_arrives_while_another_is_served(stream):
    script = {"ttft_ms": 400, "batch_fault": {"from_position": 2, "in_flight_above": 1}}
    with scripted(script) as running:
        reference = texts(ok(running, prompt=PROMPTS[1]))[0]
        # As above: the count drops a moment after the answer, so wait for it between steps.
        wait_for(lambda: running.in_flight == 0)
        held = {}

        def first():
            held["answer"] = ok(running, prompt=PROMPTS[0])

        thread = threading.Thread(target=first)
        thread.start()
        wait_for(lambda: running.in_flight == 1)
        status, second = send(running, {"prompt": PROMPTS[1], "stream": stream})
        thread.join(timeout=10)
        wait_for(lambda: running.in_flight == 0)
        alone_again = texts(ok(running, prompt=PROMPTS[0]))[0]
        wait_for(lambda: running.in_flight == 0)
    assert status == 200
    got = second.text if stream else texts(second)[0]
    assert first_difference(got, reference) == 2
    # The request that was already being served arrived alone, so it is clean.
    assert texts(held["answer"])[0] == alone_again


def test_in_flight_count_ignores_refused_requests_and_scripted_500s():
    with scripted({"faults": [{"kind": "http_500", "requests": [1]}]}) as running:
        assert send(running, {"prompt": "x"})[0] == 500
        assert send(running, {"prompt": []})[0] == 400
        wait_for(lambda: running.in_flight == 0)


def test_script_file_with_batch_fault_loads(tmp_path):
    path = tmp_path / "script.json"
    path.write_text(json.dumps({"batch_fault": {"from_position": 1, "in_flight_above": 8}}))
    script = mock_server.load_script(path)
    assert script.batch_fault == mock_server.BatchFault(from_position=1, in_flight_above=8)


def test_a_burst_of_64_connections_at_once_is_answered_without_resets():
    # Slice 17 sends 32 requests at once. The socketserver default listen backlog is 5, which
    # reset some connections of a burst; the mock must accept a burst like an engine server does.
    script = {"ttft_ms": 200}
    with scripted(script) as running:
        barrier = threading.Barrier(64)
        statuses = []
        lock = threading.Lock()

        def one(n):
            barrier.wait()
            status, _ = send(running, {"prompt": PROMPTS[n % len(PROMPTS)]})
            with lock:
                statuses.append(status)

        threads = [threading.Thread(target=one, args=(n,)) for n in range(64)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
    assert statuses == [200] * 64
