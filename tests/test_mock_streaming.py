"""Streaming on the mock server: server-sent events in the shape internal/openai/stream.go parses.

The reader below follows the rules of ParseLine and of the loop in Client.Stream, in Python,
because the cloud run cannot build the Go client. Slice 6 runs the real Go client against the
mock in CI.
"""

import http.client
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import mock_server  # noqa: E402

PROMPT = "the quick brown fox"


def parse_line(line):
    """One SSE line to (text, usage, done, frame), by the rules of ParseLine in stream.go."""
    line = line.strip()
    if line == "" or line.startswith(":"):
        return "", None, False, None
    if not line.startswith("data:"):
        raise ValueError(f"line is not an SSE data frame: {line[:80]!r}")
    payload = line[len("data:") :].strip()
    if payload == "[DONE]":
        return "", None, True, None
    frame = json.loads(payload)
    text = ""
    for choice in frame.get("choices") or []:
        text += (choice.get("text") or "") + ((choice.get("delta") or {}).get("content") or "")
    return text, frame.get("usage"), False, frame


class Stream:
    """What a client saw on one streaming call."""

    def __init__(self, lines, headers=None):
        self.headers = headers
        self.text = ""
        self.usage = None
        self.frames = []  # every parsed data frame, in order
        self.done = False
        self.after_done = []  # anything the server sent after [DONE]
        for raw in lines:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if self.done:
                self.after_done.append(line)
                continue
            text, usage, done, frame = parse_line(line)
            if done:
                self.done = True
                continue
            if frame is not None:
                self.frames.append(frame)
            self.text += text
            if usage is not None:
                self.usage = usage

    @property
    def text_frames(self):
        return [frame for frame in self.frames if frame["choices"]]


def post(server, body):
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        server.url + "/v1/completions", data=data, headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=5)


def stream(server, include_usage=True, **fields):
    body = {"model": mock_server.DEFAULT_MODEL, "prompt": PROMPT, "max_tokens": 8, "stream": True, **fields}
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    with post(server, body) as response:
        assert response.status == 200
        return Stream(response, headers=response.headers)


def plain(server, **fields):
    body = {"model": mock_server.DEFAULT_MODEL, "prompt": PROMPT, "max_tokens": 8, **fields}
    with post(server, body) as response:
        return json.loads(response.read())


@pytest.fixture()
def server():
    with mock_server.MockServer() as running:
        yield running


# The reader itself. The cases are the ones in internal/openai/stream_test.go.


def test_reader_text_frames():
    assert parse_line('data: {"choices":[{"text":"hello world"}]}')[0] == "hello world"
    assert parse_line('data: {"choices":[{"delta":{"content":"chat style"}}]}')[0] == "chat style"
    assert parse_line('data: {"choices":[{"text":" one two three four"}]}')[0] == " one two three four"


def test_reader_done_blank_and_comment():
    assert parse_line("data: [DONE]")[2] is True
    assert parse_line("") == ("", None, False, None)
    assert parse_line(": keep-alive") == ("", None, False, None)


def test_reader_usage_frame():
    text, usage, done, _ = parse_line('data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":34}}')
    assert (text, done) == ("", False)
    assert usage == {"prompt_tokens": 12, "completion_tokens": 34}


def test_reader_rejects_malformed_lines():
    with pytest.raises(ValueError):
        parse_line("data: {not json")
    with pytest.raises(ValueError):
        parse_line("event: ping")


# The mock.


@pytest.mark.parametrize("prompt", ["the quick brown fox", "one two three four five six seven"])
@pytest.mark.parametrize("max_tokens", [1, 8, 33])
def test_streamed_text_is_the_non_streaming_text(server, prompt, max_tokens):
    streamed = stream(server, prompt=prompt, max_tokens=max_tokens)
    whole = plain(server, prompt=prompt, max_tokens=max_tokens)
    assert streamed.text == whole["choices"][0]["text"]
    assert streamed.text != ""


def test_streamed_text_follows_the_seed(server):
    assert stream(server, seed=3).text == plain(server, seed=3)["choices"][0]["text"]
    assert stream(server, seed=3).text != stream(server, seed=4).text


def test_usage_frame_matches_the_non_streaming_usage(server):
    streamed = stream(server, prompt="one two three four five", max_tokens=12)
    assert streamed.usage == plain(server, prompt="one two three four five", max_tokens=12)["usage"]
    assert streamed.usage == {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17}


def test_usage_frame_is_the_last_frame_and_carries_no_text(server):
    streamed = stream(server)
    last = streamed.frames[-1]
    assert last["choices"] == []
    assert last["usage"] is not None
    # Only the last frame reports usage. Text frames say null, so nothing is counted twice.
    assert all(frame["usage"] is None for frame in streamed.frames[:-1])


def test_no_usage_frame_unless_asked(server):
    streamed = stream(server, include_usage=False)
    assert streamed.usage is None
    assert all("usage" not in frame for frame in streamed.frames)
    assert all(frame["choices"] for frame in streamed.frames)
    assert streamed.text == plain(server)["choices"][0]["text"]

    declined = stream(server, include_usage=False, stream_options={"include_usage": False})
    assert declined.usage is None
    assert declined.text == streamed.text


def test_stream_ends_with_done_and_nothing_after_it(server):
    streamed = stream(server)
    assert streamed.done
    assert [line for line in streamed.after_done if line.strip()] == []


def test_one_token_per_frame_by_default(server):
    streamed = stream(server, max_tokens=8)
    assert len(streamed.text_frames) == 8
    for frame in streamed.text_frames:
        assert len(frame["choices"]) == 1
        assert len(frame["choices"][0]["text"].split()) == 1
        assert frame["choices"][0]["index"] == 0


def test_only_the_last_text_frame_has_a_finish_reason(server):
    reasons = [frame["choices"][0]["finish_reason"] for frame in stream(server, max_tokens=5).text_frames]
    assert reasons == [None, None, None, None, "length"]


def test_every_frame_of_a_stream_has_the_same_id_and_model(server):
    streamed = stream(server)
    assert len({frame["id"] for frame in streamed.frames}) == 1
    assert {frame["model"] for frame in streamed.frames} == {mock_server.DEFAULT_MODEL}
    assert {frame["object"] for frame in streamed.frames} == {"text_completion"}


def test_response_is_an_event_stream(server):
    streamed = stream(server)
    assert streamed.headers.get_content_type() == "text/event-stream"


@pytest.mark.parametrize(
    ("tokens_per_chunk", "max_tokens", "sizes"),
    [(3, 8, [3, 3, 2]), (4, 8, [4, 4]), (16, 5, [5]), (1, 3, [1, 1, 1])],
)
def test_several_tokens_per_chunk(tokens_per_chunk, max_tokens, sizes):
    with mock_server.MockServer(tokens_per_chunk=tokens_per_chunk) as server:
        streamed = stream(server, max_tokens=max_tokens)
        whole = plain(server, max_tokens=max_tokens)
    assert [len(frame["choices"][0]["text"].split()) for frame in streamed.text_frames] == sizes
    assert streamed.text == whole["choices"][0]["text"]
    assert streamed.usage["completion_tokens"] == max_tokens
    assert streamed.text_frames[-1]["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("tokens_per_chunk", [0, -1, 1.5, True, "2"])
def test_tokens_per_chunk_must_be_a_positive_integer(tokens_per_chunk):
    with pytest.raises(ValueError):
        mock_server.MockServer(tokens_per_chunk=tokens_per_chunk)


def test_max_tokens_zero_streams_no_text(server):
    streamed = stream(server, max_tokens=0)
    assert streamed.text == ""
    assert streamed.done
    assert streamed.usage["completion_tokens"] == 0
    # One frame still closes the choice, so a client sees why the output is empty.
    assert [frame["choices"][0]["finish_reason"] for frame in streamed.text_frames] == ["length"]


def test_stream_false_is_a_plain_response(server):
    payload = plain(server, stream=False)
    assert payload["choices"][0]["text"] == plain(server)["choices"][0]["text"]
    assert payload["usage"]["completion_tokens"] == 8


@pytest.mark.parametrize(
    "fields",
    [
        {"stream": "yes"},
        {"stream": 1},
        {"stream": True, "stream_options": "usage"},
        {"stream": True, "stream_options": {"include_usage": "yes"}},
        {"stream_options": {"include_usage": True}},  # stream options without stream
        {"stream": False, "stream_options": {"include_usage": True}},
        {"stream": True, "max_tokens": -1},
        {"stream": True, "prompt": 5},
    ],
)
def test_bad_streaming_request_gives_a_json_400_not_a_stream(server, fields):
    body = {"model": mock_server.DEFAULT_MODEL, "prompt": PROMPT, "max_tokens": 4, **fields}
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(server, body)
    assert caught.value.code == 400
    assert caught.value.headers.get_content_type() == "application/json"
    assert json.loads(caught.value.read())["error"]["message"]


def _raw_stream(connection, max_tokens=4):
    body = {"prompt": PROMPT, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    connection.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    return response, Stream(response.read().decode().splitlines())


def test_stream_is_chunked_and_the_connection_can_be_reused(server):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    try:
        first_response, first = _raw_stream(connection)
        assert first_response.getheader("Transfer-Encoding") == "chunked"
        assert first_response.getheader("Content-Length") is None
        assert first.done
        # The same connection serves a second stream and then a plain call, so the first stream
        # was closed off properly on the wire.
        _, second = _raw_stream(connection)
        assert second.text == first.text
        connection.request("GET", "/v1/models")
        assert connection.getresponse().status == 200
    finally:
        connection.close()


def test_http_1_0_client_gets_an_unchunked_stream_and_a_closed_connection(server):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection._http_vsn = 10
    connection._http_vsn_str = "HTTP/1.0"
    try:
        response, streamed = _raw_stream(connection)
        assert response.getheader("Transfer-Encoding") is None
        assert response.will_close
        assert streamed.done
        assert streamed.text == plain(server, max_tokens=4)["choices"][0]["text"]
    finally:
        connection.close()


def test_two_streams_at_once_do_not_mix(server):
    # Start a second stream before the first one is read. Each must still be whole.
    first = post(server, {"prompt": "alpha beta", "max_tokens": 20, "stream": True})
    second = post(server, {"prompt": "gamma delta", "max_tokens": 20, "stream": True})
    with first, second:
        second_text = Stream(second).text
        first_text = Stream(first).text
    assert first_text == plain(server, prompt="alpha beta", max_tokens=20)["choices"][0]["text"]
    assert second_text == plain(server, prompt="gamma delta", max_tokens=20)["choices"][0]["text"]
