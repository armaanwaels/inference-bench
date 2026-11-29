"""The mock server's script file: timing (time to first token, time per token, a slowdown factor)
and faults on chosen requests (HTTP 500, a missing usage frame, a stream with no text, a stream
cut off early).

Requests are numbered from 1 in the order the server accepts them. Only completion requests that
pass the request checks get a number, so a 400 never moves a fault to another request.
"""

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import mock_server  # noqa: E402
from test_mock_streaming import Stream  # noqa: E402

PROMPT = "the quick brown fox"


def body(stream=False, **fields):
    payload = {"model": mock_server.DEFAULT_MODEL, "prompt": PROMPT, "max_tokens": 6, **fields}
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    return payload


def send(server, payload):
    """One call. Returns (status, parsed JSON for a plain call or a Stream for a stream)."""
    request = urllib.request.Request(
        server.url + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if payload.get("stream"):
                return response.status, Stream(response)
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def scripted(script):
    return mock_server.MockServer(script=mock_server.parse_script(script))


def raw_exchange(server, payload):
    """Send one request over a plain socket and read until the server closes it."""
    data = json.dumps(payload).encode()
    head = (
        f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(data)}\r\n\r\n"
    ).encode()
    with socket.create_connection(("127.0.0.1", server.port), timeout=10) as sock:
        sock.sendall(head + data)
        received = b""
        while chunk := sock.recv(65536):
            received += chunk
    return received


# Parsing the script.


def test_full_script_is_parsed():
    script = mock_server.parse_script(
        {
            "ttft_ms": 40,
            "per_token_ms": 5,
            "slowdown": 2.5,
            "tokens_per_chunk": 3,
            "faults": [
                {"kind": "http_500", "requests": [2, 5]},
                {"kind": "no_usage", "requests": [3]},
                {"kind": "empty_stream", "requests": [4]},
                {"kind": "cut_stream", "requests": [6], "after_frames": 2},
            ],
        }
    )
    assert script.ttft_s == pytest.approx(0.04)
    assert script.per_token_s == pytest.approx(0.005)
    assert script.slowdown == 2.5
    assert script.tokens_per_chunk == 3
    assert {number: fault.kind for number, fault in script.faults.items()} == {
        2: "http_500",
        5: "http_500",
        3: "no_usage",
        4: "empty_stream",
        6: "cut_stream",
    }
    assert script.faults[6].after_frames == 2


def test_empty_script_changes_nothing():
    script = mock_server.parse_script({})
    assert (script.ttft_s, script.per_token_s, script.slowdown) == (0, 0, 1)
    assert script.tokens_per_chunk is None
    assert dict(script.faults) == {}


def test_cut_stream_sends_one_frame_unless_told_otherwise():
    script = mock_server.parse_script({"faults": [{"kind": "cut_stream", "requests": [1]}]})
    assert script.faults[1].after_frames == 1


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"ttft": 10},  # unknown key
        {"ttft_ms": -1},
        {"per_token_ms": "5"},
        {"ttft_ms": True},
        {"slowdown": 0},
        {"slowdown": -2},
        {"tokens_per_chunk": 0},
        {"tokens_per_chunk": 1.5},
        {"faults": {"kind": "http_500"}},
        {"faults": [{"kind": "timeout", "requests": [1]}]},
        {"faults": [{"kind": "http_500"}]},
        {"faults": [{"kind": "http_500", "requests": []}]},
        {"faults": [{"kind": "http_500", "requests": [0]}]},
        {"faults": [{"kind": "http_500", "requests": [1.0]}]},
        {"faults": [{"kind": "http_500", "requests": [True]}]},
        {"faults": [{"kind": "http_500", "requests": [1], "extra": 1}]},
        {"faults": [{"kind": "http_500", "requests": [1], "after_frames": 1}]},
        {"faults": [{"kind": "cut_stream", "requests": [1], "after_frames": -1}]},
        # One request cannot get two faults, so the script says exactly what each one gets.
        {"faults": [{"kind": "http_500", "requests": [1, 2]}, {"kind": "no_usage", "requests": [2]}]},
        {"faults": [{"kind": "http_500", "requests": [3, 3]}]},
    ],
)
def test_bad_script_is_an_error(bad):
    with pytest.raises(mock_server.ScriptError):
        mock_server.parse_script(bad)


def test_script_is_read_from_a_file(tmp_path):
    path = tmp_path / "script.json"
    path.write_text(json.dumps({"ttft_ms": 7, "faults": [{"kind": "http_500", "requests": [1]}]}))
    script = mock_server.load_script(path)
    assert script.ttft_s == pytest.approx(0.007)
    assert script.faults[1].kind == "http_500"


def test_a_file_that_is_not_json_is_a_script_error(tmp_path):
    path = tmp_path / "script.json"
    path.write_text("{ttft_ms: 7")
    with pytest.raises(mock_server.ScriptError):
        mock_server.load_script(path)


def test_tokens_per_chunk_set_twice_is_refused():
    script = mock_server.parse_script({"tokens_per_chunk": 2})
    with pytest.raises(ValueError):
        mock_server.MockServer(tokens_per_chunk=3, script=script)


# Faults appear exactly where the script says.


@pytest.mark.parametrize("stream", [False, True])
def test_http_500_on_exactly_the_chosen_requests(stream):
    with scripted({"faults": [{"kind": "http_500", "requests": [2, 4]}]}) as server:
        results = [send(server, body(stream=stream)) for _ in range(5)]
    assert [status for status, _ in results] == [200, 500, 200, 500, 200]
    assert results[1][1]["error"]["code"] == 500
    assert results[1][1]["error"]["message"]


def test_requests_that_fail_the_checks_get_no_number():
    with scripted({"faults": [{"kind": "http_500", "requests": [2]}]}) as server:
        assert send(server, body())[0] == 200
        assert send(server, body(max_tokens=-1))[0] == 400
        assert send(server, body(prompt=5))[0] == 400
        assert send(server, body())[0] == 500
        assert send(server, body())[0] == 200
        assert server.completions_seen == 3


def test_missing_usage_frame_on_a_stream():
    with scripted({"faults": [{"kind": "no_usage", "requests": [1]}]}) as server:
        _, faulty = send(server, body(stream=True))
        _, clean = send(server, body(stream=True))
    assert faulty.done
    assert faulty.usage is None
    assert all(frame["choices"] for frame in faulty.frames)
    assert faulty.text == clean.text != ""
    assert clean.usage["completion_tokens"] == 6


def test_missing_usage_on_a_plain_call():
    with scripted({"faults": [{"kind": "no_usage", "requests": [2]}]}) as server:
        _, clean = send(server, body())
        _, faulty = send(server, body())
    assert "usage" in clean
    assert "usage" not in faulty
    assert faulty["choices"][0]["text"] == clean["choices"][0]["text"]


def test_stream_with_no_text():
    with scripted({"faults": [{"kind": "empty_stream", "requests": [1]}]}) as server:
        _, empty = send(server, body(stream=True))
        _, clean = send(server, body(stream=True))
    assert empty.done
    assert empty.text == ""
    assert empty.usage["completion_tokens"] == 0
    assert empty.usage["prompt_tokens"] == clean.usage["prompt_tokens"]
    assert clean.text != ""


def test_plain_call_with_no_text():
    with scripted({"faults": [{"kind": "empty_stream", "requests": [1]}]}) as server:
        _, empty = send(server, body())
    assert empty["choices"][0]["text"] == ""
    assert empty["usage"]["completion_tokens"] == 0


@pytest.mark.parametrize(("after_frames", "sent"), [(0, 0), (1, 1), (3, 3), (50, 6)])
def test_stream_cut_off_early(after_frames, sent):
    with scripted({"faults": [{"kind": "cut_stream", "requests": [1], "after_frames": after_frames}]}) as server:
        received = raw_exchange(server, body(stream=True))
        # The server keeps serving after the cut, and the next request is whole.
        status, clean = send(server, body(stream=True))
    head, _, rest = received.partition(b"\r\n\r\n")
    assert b"200 OK" in head.split(b"\r\n")[0]
    assert b"Transfer-Encoding: chunked" in head
    # No [DONE], no usage frame, and no closing zero-length chunk: the stream was cut, not ended.
    assert b"[DONE]" not in rest
    assert b'"usage": {' not in rest
    assert not rest.endswith(b"0\r\n\r\n")
    # Only text frames are sent before the cut, never the usage frame.
    assert rest.count(b"data: ") == sent
    assert status == 200 and clean.done and len(clean.text_frames) == 6


def test_plain_call_cut_off_early():
    with scripted({"faults": [{"kind": "cut_stream", "requests": [1]}]}) as server:
        received = raw_exchange(server, body())
    head, _, rest = received.partition(b"\r\n\r\n")
    length = int(next(line for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")).split()[1])
    # The header promises the whole body, and less arrives.
    assert 0 < len(rest) < length


# Timing: every delay is at least what the script says.


def arrival_times(server, payload):
    """Seconds from sending the request to each text frame, and to the end of the stream."""
    request = urllib.request.Request(
        server.url + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    frames = []
    with urllib.request.urlopen(request, timeout=10) as response:
        for raw in response:
            line = raw.decode().strip()
            if line.startswith("data: {") and '"choices": []' not in line:
                frames.append(time.monotonic() - start)
    return frames, time.monotonic() - start


def test_stream_timing_follows_the_script():
    with scripted({"ttft_ms": 100, "per_token_ms": 30}) as server:
        frames, _ = arrival_times(server, body(stream=True, max_tokens=5))
    assert len(frames) == 5
    for position, arrived in enumerate(frames):
        assert arrived >= 0.100 + position * 0.030


def test_slowdown_multiplies_every_delay():
    with scripted({"ttft_ms": 50, "per_token_ms": 20, "slowdown": 3}) as server:
        frames, _ = arrival_times(server, body(stream=True, max_tokens=4))
    for position, arrived in enumerate(frames):
        assert arrived >= 3 * (0.050 + position * 0.020)


def test_chunks_leave_when_their_last_token_is_ready():
    with scripted({"ttft_ms": 60, "per_token_ms": 25, "tokens_per_chunk": 3}) as server:
        frames, _ = arrival_times(server, body(stream=True, max_tokens=7))
    # Chunks hold tokens 0-2, 3-5 and 6.
    assert len(frames) == 3
    for arrived, last_token in zip(frames, [2, 5, 6], strict=True):
        assert arrived >= 0.060 + last_token * 0.025


def test_plain_call_waits_for_the_last_token():
    with scripted({"ttft_ms": 80, "per_token_ms": 20, "slowdown": 2}) as server:
        start = time.monotonic()
        status, _ = send(server, body(max_tokens=6))
        elapsed = time.monotonic() - start
    assert status == 200
    assert elapsed >= 2 * (0.080 + 5 * 0.020)


def test_stream_with_no_text_still_waits_for_the_first_token():
    with scripted({"ttft_ms": 120, "faults": [{"kind": "empty_stream", "requests": [1]}]}) as server:
        frames, _ = arrival_times(server, body(stream=True))
    assert len(frames) == 1
    assert frames[0] >= 0.120


def test_tokens_per_chunk_from_the_script():
    with scripted({"tokens_per_chunk": 4}) as server:
        _, streamed = send(server, body(stream=True, max_tokens=10))
    assert [len(frame["choices"][0]["text"].split()) for frame in streamed.text_frames] == [4, 4, 2]


# The command line.


def test_command_line_takes_a_script(tmp_path):
    path = tmp_path / "script.json"
    path.write_text(json.dumps({"faults": [{"kind": "http_500", "requests": [1]}]}))
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "bench" / "mock_server.py"), "--port", "0", "--script", str(path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        line = process.stdout.readline()
        url = line.split(" on ", 1)[1].split(",", 1)[0]
        assert url.startswith("http://127.0.0.1:")
        server = type("Running", (), {"url": url})()
        assert send(server, body())[0] == 500
        assert send(server, body())[0] == 200
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_command_line_refuses_a_bad_script(tmp_path):
    path = tmp_path / "script.json"
    path.write_text(json.dumps({"slowdown": 0}))
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "mock_server.py"), "--port", "0", "--script", str(path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "slowdown" in result.stderr
