"""A scripted stand-in for an inference engine, so tests run on CPU with no GPU and no network.

It speaks the part of the OpenAI completions API that the load generator and the correctness
client use. The output is not language. Each output token is a pure function of
(prompt, seed, position), so the same request always gets the same tokens, and a client that
compares outputs across runs has something exact to compare.

With "stream": true the same tokens arrive as server-sent events, in the shape
internal/openai/stream.go parses: one "data:" frame per chunk of tokens, a last frame with the
usage when stream_options.include_usage is set, then "data: [DONE]".

Standard library only. It listens on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL = "mock-model"
DEFAULT_MAX_TOKENS = 16
DEFAULT_TOKENS_PER_CHUNK = 1
MAX_BODY_BYTES = 8 * 1024 * 1024

# Short common words. Every mock token is one of these with a leading space, so a test can
# count tokens by splitting the text.
VOCAB = (
    "time year people way day man thing woman life child world school state family student "
    "group country problem hand part place case week company system program question work "
    "number night point home water room mother area money story fact month lot right study "
    "book eye job word business issue side kind head house service friend father power hour"
).split()


class BadRequest(Exception):
    """The request body cannot be served. Becomes an HTTP 400 with this message."""


def generate_tokens(prompt: str, seed: int, count: int) -> list[str]:
    """The output tokens for a request. A pure function of (prompt, seed, position)."""
    tokens = []
    for position in range(count):
        digest = hashlib.sha256(f"{seed}\x00{position}\x00{prompt}".encode()).digest()
        tokens.append(" " + VOCAB[int.from_bytes(digest[:8], "big") % len(VOCAB)])
    return tokens


def count_prompt_tokens(prompt: str) -> int:
    """The mock's tokenizer: one token per whitespace-separated word."""
    return len(prompt.split())


def _integer(body: dict, key: str, default: int, minimum: int | None = None) -> int:
    value = body.get(key, default)
    # bool is a subclass of int in Python, and "max_tokens": true is not a number.
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadRequest(f"{key} must be an integer")
    if minimum is not None and value < minimum:
        raise BadRequest(f"{key} must be at least {minimum}")
    return value


def _boolean(container: dict, key: str) -> bool:
    value = container.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise BadRequest(f"{key} must be true or false")
    return value


@dataclass(frozen=True)
class Completion:
    """One checked /v1/completions request, with the output it gets."""

    request_id: str
    created: int
    model: str
    tokens: tuple[str, ...]
    prompt_tokens: int
    stream: bool
    include_usage: bool

    @property
    def usage(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": len(self.tokens),
            "total_tokens": self.prompt_tokens + len(self.tokens),
        }

    def envelope(self) -> dict:
        """The fields that a plain response and every stream frame share."""
        return {"id": self.request_id, "object": "text_completion", "created": self.created, "model": self.model}


def parse_request(body: object, model: str = DEFAULT_MODEL) -> Completion:
    """Check one /v1/completions request body and work out its output."""
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    if "prompt" not in body:
        raise BadRequest("prompt is required")
    prompt = body["prompt"]
    if isinstance(prompt, list):
        raise BadRequest("a list of prompts is not supported by this mock yet")
    if not isinstance(prompt, str):
        raise BadRequest("prompt must be a string")
    max_tokens = _integer(body, "max_tokens", DEFAULT_MAX_TOKENS, minimum=0)
    seed = _integer(body, "seed", 0)

    stream = _boolean(body, "stream")
    include_usage = False
    options = body.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            raise BadRequest("stream_options must be a JSON object")
        if not stream:
            raise BadRequest("stream_options is only allowed when stream is true")
        include_usage = _boolean(options, "include_usage")

    request_id = hashlib.sha256(f"{seed}\x00{max_tokens}\x00{prompt}".encode()).hexdigest()[:16]
    return Completion(
        request_id=f"cmpl-mock-{request_id}",
        created=int(time.time()),
        model=body.get("model") or model,
        tokens=tuple(generate_tokens(prompt, seed, max_tokens)),
        prompt_tokens=count_prompt_tokens(prompt),
        stream=stream,
        include_usage=include_usage,
    )


def _choice(text: str, finish_reason: str | None) -> dict:
    return {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}


def plain_response(completion: Completion) -> dict:
    """The whole output in one JSON body, for a request without streaming."""
    # The mock never stops early, like an engine run with ignore_eos.
    return {
        **completion.envelope(),
        "choices": [_choice("".join(completion.tokens), "length")],
        "usage": completion.usage,
    }


def stream_frames(completion: Completion, tokens_per_chunk: int = DEFAULT_TOKENS_PER_CHUNK) -> list[dict]:
    """The data frames of a streamed response, in order, without the closing [DONE].

    Each text frame carries up to tokens_per_chunk tokens, and the last one carries the finish
    reason. When the client asked for usage, text frames say "usage": null and one more frame,
    with no choices, reports it.
    """
    tokens = completion.tokens
    chunks = [tokens[i : i + tokens_per_chunk] for i in range(0, len(tokens), tokens_per_chunk)]
    # With no tokens one empty frame still closes the choice.
    chunks = chunks or [()]
    frames = []
    for number, chunk in enumerate(chunks, start=1):
        frame = {
            **completion.envelope(),
            "choices": [_choice("".join(chunk), "length" if number == len(chunks) else None)],
        }
        if completion.include_usage:
            frame["usage"] = None
        frames.append(frame)
    if completion.include_usage:
        frames.append({**completion.envelope(), "choices": [], "usage": completion.usage})
    return frames


def sse_event(payload: str) -> bytes:
    """One server-sent event: a data line and the blank line that ends the event."""
    return f"data: {payload}\n\n".encode()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002 - the name is set by the base class
        pass  # a test run should not print one line per request

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": {"message": message, "type": "mock_error", "code": status}})

    def _send_stream(self, completion: Completion) -> None:
        events = [sse_event(json.dumps(frame)) for frame in stream_frames(completion, self.server.tokens_per_chunk)]
        events.append(sse_event("[DONE]"))
        # The length is not known up front, so HTTP/1.1 gets chunked transfer encoding and the
        # connection stays usable. HTTP/1.0 has no chunks: the end of the stream is the close.
        chunked = self.request_version != "HTTP/1.0"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        try:
            for event in events:
                # One write per event, so a client sees each frame as it is sent.
                self.wfile.write(b"%x\r\n%s\r\n" % (len(event), event) if chunked else event)
                self.wfile.flush()
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            # The client went away in the middle of the stream. Nothing is left to tell it.
            self.close_connection = True

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as error:
            raise BadRequest("Content-Length is not a number") from error
        if length < 0:
            raise BadRequest("Content-Length is negative")
        if length > MAX_BODY_BYTES:
            raise BadRequest("the request body is too large")
        return self.rfile.read(length)

    def do_GET(self):  # noqa: N802 - the name is set by the base class
        if self.path == "/v1/models":
            model = self.server.model
            self._send_json(200, {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "mock"}]})
            return
        self._send_error(404, f"no such path: GET {self.path}")

    def do_POST(self):  # noqa: N802 - the name is set by the base class
        try:
            raw = self._read_body()
        except BadRequest as error:
            # The body was not read, so the connection cannot be reused.
            self.close_connection = True
            self._send_error(400, str(error))
            return
        if self.path != "/v1/completions":
            self._send_error(404, f"no such path: POST {self.path}")
            return
        try:
            try:
                body = json.loads(raw)
            except ValueError as error:
                raise BadRequest(f"the request body is not valid JSON: {error}") from error
            completion = parse_request(body, self.server.model)
        except BadRequest as error:
            self._send_error(400, str(error))
            return
        if completion.stream:
            self._send_stream(completion)
        else:
            self._send_json(200, plain_response(completion))


class MockServer:
    """The mock on a background thread. Use it as a context manager in tests.

    Port 0 asks the operating system for a free port, which is what tests should use.
    tokens_per_chunk is how many tokens one stream frame carries.
    """

    def __init__(self, model: str = DEFAULT_MODEL, port: int = 0, tokens_per_chunk: int = DEFAULT_TOKENS_PER_CHUNK):
        if isinstance(tokens_per_chunk, bool) or not isinstance(tokens_per_chunk, int) or tokens_per_chunk < 1:
            raise ValueError("tokens_per_chunk must be an integer of at least 1")
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.model = model
        self._httpd.tokens_per_chunk = tokens_per_chunk
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> MockServer:
        # The short poll interval keeps stop() quick, which matters with one server per test.
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=5)
            self._thread = None
        self._httpd.server_close()

    def serve_forever(self) -> None:
        try:
            self._httpd.serve_forever()
        finally:
            self._httpd.server_close()

    def __enter__(self) -> MockServer:
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000, help="port on 127.0.0.1, 0 picks a free one")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model name to report")
    ap.add_argument(
        "--tokens-per-chunk",
        type=int,
        default=DEFAULT_TOKENS_PER_CHUNK,
        help="tokens in one stream frame, at least 1",
    )
    args = ap.parse_args()
    if args.tokens_per_chunk < 1:
        ap.error("--tokens-per-chunk must be at least 1")

    server = MockServer(model=args.model, port=args.port, tokens_per_chunk=args.tokens_per_chunk)
    print(f"mock inference server on {server.url}, model {args.model}. Ctrl-C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
