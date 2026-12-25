"""A scripted stand-in for an inference engine, so tests run on CPU with no GPU and no network.

It speaks the part of the OpenAI completions API that the load generator and the correctness
client use. The output is not language. Each output token is a pure function of
(prompt, seed, position, sampling settings), so the same request always gets the same tokens, and
a client that compares outputs across runs has something exact to compare. A request with
"temperature" above 0 is sampled: its output also depends on temperature and top_p. A missing
temperature counts as 0 here (the OpenAI default is 1), so requests that do not send one keep the
output they had before slice 19. The seed changes greedy output too, which a real engine would
not do; that is stricter, since a client that loses the seed is caught either way.

With "stream": true the same tokens arrive as server-sent events, in the shape
internal/openai/stream.go parses: one "data:" frame per chunk of tokens, a last frame with the
usage when stream_options.include_usage is set, then "data: [DONE]".

"prompt" may also be a list of strings, answered as one choice per prompt with its "index".
"logprobs": N returns the token list of each choice, which is what the correctness suite hashes.

A script file can set timing (time to first token, time per token, a slowdown factor) and faults
on chosen requests: an HTTP 500, a missing usage frame, a stream with no text, or a stream cut off
early. It can also set a batch fault: output that changes from a chosen token position on when the
batch size or the number of requests in flight passes a limit, a restart fault: output that
depends on the server process (its `instance`) from a chosen position on, and a cold fault: the
first request a process serves differs from a chosen position on, and a neighbour fault: a
request served next to one with a different max_tokens differs from a chosen position on. The
script can also make the server drop the seed of sampled requests (drop_seed), like an engine
that ignores the per-request seed. The format is in the docstring of parse_script.

With self_warmup (--self-warmup) the mock acts like an SGLang server at start: it sends itself one
completion request (the text "The capital city of France is", temperature 0, max_tokens 8) and
answers /v1/models once that request has its number, so it is the first request of the process
and takes any cold fault. skip_warmup (--skip-server-warmup, the SGLang flag) turns that off. Plan
slice 23b.

Standard library only. It listens on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL = "mock-model"
DEFAULT_MAX_TOKENS = 16
WARMUP_HEADER = "X-Mock-Warmup"
WARMUP_BODY = {"prompt": "The capital city of France is", "max_tokens": 8, "temperature": 0}
WARMUP_WAIT_S = 10.0
DEFAULT_TOKENS_PER_CHUNK = 1
MAX_LOGPROBS = 20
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


class ScriptError(ValueError):
    """The script file cannot be used. The message says which field is wrong."""


FAULT_KINDS = ("http_500", "no_usage", "empty_stream", "cut_stream")
_SCRIPT_KEYS = {
    "ttft_ms",
    "per_token_ms",
    "slowdown",
    "tokens_per_chunk",
    "faults",
    "batch_fault",
    "restart_fault",
    "cold_fault",
    "neighbour_fault",
    "drop_seed",
}
_BATCH_FAULT_KEYS = {"from_position", "batch_size_above", "in_flight_above"}


@dataclass(frozen=True)
class Fault:
    """What one request gets instead of a normal answer."""

    kind: str
    after_frames: int = 1  # cut_stream only: text frames sent before the cut


@dataclass(frozen=True)
class BatchFault:
    """Output that changes from token position from_position on, when the batch is too big.

    The fault applies to a request whose prompt list is longer than batch_size_above, or that
    arrived while more than in_flight_above completion requests were being served, itself
    included. At least one of the two limits is set. It applies to every choice of that request.
    """

    from_position: int
    batch_size_above: int | None = None
    in_flight_above: int | None = None

    def applies(self, batch_size: int, in_flight: int) -> bool:
        if self.batch_size_above is not None and batch_size > self.batch_size_above:
            return True
        return self.in_flight_above is not None and in_flight > self.in_flight_above


@dataclass(frozen=True)
class Script:
    """Timing and faults for a mock server. The default script changes nothing."""

    ttft_s: float = 0.0
    per_token_s: float = 0.0
    slowdown: float = 1.0
    tokens_per_chunk: int | None = None
    faults: Mapping[int, Fault] = field(default_factory=dict)
    batch_fault: BatchFault | None = None
    restart_from: int | None = None  # restart_fault: output depends on the instance from here on
    cold_from: int | None = None  # cold_fault: the first request differs from here on
    neighbour_from: int | None = None  # neighbour_fault: differs next to another length from here on
    drop_seed: bool = False  # sampled requests get a fresh random seed instead of theirs

    def token_ready_s(self, position: int) -> float:
        """Seconds after the request arrived at which output token number `position` is ready."""
        return self.slowdown * (self.ttft_s + position * self.per_token_s)


def _script_number(container: dict, key: str, default: float, positive: bool = False) -> float:
    value = container.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ScriptError(f"{key} must be a number")
    if positive and value <= 0:
        raise ScriptError(f"{key} must be above 0")
    if value < 0:
        raise ScriptError(f"{key} must not be negative")
    return float(value)


def _script_count(container: dict, key: str, minimum: int, where: str = "") -> int:
    value = container[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ScriptError(f"{where}{key} must be an integer of at least {minimum}")
    return value


def parse_script(raw: object) -> Script:
    """Check a script and turn it into a Script.

    The script is a JSON object. Every key is optional:

        {
          "ttft_ms": 40,            time to the first output token
          "per_token_ms": 5,        time for each output token after the first
          "slowdown": 2.0,          multiplies both times, above 0
          "tokens_per_chunk": 2,    tokens in one stream frame
          "faults": [
            {"kind": "http_500", "requests": [2, 5]},
            {"kind": "no_usage", "requests": [3]},
            {"kind": "empty_stream", "requests": [4]},
            {"kind": "cut_stream", "requests": [6], "after_frames": 2}
          ],
          "batch_fault": {"from_position": 3, "batch_size_above": 4, "in_flight_above": 8},
          "restart_fault": {"from_position": 2},
          "cold_fault": {"from_position": 5},
          "neighbour_fault": {"from_position": 4},
          "drop_seed": true
        }

    Requests are numbered from 1 in the order the server accepts them. Only completion requests
    that pass the request checks get a number. One request gets at most one fault.

    http_500     an HTTP 500 with a JSON error, at once
    no_usage     the answer as usual, without the usage frame (or the usage field)
    empty_stream an answer with no text and completion_tokens 0
    cut_stream   after_frames text frames (default 1), then the connection is closed with no
                 [DONE] and no closing chunk. A plain call gets half of its body.

    batch_fault  every output token from from_position on is a different token from the clean
                 one, on a request whose prompt list has more than batch_size_above prompts, or
                 that arrived while more than in_flight_above completion requests were being
                 served (itself included). Set at least one limit. The count in flight is taken
                 when the request is accepted, so requests sent one at a time are always clean.
    restart_fault every output token from from_position on depends on the server's instance
                 number, so two processes with different instances disagree from there on, while
                 one process always gives the same output (vLLM 58899).
    cold_fault   the first completion request the process numbers gets output that differs from
                 the clean output from from_position on. Later requests are clean (vLLM 40896).
    neighbour_fault every output token from from_position on is a different token from the clean
                 one, on a request that arrived while another completion request with a
                 different max_tokens was being served. Requests of one length, alone or
                 together, are clean. This stands for output that depends on what else is in the
                 batch, not only on its size (slice 18b: background traffic of other lengths).
    drop_seed    true or false (default). When true, a request with temperature above 0 is served
                 with a fresh random seed in place of its own, so sampled output does not repeat.
                 Greedy requests keep their seed. This stands for an engine that drops the
                 per-request seed (SGLang 48474, slice 19).
    """
    if not isinstance(raw, dict):
        raise ScriptError("the script must be a JSON object")
    unknown = sorted(set(raw) - _SCRIPT_KEYS)
    if unknown:
        raise ScriptError(f"unknown script keys: {', '.join(unknown)}")

    tokens_per_chunk = None
    if "tokens_per_chunk" in raw:
        tokens_per_chunk = _script_count(raw, "tokens_per_chunk", 1)

    faults: dict[int, Fault] = {}
    entries = raw.get("faults", [])
    if not isinstance(entries, list):
        raise ScriptError("faults must be a list")
    for number, entry in enumerate(entries, start=1):
        where = f"fault {number}: "
        if not isinstance(entry, dict):
            raise ScriptError(f"{where}must be a JSON object")
        kind = entry.get("kind")
        if kind not in FAULT_KINDS:
            raise ScriptError(f"{where}kind must be one of {', '.join(FAULT_KINDS)}")
        allowed = {"kind", "requests"} | ({"after_frames"} if kind == "cut_stream" else set())
        unknown = sorted(set(entry) - allowed)
        if unknown:
            raise ScriptError(f"{where}unknown keys for {kind}: {', '.join(unknown)}")
        requests = entry.get("requests")
        if not isinstance(requests, list) or not requests:
            raise ScriptError(f"{where}requests must be a list of request numbers")
        after_frames = _script_count(entry, "after_frames", 0, where) if "after_frames" in entry else 1
        for request in requests:
            if isinstance(request, bool) or not isinstance(request, int) or request < 1:
                raise ScriptError(f"{where}request numbers must be integers of at least 1")
            if request in faults:
                raise ScriptError(f"{where}request {request} already has a fault")
            faults[request] = Fault(kind=kind, after_frames=after_frames)

    return Script(
        ttft_s=_script_number(raw, "ttft_ms", 0) / 1000,
        per_token_s=_script_number(raw, "per_token_ms", 0) / 1000,
        slowdown=_script_number(raw, "slowdown", 1, positive=True),
        tokens_per_chunk=tokens_per_chunk,
        faults=faults,
        batch_fault=_parse_batch_fault(raw["batch_fault"]) if "batch_fault" in raw else None,
        restart_from=_parse_position_fault(raw, "restart_fault"),
        cold_from=_parse_position_fault(raw, "cold_fault"),
        neighbour_from=_parse_position_fault(raw, "neighbour_fault"),
        drop_seed=_parse_flag(raw, "drop_seed"),
    )


def _parse_flag(raw: dict, key: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        raise ScriptError(f"{key} must be true or false")
    return value


def _parse_position_fault(raw: dict, key: str) -> int | None:
    """from_position of a fault that has nothing else to set, or None when the script has no such fault."""
    if key not in raw:
        return None
    entry, where = raw[key], f"{key}: "
    if not isinstance(entry, dict):
        raise ScriptError(f"{where}must be a JSON object")
    unknown = sorted(set(entry) - {"from_position"})
    if unknown:
        raise ScriptError(f"{where}unknown keys: {', '.join(unknown)}")
    if "from_position" not in entry:
        raise ScriptError(f"{where}from_position is required")
    return _script_count(entry, "from_position", 0, where)


def _parse_batch_fault(entry: object) -> BatchFault:
    where = "batch_fault: "
    if not isinstance(entry, dict):
        raise ScriptError(f"{where}must be a JSON object")
    unknown = sorted(set(entry) - _BATCH_FAULT_KEYS)
    if unknown:
        raise ScriptError(f"{where}unknown keys: {', '.join(unknown)}")
    if "from_position" not in entry:
        raise ScriptError(f"{where}from_position is required")
    limits = {
        key: _script_count(entry, key, 1, where) for key in ("batch_size_above", "in_flight_above") if key in entry
    }
    if not limits:
        raise ScriptError(f"{where}set batch_size_above, in_flight_above or both")
    return BatchFault(from_position=_script_count(entry, "from_position", 0, where), **limits)


def load_script(path) -> Script:
    """Read and check a script file."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except ValueError as error:
        raise ScriptError(f"{path} is not valid JSON: {error}") from error
    return parse_script(raw)


def _sleep_until(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)


def generate_tokens(
    prompt: str,
    seed: int,
    count: int,
    diverge_from: int | None = None,
    restart_from: int | None = None,
    instance: int = 0,
    sampling: str = "",
) -> list[str]:
    """The output tokens for a request. A pure function of (prompt, seed, position, sampling).

    sampling is "" for a greedy request and describes temperature and top_p for a sampled one
    (sampling_key), so greedy output is the same as before sampling settings existed.

    With diverge_from set, every token from that position on is a different token from the clean
    one, still a pure function of the same inputs. That is the output of the batch and cold faults.

    With restart_from set, every token from that position on is moved by a step that depends only
    on `instance`, so two instances whose numbers differ modulo len(VOCAB) - 1 disagree at every
    such position. That is the output of the restart fault.
    """
    tokens = []
    for position in range(count):
        key = f"{seed}\x00{position}\x00{prompt}" + (f"\x00{sampling}" if sampling else "")
        digest = hashlib.sha256(key.encode()).digest()
        index = int.from_bytes(digest[:8], "big") % len(VOCAB)
        if diverge_from is not None and position >= diverge_from:
            # A step of 1 to len(VOCAB) - 1 words never lands on the clean word.
            index = (index + 1 + int.from_bytes(digest[8:16], "big") % (len(VOCAB) - 1)) % len(VOCAB)
        if restart_from is not None and position >= restart_from:
            index = (index + 1 + instance % (len(VOCAB) - 1)) % len(VOCAB)
        tokens.append(" " + VOCAB[index])
    return tokens


def token_logprob(prompt: str, seed: int, position: int, token: str) -> float:
    """A made-up log probability for one output token, between -4 and 0. Pure, like the tokens."""
    digest = hashlib.sha256(f"logprob\x00{seed}\x00{position}\x00{token}\x00{prompt}".encode()).digest()
    return -round(int.from_bytes(digest[:2], "big") / 65535 * 4, 4)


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


def _float(body: dict, key: str, default: float) -> float:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BadRequest(f"{key} must be a number")
    return float(value)


def sampling_key(temperature: float, top_p: float) -> str:
    """The sampling part of the token function: "" when greedy, else temperature and top_p."""
    return "" if temperature == 0 else f"temperature={temperature!r} top_p={top_p!r}"


def _boolean(container: dict, key: str) -> bool:
    value = container.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise BadRequest(f"{key} must be true or false")
    return value


@dataclass(frozen=True)
class Completion:
    """One checked /v1/completions request, with the output it gets: one token tuple per prompt."""

    request_id: str
    created: int
    model: str
    prompts: tuple[str, ...]
    seed: int
    max_tokens: int
    outputs: tuple[tuple[str, ...], ...]
    stream: bool
    include_usage: bool
    logprobs: int | None = None
    sampling: str = ""  # sampling_key: "" for a greedy request

    @property
    def tokens(self) -> tuple[str, ...]:
        """The output of a request with one prompt, the only kind that may stream."""
        if len(self.outputs) != 1:
            raise ValueError("tokens is only defined for a request with one prompt")
        return self.outputs[0]

    def with_outputs(
        self,
        diverge_from: int | None = None,
        empty: bool = False,
        restart_from: int | None = None,
        instance: int = 0,
    ) -> Completion:
        """The same request with its output made again: changed by the faults, or empty."""
        outputs = tuple(
            ()
            if empty
            else tuple(
                generate_tokens(prompt, self.seed, self.max_tokens, diverge_from, restart_from, instance, self.sampling)
            )
            for prompt in self.prompts
        )
        return replace(self, outputs=outputs)

    @property
    def usage(self) -> dict:
        prompt_tokens = sum(count_prompt_tokens(prompt) for prompt in self.prompts)
        completion_tokens = sum(len(output) for output in self.outputs)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    def logprobs_for(self, index: int, start: int, end: int) -> dict | None:
        """The token list of choice `index` for output positions start to end, or None if not asked.

        Offsets count characters from the start of the whole output text, as in the OpenAI API.
        The mock has no alternatives, so each top_logprobs entry holds only the chosen token.
        """
        if self.logprobs is None:
            return None
        output, prompt = self.outputs[index], self.prompts[index]
        tokens = list(output[start:end])
        values = [token_logprob(prompt, self.seed, start + n, token) for n, token in enumerate(tokens)]
        offset = sum(len(token) for token in output[:start])
        offsets = []
        for token in tokens:
            offsets.append(offset)
            offset += len(token)
        top = [{token: value} for token, value in zip(tokens, values, strict=True)] if self.logprobs > 0 else None
        return {"tokens": tokens, "token_logprobs": values, "top_logprobs": top, "text_offset": offsets}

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
        if not prompt:
            raise BadRequest("a prompt list must not be empty")
        if not all(isinstance(item, str) for item in prompt):
            raise BadRequest("every prompt in a list must be a string (token id lists are not supported)")
        prompts = tuple(prompt)
    elif isinstance(prompt, str):
        prompts = (prompt,)
    else:
        raise BadRequest("prompt must be a string or a list of strings")
    max_tokens = _integer(body, "max_tokens", DEFAULT_MAX_TOKENS, minimum=0)
    seed = _integer(body, "seed", 0)
    temperature = _float(body, "temperature", 0.0)
    if not temperature >= 0 or temperature == float("inf"):
        raise BadRequest("temperature must be a finite number of at least 0")
    top_p = _float(body, "top_p", 1.0)
    if not 0 < top_p <= 1:
        raise BadRequest("top_p must be above 0 and at most 1")
    logprobs = None
    if body.get("logprobs") is not None:
        logprobs = _integer(body, "logprobs", 0, minimum=0)
        if logprobs > MAX_LOGPROBS:
            raise BadRequest(f"logprobs must be at most {MAX_LOGPROBS}")

    stream = _boolean(body, "stream")
    include_usage = False
    options = body.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            raise BadRequest("stream_options must be a JSON object")
        if not stream:
            raise BadRequest("stream_options is only allowed when stream is true")
        include_usage = _boolean(options, "include_usage")
    if stream and isinstance(prompt, list):
        raise BadRequest("a list of prompts with stream true is not supported by this mock")

    id_text = prompt if isinstance(prompt, str) else json.dumps(prompt)
    request_id = hashlib.sha256(f"{seed}\x00{max_tokens}\x00{id_text}".encode()).hexdigest()[:16]
    completion = Completion(
        request_id=f"cmpl-mock-{request_id}",
        created=int(time.time()),
        model=body.get("model") or model,
        prompts=prompts,
        seed=seed,
        max_tokens=max_tokens,
        outputs=(),
        stream=stream,
        include_usage=include_usage,
        logprobs=logprobs,
        sampling=sampling_key(temperature, top_p),
    )
    return completion.with_outputs()


def _choice(index: int, text: str, logprobs: dict | None, finish_reason: str | None) -> dict:
    return {"index": index, "text": text, "logprobs": logprobs, "finish_reason": finish_reason}


def plain_response(completion: Completion) -> dict:
    """The whole output in one JSON body, for a request without streaming. One choice per prompt."""
    # The mock never stops early, like an engine run with ignore_eos.
    choices = [
        _choice(index, "".join(output), completion.logprobs_for(index, 0, len(output)), "length")
        for index, output in enumerate(completion.outputs)
    ]
    return {**completion.envelope(), "choices": choices, "usage": completion.usage}


def stream_frames(completion: Completion, tokens_per_chunk: int = DEFAULT_TOKENS_PER_CHUNK) -> list[dict]:
    """The data frames of a streamed response, in order, without the closing [DONE].

    Each text frame carries up to tokens_per_chunk tokens, and the last one carries the finish
    reason. When the client asked for usage, text frames say "usage": null and one more frame,
    with no choices, reports it.
    """
    tokens = completion.tokens
    starts = list(range(0, len(tokens), tokens_per_chunk)) or [0]
    # With no tokens one empty frame still closes the choice.
    frames = []
    for number, start in enumerate(starts, start=1):
        end = start + tokens_per_chunk
        logprobs = completion.logprobs_for(0, start, end)
        finish = "length" if number == len(starts) else None
        frame = {**completion.envelope(), "choices": [_choice(0, "".join(tokens[start:end]), logprobs, finish)]}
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

    def _send_plain(self, completion: Completion, fault: Fault | None, arrived: float) -> None:
        script = self.server.script
        # A batch answers when the last token of its longest output is ready.
        longest = max(len(output) for output in completion.outputs)
        _sleep_until(arrived + script.token_ready_s(max(longest - 1, 0)))
        payload = plain_response(completion)
        if fault is not None and fault.kind == "no_usage":
            del payload["usage"]
        if fault is None or fault.kind != "cut_stream":
            self._send_json(200, payload)
            return
        # The header promises the whole body, half of it is sent, and the connection is closed.
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data[: len(data) // 2])
        self.close_connection = True

    def _send_stream(self, completion: Completion, fault: Fault | None, arrived: float) -> None:
        script = self.server.script
        frames = stream_frames(completion, self.server.tokens_per_chunk)
        # When each text frame may leave: when the last token it carries is ready.
        ready, last_token = [], -1
        for frame in frames:
            if frame["choices"]:
                last_token += len(frame["choices"][0]["text"].split())
                ready.append(arrived + script.token_ready_s(max(last_token, 0)))
        if fault is not None and fault.kind == "no_usage":
            frames = [frame for frame in frames if frame["choices"]]
        cut = fault is not None and fault.kind == "cut_stream"
        if cut:
            frames = [frame for frame in frames if frame["choices"]][: fault.after_frames]
        events = [sse_event(json.dumps(frame)) for frame in frames]
        if not cut:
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
            for number, event in enumerate(events):
                if number < len(ready):
                    _sleep_until(ready[number])
                # One write per event, so a client sees each frame as it is sent.
                self.wfile.write(b"%x\r\n%s\r\n" % (len(event), event) if chunked else event)
                self.wfile.flush()
            if cut:
                # No [DONE] and no closing chunk: the client sees the stream end too soon.
                self.close_connection = True
            elif chunked:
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
            # Like SGLang: /v1/models answers while the warm-up request is still being served.
            self.server.warmup_numbered.wait(timeout=WARMUP_WAIT_S)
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
        arrived = time.monotonic()
        number, in_flight, mixed = self.server.accept_request(completion.max_tokens)
        if self.headers.get(WARMUP_HEADER):
            self.server.warmup_numbered.set()
        try:
            script = self.server.script
            if script.drop_seed and completion.sampling:
                completion = replace(completion, seed=secrets.randbits(63)).with_outputs()
            fault = script.faults.get(number)
            if fault is not None and fault.kind == "http_500":
                self._send_error(500, "scripted fault: http_500")
                return
            starts = []
            batch = script.batch_fault
            if batch is not None and batch.applies(len(completion.prompts), in_flight):
                starts.append(batch.from_position)
            if script.cold_from is not None and number == 1:
                starts.append(script.cold_from)
            if script.neighbour_from is not None and mixed:
                starts.append(script.neighbour_from)
            if starts or script.restart_from is not None:
                completion = completion.with_outputs(
                    diverge_from=min(starts) if starts else None,
                    restart_from=script.restart_from,
                    instance=self.server.instance,
                )
            if fault is not None and fault.kind == "empty_stream":
                completion = completion.with_outputs(empty=True)
            if completion.stream:
                self._send_stream(completion, fault, arrived)
            else:
                self._send_plain(completion, fault, arrived)
        finally:
            self.server.finish_request_count(completion.max_tokens)


class _Server(ThreadingHTTPServer):
    # The socketserver default backlog is 5, which resets connections of a burst of 32 requests
    # (slice 17). Engine servers listen with a far larger backlog, so the mock does too.
    request_queue_size = 256


class MockServer:
    """The mock on a background thread. Use it as a context manager in tests.

    Port 0 asks the operating system for a free port, which is what tests should use.
    tokens_per_chunk is how many tokens one stream frame carries. It can come from the script
    instead, but not from both. script sets timing and faults, see parse_script. instance stands
    for the server process: the restart fault makes output depend on it. A new server gets a
    random instance unless one is given, so two servers act like two processes. self_warmup makes
    the server send itself one request when it starts, as SGLang does, unless skip_warmup is set.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        port: int = 0,
        tokens_per_chunk: int | None = None,
        script: Script | None = None,
        instance: int | None = None,
        self_warmup: bool = False,
        skip_warmup: bool = False,
    ):
        script = script or Script()
        if instance is None:
            instance = secrets.randbelow(2**31)
        if isinstance(instance, bool) or not isinstance(instance, int) or instance < 0:
            raise ValueError("instance must be an integer of at least 0")
        if tokens_per_chunk is not None and script.tokens_per_chunk is not None:
            raise ValueError("tokens_per_chunk is set both here and in the script")
        if tokens_per_chunk is None:
            tokens_per_chunk = script.tokens_per_chunk or DEFAULT_TOKENS_PER_CHUNK
        if isinstance(tokens_per_chunk, bool) or not isinstance(tokens_per_chunk, int) or tokens_per_chunk < 1:
            raise ValueError("tokens_per_chunk must be an integer of at least 1")
        self._httpd = _Server(("127.0.0.1", port), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.model = model
        self._httpd.tokens_per_chunk = tokens_per_chunk
        self._httpd.script = script
        self._httpd.instance = instance
        self._httpd.completions_seen = 0
        self._httpd.in_flight = 0
        lengths: Counter[int] = Counter()  # max_tokens of the requests in flight
        lock = threading.Lock()

        def accept_request(max_tokens: int) -> tuple[int, int, bool]:
            """Number a checked completion request.

            Returns its number, the requests in flight now (itself included), and whether another
            request in flight has a different max_tokens (for the neighbour fault).
            """
            with lock:
                self._httpd.completions_seen += 1
                self._httpd.in_flight += 1
                mixed = any(length != max_tokens for length, count in lengths.items() if count > 0)
                lengths[max_tokens] += 1
                return self._httpd.completions_seen, self._httpd.in_flight, mixed

        def finish_request_count(max_tokens: int) -> None:
            with lock:
                self._httpd.in_flight -= 1
                lengths[max_tokens] -= 1

        self._httpd.accept_request = accept_request
        self._httpd.finish_request_count = finish_request_count
        self._thread: threading.Thread | None = None
        self._warmup_due = self_warmup and not skip_warmup
        self._httpd.warmup_numbered = threading.Event()
        self._warmup_done = threading.Event()
        if not self._warmup_due:
            self._httpd.warmup_numbered.set()
            self._warmup_done.set()

    def _send_warmup(self) -> None:
        """The request SGLang sends itself after it starts. A failure only ends the wait for it."""
        body = json.dumps({"model": self._httpd.model, **WARMUP_BODY}).encode()
        headers = {"Content-Type": "application/json", WARMUP_HEADER: "1"}
        request = urllib.request.Request(f"{self.url}/v1/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=WARMUP_WAIT_S) as response:
                response.read()
        except OSError:
            pass
        finally:
            self._httpd.warmup_numbered.set()
            self._warmup_done.set()

    def wait_for_warmup(self, timeout: float | None = None) -> bool:
        """True once the warm-up request has been answered, or at once when none is due."""
        return self._warmup_done.wait(timeout)

    @property
    def completions_seen(self) -> int:
        """Completion requests that passed the checks and got a number, so far."""
        return self._httpd.completions_seen

    @property
    def instance(self) -> int:
        """The number that stands for this server process (see the restart fault)."""
        return self._httpd.instance

    @property
    def in_flight(self) -> int:
        """Completion requests being served right now."""
        return self._httpd.in_flight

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
        self._start_warmup()
        return self

    def _start_warmup(self) -> None:
        if self._warmup_due:
            threading.Thread(target=self._send_warmup, daemon=True).start()

    def stop(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=5)
            self._thread = None
        self._httpd.server_close()

    def serve_forever(self) -> None:
        self._start_warmup()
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
        default=None,
        help=f"tokens in one stream frame, at least 1 (default {DEFAULT_TOKENS_PER_CHUNK})",
    )
    ap.add_argument("--script", help="JSON file with timing and faults, see parse_script")
    ap.add_argument("--instance", type=int, default=None, help="process number for the restart fault (default random)")
    ap.add_argument("--self-warmup", action="store_true", help="send itself one request at start, as SGLang does")
    ap.add_argument("--skip-server-warmup", action="store_true", help="do not send that request (the SGLang flag)")
    args = ap.parse_args()
    if args.tokens_per_chunk is not None and args.tokens_per_chunk < 1:
        ap.error("--tokens-per-chunk must be at least 1")
    try:
        script = load_script(args.script) if args.script else Script()
        server = MockServer(
            model=args.model,
            port=args.port,
            tokens_per_chunk=args.tokens_per_chunk,
            script=script,
            instance=args.instance,
            self_warmup=args.self_warmup,
            skip_warmup=args.skip_server_warmup,
        )
    except (OSError, ValueError) as error:
        print(f"mock_server: {error}", file=sys.stderr)
        sys.exit(2)
    print(f"mock inference server on {server.url}, model {args.model}. Ctrl-C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
