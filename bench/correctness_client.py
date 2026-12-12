"""Correctness suite, part two: the client and its reference pass.

The reference pass sends every prompt of a pinned prompt set alone: one prompt per request and one
request in flight. For each prompt it records the output tokens, their hash, the text and its
hash, and the logprob of each chosen token as the engine returned it. Later passes (other batch
sizes, other numbers of requests in flight) are compared with this one.

Token hashes are the pass or fail test. Logprobs are recorded because in vLLM 40896 and 54487 the
tokens matched while the logprobs did not, so a comparison reports the largest logprob gap next to
the hash verdict. A request that fails is recorded with status "failed", the error, and null in
every output field, so it can never be counted as a match.

The request is a plain (not streamed) POST to /v1/completions, the OpenAI completions API that
vLLM, SGLang and bench/mock_server.py serve:

    {"model": ..., "prompt": "<one prompt>", "max_tokens": N, "temperature": T, "seed": S,
     "logprobs": 1, "stream": false}

Result file format "correctness-result-v1" (one JSON object):

    format       "correctness-result-v1"
    pass         "reference"
    condition    {"batch_size": 1, "in_flight": 1}
    prompt_set   correctness.prompt_set_record: name, path, sha256, count
    settings     {"model", "max_tokens", "temperature", "seed"}
    engine       {"name", "version", "mode"} as given by the caller, null when not given
    started_at   UTC time the pass started, ISO 8601, or null
    finished_at  UTC time the pass ended, ISO 8601, or null
    summary      {"prompts", "ok", "failed"}
    records      one per prompt, in prompt set order:
                 id, bucket, status ("ok" or "failed"), error (null when ok),
                 tokens (token strings), token_count, token_hash (correctness.hash_tokens),
                 text, text_hash (correctness.hash_text), logprobs (one number or null per
                 token), finish_reason, prompt_tokens (usage.prompt_tokens as the engine
                 reports it, null when missing; a missing count is not a failure)

Command:

    python bench/correctness_client.py reference --url http://127.0.0.1:8000 --model MODEL \\
        --max-tokens 64 --seed 0 --engine vllm --engine-version 0.20.2 --mode default \\
        --out results/correctness/<name>.json

The file is written even when a request failed. The exit code is 0 when every request succeeded
and 1 otherwise.

Standard library only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import correctness

FORMAT = "correctness-result-v1"
DEFAULT_TIMEOUT_S = 120.0
_OUTPUT_FIELDS = (
    "tokens",
    "token_count",
    "token_hash",
    "text",
    "text_hash",
    "logprobs",
    "finish_reason",
    "prompt_tokens",
)


@dataclass(frozen=True)
class Settings:
    """The sampling settings every request of a pass uses. Greedy by default."""

    model: str
    max_tokens: int
    temperature: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("model must be a non-empty string")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("max_tokens must be an integer of at least 1")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, int | float):
            raise ValueError("temperature must be a number")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be a finite number of at least 0")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")

    def record(self) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": float(self.temperature),
            "seed": self.seed,
        }


def request_body(prompt: str, settings: Settings) -> dict:
    """The body of one request: one prompt, the pass settings, one logprob per token, no stream."""
    return {
        "model": settings.model,
        "prompt": prompt,
        "max_tokens": settings.max_tokens,
        "temperature": float(settings.temperature),
        "seed": settings.seed,
        "logprobs": 1,
        "stream": False,
    }


# Records


def _base(prompt: correctness.Prompt) -> dict:
    return {"id": prompt.id, "bucket": prompt.bucket}


def failed_record(prompt: correctness.Prompt, error: str) -> dict:
    """A request that gave no usable output. Every output field is null, so it never matches."""
    return {**_base(prompt), "status": "failed", "error": error, **dict.fromkeys(_OUTPUT_FIELDS)}


class _Shape(Exception):
    pass


def _parse_choice(response: object) -> tuple[str, list[str], list[float | None], object]:
    if not isinstance(response, dict) or not isinstance(response.get("choices"), list):
        raise _Shape("no choices list in the response")
    choices = response["choices"]
    if len(choices) != 1:
        raise _Shape(f"expected one choice, got {len(choices)}")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise _Shape("the choice is not a JSON object")
    text = choice.get("text")
    if not isinstance(text, str):
        raise _Shape("text must be a string")
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict):
        raise _Shape("no logprobs in the choice")
    tokens = logprobs.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise _Shape("logprobs.tokens must be a list of strings")
    values = logprobs.get("token_logprobs")
    if not isinstance(values, list):
        raise _Shape("token_logprobs must be a list")
    if len(values) != len(tokens):
        raise _Shape(f"token_logprobs has {len(values)} values for {len(tokens)} tokens")
    for value in values:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)):
            raise _Shape("token_logprobs must be numbers or null")
    return text, tokens, [None if v is None else float(v) for v in values], choice.get("finish_reason")


def _prompt_tokens(response: dict) -> int | None:
    """usage.prompt_tokens as the engine reports it, or None when it is missing or not a count."""
    usage = response.get("usage")
    value = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def record_from_response(prompt: correctness.Prompt, response: object) -> dict:
    """The record of one prompt from a parsed response body. A body in the wrong shape is a failure."""
    try:
        text, tokens, values, finish_reason = _parse_choice(response)
        token_hash = correctness.hash_tokens(tokens)
        text_hash = correctness.hash_text(text)
    except (_Shape, ValueError, TypeError) as error:
        return failed_record(prompt, f"bad response: {error}")
    return {
        **_base(prompt),
        "status": "ok",
        "error": None,
        "tokens": tokens,
        "token_count": len(tokens),
        "token_hash": token_hash,
        "text": text,
        "text_hash": text_hash,
        "logprobs": values,
        "finish_reason": finish_reason,
        "prompt_tokens": _prompt_tokens(response),
    }


# Sending


def send(url: str, body: dict, timeout: float = DEFAULT_TIMEOUT_S) -> object:
    """POST one body to <url>/v1/completions and return the parsed JSON. Raises on any failure."""
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _describe(error: BaseException) -> str:
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = error.read(300).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - the status is what matters, the body is a courtesy
            detail = ""
        return f"HTTP {error.code}: {detail}".strip()
    if isinstance(error, urllib.error.URLError):
        return f"connection failed: {error.reason}"
    if isinstance(error, json.JSONDecodeError):
        return f"the response is not valid JSON: {error.msg}"
    return f"{type(error).__name__}: {error}"


def reference_pass(
    url: str,
    prompts: Sequence[correctness.Prompt],
    settings: Settings,
    timeout: float = DEFAULT_TIMEOUT_S,
    between: Callable[[], None] | None = None,
) -> list[dict]:
    """Send each prompt alone, one request at a time, in order. One record per prompt.

    `between` runs before each request. Tests use it to wait until the mock server has finished
    counting the previous request, so that "one request in flight" holds on the server side too.
    """
    records = []
    for prompt in prompts:
        if between is not None:
            between()
        try:
            response = send(url, request_body(prompt.prompt, settings), timeout)
        except (OSError, http.client.HTTPException, ValueError) as error:
            records.append(failed_record(prompt, _describe(error)))
            continue
        records.append(record_from_response(prompt, response))
    return records


# The result file


def result_document(
    records: Sequence[dict],
    prompt_set: str,
    settings: Settings,
    engine: dict,
    started_at: str | None = None,
    finished_at: str | None = None,
) -> dict:
    """The result file of a reference pass. The records must cover the prompt set, in order."""
    expected = [p.id for p in correctness.load_prompt_set(prompt_set)]
    if [r["id"] for r in records] != expected:
        raise ValueError(f"the records do not cover prompt set {prompt_set!r} in order")
    ok = sum(1 for r in records if r["status"] == "ok")
    return {
        "format": FORMAT,
        "pass": "reference",
        "condition": {"batch_size": 1, "in_flight": 1},
        "prompt_set": correctness.prompt_set_record(prompt_set),
        "settings": settings.record(),
        "engine": dict(engine),
        "started_at": started_at,
        "finished_at": finished_at,
        "summary": {"prompts": len(records), "ok": ok, "failed": len(records) - ok},
        "records": list(records),
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("reference", help="send every prompt alone and write the reference result file")
    ref.add_argument("--url", required=True, help="engine base URL, for example http://127.0.0.1:8000")
    ref.add_argument("--model", required=True, help="model name the engine serves")
    ref.add_argument("--max-tokens", type=int, default=64)
    ref.add_argument("--temperature", type=float, default=0.0)
    ref.add_argument("--seed", type=int, default=0)
    ref.add_argument("--prompt-set", default="correctness_v1", choices=sorted(correctness.PROMPT_SETS))
    ref.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per request")
    ref.add_argument("--engine", default=None, help="engine name to record, for example vllm")
    ref.add_argument("--engine-version", default=None, help="engine version to record")
    ref.add_argument("--mode", default=None, help="engine mode to record, for example default")
    ref.add_argument("--out", type=Path, required=True, help="result file to write")
    args = ap.parse_args(argv)

    settings = Settings(model=args.model, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
    prompts = correctness.load_prompt_set(args.prompt_set)
    engine = {"name": args.engine, "version": args.engine_version, "mode": args.mode}
    started = _now()
    records = reference_pass(args.url, prompts, settings, timeout=args.timeout)
    doc = result_document(records, args.prompt_set, settings, engine, started_at=started, finished_at=_now())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = doc["summary"]
    print(f"reference pass: {summary['ok']} ok, {summary['failed']} failed, of {summary['prompts']}; wrote {args.out}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
