"""Correctness suite, part two: the client, its reference pass and its condition passes.

The reference pass sends every prompt of a pinned prompt set alone: one prompt per request and one
request in flight. For each prompt it records the output tokens, their hash, the text and its
hash, and the logprob of each chosen token as the engine returned it.

A condition pass sends the same prompts with the same settings, several prompts per request
(batch size, a prompt list in one request) or several requests at once (in flight), and is
compared with the reference pass by bench/correctness_compare.py. The planned conditions are
batch size 4 and 16 with one request in flight, and 8 and 32 requests in flight with batch size 1
(CONDITIONS). To fill every batch and the window, the prompts are sent in prompt set order and
then again from the start until there are at least batch_size * in_flight outputs and every batch
is full; each record says which copy of its prompt it is and which request carried it.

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
    cold         the cold request of a fresh server (see below), a record like those in records,
                 or null when the pass did not start on a fresh server
    summary      {"prompts" (records), "ok", "failed"}
    records      one per prompt, in prompt set order:
                 id, bucket, status ("ok" or "failed"), error (null when ok),
                 tokens (token strings), token_count, token_hash (correctness.hash_tokens),
                 text, text_hash (correctness.hash_text), logprobs (one number or null per
                 token), finish_reason, prompt_tokens (usage.prompt_tokens as the engine
                 reports it, null when missing; a missing count is not a failure)

A reference pass on a fresh server (--fresh-server: the engine was started just before the pass,
and this client is the first to send it a completion request) sends the first prompt once more,
alone, before the pass. That first request is the cold one; its record goes in "cold", and the
records of the pass are all warm. bench/correctness_compare.py compares the cold record with the
warm record of the same prompt (vLLM 40896), and two reference passes from two fresh servers with
each other (vLLM 58899). The summary counts only the records of the pass.

A condition pass uses the same format with these differences:

    pass         "condition"
    condition    {"batch_size": B, "in_flight": F}
    observed     {"requests": requests sent, "max_in_flight": the most requests the client had
                 open at once}
    cold         not present
    records      one per output, in the order of condition_items, each with two more fields:
                 copy (0 for the first time a prompt is sent, then 1, 2, ...) and request
                 (the number of the request that carried it, from 0). prompt_tokens is null when
                 the batch size is above 1, because usage.prompt_tokens covers the whole batch.

In a condition pass a batch response must have one choice per prompt, with each "index" from 0 to
B - 1 once. Choices are matched to prompts by index. A response in another shape fails every
prompt of that request.

Commands:

    python bench/correctness_client.py reference --url http://127.0.0.1:8000 --model MODEL \\
        --max-tokens 64 --seed 0 --engine vllm --engine-version 0.20.2 --mode default \\
        --out results/correctness/<name>.json [--fresh-server]

    python bench/correctness_client.py condition --batch-size 16 --in-flight 1 (other options as
        above) --out results/correctness/<name>.json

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
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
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


def batch_body(prompts: Sequence[str], settings: Settings) -> dict:
    """The body of one request of a condition pass. A batch of one is a plain reference request."""
    if len(prompts) == 1:
        return request_body(prompts[0], settings)
    return {**request_body("", settings), "prompt": list(prompts)}


@dataclass(frozen=True)
class Condition:
    """How many prompts go in one request, and how many requests are open at once."""

    batch_size: int
    in_flight: int

    def __post_init__(self):
        for key in ("batch_size", "in_flight"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be an integer of at least 1")

    @property
    def name(self) -> str:
        return f"b{self.batch_size}-f{self.in_flight}"

    def record(self) -> dict:
        return {"batch_size": self.batch_size, "in_flight": self.in_flight}


# The plan's conditions (slice 17): batch size 4 and 16, then 8 and 32 requests in flight.
CONDITIONS = (Condition(4, 1), Condition(16, 1), Condition(1, 8), Condition(1, 32))


def condition_items(
    prompts: Sequence[correctness.Prompt], condition: Condition
) -> list[tuple[correctness.Prompt, int]]:
    """(prompt, copy) for every output of a condition pass, in the order they are sent.

    The prompts are cycled in prompt set order until there are at least batch_size * in_flight
    outputs, and the count is rounded up so that every request carries a full batch.
    """
    if not prompts:
        raise ValueError("a condition pass needs at least one prompt")
    size = condition.batch_size
    total = max(len(prompts), size * condition.in_flight)
    total = -(-total // size) * size
    return [(prompts[k % len(prompts)], k // len(prompts)) for k in range(total)]


# Records


def _base(prompt: correctness.Prompt) -> dict:
    return {"id": prompt.id, "bucket": prompt.bucket}


def failed_record(prompt: correctness.Prompt, error: str) -> dict:
    """A request that gave no usable output. Every output field is null, so it never matches."""
    return {**_base(prompt), "status": "failed", "error": error, **dict.fromkeys(_OUTPUT_FIELDS)}


class _Shape(Exception):
    pass


def _choices(response: object) -> list:
    if not isinstance(response, dict) or not isinstance(response.get("choices"), list):
        raise _Shape("no choices list in the response")
    return response["choices"]


def _parse_choice(response: object) -> tuple[str, list[str], list[float | None], object]:
    choices = _choices(response)
    if len(choices) != 1:
        raise _Shape(f"expected one choice, got {len(choices)}")
    return _choice_fields(choices[0])


def _choice_fields(choice: object) -> tuple[str, list[str], list[float | None], object]:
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


def _ok_record(prompt: correctness.Prompt, fields: tuple, prompt_tokens: int | None) -> dict:
    text, tokens, values, finish_reason = fields
    token_hash = correctness.hash_tokens(tokens)
    text_hash = correctness.hash_text(text)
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
        "prompt_tokens": prompt_tokens,
    }


def record_from_response(prompt: correctness.Prompt, response: object) -> dict:
    """The record of one prompt from a parsed response body. A body in the wrong shape is a failure."""
    try:
        return _ok_record(prompt, _parse_choice(response), _prompt_tokens(response))
    except (_Shape, ValueError, TypeError) as error:
        return failed_record(prompt, f"bad response: {error}")


def records_from_batch(prompts: Sequence[correctness.Prompt], response: object) -> list[dict]:
    """The records of one request of a condition pass, one per prompt, in the order of `prompts`.

    A batch of one is read like a reference response. A larger batch needs one choice per prompt,
    each index once; otherwise every prompt of the batch is a failed record.
    """
    if len(prompts) == 1:
        return [record_from_response(prompts[0], response)]
    try:
        choices = _choices(response)
        if len(choices) != len(prompts):
            raise _Shape(f"expected {len(prompts)} choices, got {len(choices)}")
        by_index: dict[int, object] = {}
        for choice in choices:
            index = choice.get("index") if isinstance(choice, dict) else None
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(prompts):
                raise _Shape(f"choice index must be an integer from 0 to {len(prompts) - 1}, got {index!r}")
            if index in by_index:
                raise _Shape(f"choice index {index} appears twice")
            by_index[index] = choice
    except _Shape as error:
        return [failed_record(prompt, f"bad response: {error}") for prompt in prompts]
    records = []
    for index, prompt in enumerate(prompts):
        try:
            records.append(_ok_record(prompt, _choice_fields(by_index[index]), None))
        except (_Shape, ValueError, TypeError) as error:
            records.append(failed_record(prompt, f"bad response: {error}"))
    return records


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


def fresh_reference_pass(
    url: str,
    prompts: Sequence[correctness.Prompt],
    settings: Settings,
    timeout: float = DEFAULT_TIMEOUT_S,
    between: Callable[[], None] | None = None,
) -> tuple[dict, list[dict]]:
    """The reference pass on a fresh server: the cold request (the first prompt, alone), then the pass.

    Returns the cold record and the records of the pass. Only the first request a server serves is
    cold, so this must be the first client to send the server a completion request.
    """
    if not prompts:
        raise ValueError("a reference pass needs at least one prompt")
    cold = reference_pass(url, prompts[:1], settings, timeout, between)[0]
    return cold, reference_pass(url, prompts, settings, timeout, between)


def condition_pass(
    url: str,
    prompts: Sequence[correctness.Prompt],
    settings: Settings,
    condition: Condition,
    timeout: float = DEFAULT_TIMEOUT_S,
    between: Callable[[], None] | None = None,
) -> tuple[list[dict], dict]:
    """Send the prompts under one condition. Returns the records and what the client observed.

    With one request in flight the requests go one after another and `between` runs before each,
    as in the reference pass. With more, up to in_flight requests are open at once and `between`
    is not used.
    """
    items = condition_items(prompts, condition)
    size = condition.batch_size
    batches = [items[start : start + size] for start in range(0, len(items), size)]
    results: list[list[dict]] = [[] for _ in batches]
    lock = threading.Lock()
    count = {"open": 0, "max": 0}

    def run(number: int) -> None:
        batch = batches[number]
        batch_prompts = [prompt for prompt, _ in batch]
        with lock:
            count["open"] += 1
            count["max"] = max(count["max"], count["open"])
        try:
            response = send(url, batch_body([p.prompt for p in batch_prompts], settings), timeout)
            records = records_from_batch(batch_prompts, response)
        except (OSError, http.client.HTTPException, ValueError) as error:
            records = [failed_record(prompt, _describe(error)) for prompt in batch_prompts]
        finally:
            with lock:
                count["open"] -= 1
        results[number] = [
            {**record, "copy": copy, "request": number} for record, (_, copy) in zip(records, batch, strict=True)
        ]

    if condition.in_flight == 1:
        for number in range(len(batches)):
            if between is not None:
                between()
            run(number)
    else:
        with ThreadPoolExecutor(max_workers=condition.in_flight) as pool:
            list(pool.map(run, range(len(batches))))
    records = [record for batch in results for record in batch]
    return records, {"requests": len(batches), "max_in_flight": count["max"]}


# The result file


def result_document(
    records: Sequence[dict],
    prompt_set: str,
    settings: Settings,
    engine: dict,
    started_at: str | None = None,
    finished_at: str | None = None,
    condition: Condition | None = None,
    observed: dict | None = None,
    cold: dict | None = None,
) -> dict:
    """The result file of a pass: the reference pass when `condition` is None, else a condition pass.

    The records must cover the prompt set in order (reference) or follow condition_items (condition).
    `cold` is the cold record of a reference pass on a fresh server, for the first prompt.
    """
    prompts = correctness.load_prompt_set(prompt_set)
    if cold is not None:
        if condition is not None:
            raise ValueError("only a reference pass has a cold request")
        if not prompts or cold.get("id") != prompts[0].id:
            raise ValueError("the cold request must be the first prompt of the prompt set")
    if condition is None:
        expected = [(p.id, None) for p in prompts]
        got = [(r["id"], None) for r in records]
    else:
        expected = [(p.id, copy) for p, copy in condition_items(prompts, condition)]
        got = [(r["id"], r.get("copy")) for r in records]
    if got != expected:
        raise ValueError(f"the records do not cover prompt set {prompt_set!r} in order")
    ok = sum(1 for r in records if r["status"] == "ok")
    doc = {
        "format": FORMAT,
        "pass": "reference" if condition is None else "condition",
        "condition": {"batch_size": 1, "in_flight": 1} if condition is None else condition.record(),
        "prompt_set": correctness.prompt_set_record(prompt_set),
        "settings": settings.record(),
        "engine": dict(engine),
        "started_at": started_at,
        "finished_at": finished_at,
    }
    if condition is None:
        doc["cold"] = None if cold is None else dict(cold)
    else:
        doc["observed"] = dict(observed or {})
    doc["summary"] = {"prompts": len(records), "ok": ok, "failed": len(records) - ok}
    doc["records"] = list(records)
    return doc


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("reference", help="send every prompt alone and write the reference result file")
    ref.add_argument(
        "--fresh-server",
        action="store_true",
        help="the engine was just started: send the first prompt once before the pass and record it as cold",
    )
    cond = sub.add_parser("condition", help="send the prompts under one condition and write its result file")
    cond.add_argument("--batch-size", type=int, required=True, help="prompts per request")
    cond.add_argument("--in-flight", type=int, required=True, help="requests open at once")
    for parser in (ref, cond):
        _common_arguments(parser)
    args = ap.parse_args(argv)

    settings = Settings(model=args.model, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
    prompts = correctness.load_prompt_set(args.prompt_set)
    engine = {"name": args.engine, "version": args.engine_version, "mode": args.mode}
    started = _now()
    if args.command == "reference":
        cold = None
        if args.fresh_server:
            cold, records = fresh_reference_pass(args.url, prompts, settings, timeout=args.timeout)
        else:
            records = reference_pass(args.url, prompts, settings, timeout=args.timeout)
        doc = result_document(
            records, args.prompt_set, settings, engine, started_at=started, finished_at=_now(), cold=cold
        )
    else:
        try:
            condition = Condition(args.batch_size, args.in_flight)
        except ValueError as error:
            ap.error(str(error))
        records, observed = condition_pass(args.url, prompts, settings, condition, timeout=args.timeout)
        doc = result_document(
            records,
            args.prompt_set,
            settings,
            engine,
            started_at=started,
            finished_at=_now(),
            condition=condition,
            observed=observed,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = doc["summary"]
    if doc.get("cold") is not None:
        print(f"cold request {doc['cold']['id']}: {doc['cold']['status']}")
    print(
        f"{args.command} pass {doc['condition']}: {summary['ok']} ok, {summary['failed']} failed, "
        f"of {summary['prompts']}; wrote {args.out}"
    )
    cold_failed = doc.get("cold") is not None and doc["cold"]["status"] != "ok"
    return 0 if summary["failed"] == 0 and not cold_failed else 1


def _common_arguments(ref: argparse.ArgumentParser) -> None:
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


if __name__ == "__main__":
    sys.exit(main())
