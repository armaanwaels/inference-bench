"""Correctness suite, part one: the committed prompt set and the hashing of output streams.

The correctness suite sends the same prompts with the same sampling settings under different
conditions (batch sizes, requests in flight, engine modes) and checks that every output stream is
identical to the reference. This module holds the pieces every later part uses:

- The prompt set. `bench/prompts/correctness_v1.jsonl` is committed, one JSON object per line
  with exactly the keys "id", "bucket" ("short", "medium" or "long") and "prompt". Its SHA-256 is
  pinned in PROMPT_SETS, a file that does not match is refused, and `prompt_set_record` gives the
  name, path, digest and count that every result file records. A set is frozen: a change makes a
  new set name. `bench/prompts/make_correctness_v1.py` shows how the file was made.
- The hash of a token list: SHA-256 (lowercase hex) of the list written as compact JSON in UTF-8,
  for example `[" the"," cat"]` or `[791,8415]`. The list holds token strings or token ids, not a
  mix. JSON keeps token boundaries (["ab"] and ["a", "b"] differ) and keeps ids apart from
  strings ([1] and ["1"] differ). The empty list hashes `[]`.
- The hash of text: SHA-256 (lowercase hex) of the UTF-8 bytes, with no normalisation.
- The first position where two streams differ, or None when they are equal. When one stream is a
  prefix of the other, the answer is the length of the shorter one.

Token hashes are the pass or fail test of the suite. Text hashes are recorded next to them, since
two different token streams can decode to the same text.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "bench" / "prompts"

# name -> SHA-256 of the committed file. A set listed here never changes.
PROMPT_SETS = {
    "correctness_v1": "edd8f9211ba4d3fd728311e6a8274e20895a9c8ec444147d1ae928b1281b4e7c",
}

BUCKETS = ("short", "medium", "long")
_KEYS = {"id", "bucket", "prompt"}
_ID = re.compile(r"^(short|medium|long)-\d{2}$")


class PromptSetError(Exception):
    pass


@dataclass(frozen=True)
class Prompt:
    id: str
    bucket: str
    prompt: str


# Hashing


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_tokens(tokens: Sequence[str] | Sequence[int]) -> str:
    """SHA-256 of a token list written as compact JSON in UTF-8. All strings or all ids."""
    if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Sequence):
        raise TypeError("tokens must be a list of token strings or token ids")
    items = list(tokens)
    if items:
        if all(isinstance(t, str) for t in items):
            pass
        elif all(type(t) is int for t in items):
            if any(t < 0 for t in items):
                raise ValueError("token ids must not be negative")
        else:
            raise TypeError("tokens must be all strings or all ints (not bool, float or a mix)")
    encoded = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    try:
        data = encoded.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(f"token is not valid Unicode text: {e}") from None
    return _sha256(data)


def hash_text(text: str) -> str:
    """SHA-256 of the UTF-8 bytes of the text, with no normalisation."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(f"text is not valid Unicode: {e}") from None
    return _sha256(data)


def first_difference(a: Sequence, b: Sequence) -> int | None:
    """The first position where the streams differ, or None when they are equal."""
    for position, (x, y) in enumerate(zip(a, b, strict=False)):
        if type(x) is not type(y) or x != y:
            return position
    if len(a) == len(b):
        return None
    return min(len(a), len(b))


# The prompt set


def parse_prompts(text: str) -> list[Prompt]:
    """Parse a prompt file. Every problem is an error that names its line."""
    if not text:
        raise PromptSetError("no prompts: the file is empty")
    if not text.endswith("\n"):
        raise PromptSetError("the file must end with a newline")
    prompts: list[Prompt] = []
    seen: set[str] = set()
    for number, raw in enumerate(text[:-1].split("\n"), start=1):
        where = f"line {number}"
        if not raw.strip():
            raise PromptSetError(f"{where}: blank line")
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as e:
            raise PromptSetError(f"{where}: not JSON ({e.msg})") from None
        if not isinstance(record, dict):
            raise PromptSetError(f"{where}: not a JSON object")
        if set(record) != _KEYS:
            raise PromptSetError(f"{where}: keys must be exactly {sorted(_KEYS)}, got {sorted(record)}")
        id_, bucket, prompt = record["id"], record["bucket"], record["prompt"]
        if bucket not in BUCKETS:
            raise PromptSetError(f"{where}: bucket must be one of {BUCKETS}, got {bucket!r}")
        if not isinstance(id_, str) or not _ID.match(id_):
            raise PromptSetError(f"{where}: id must look like short-01, got {id_!r}")
        if not id_.startswith(bucket + "-"):
            raise PromptSetError(f"{where}: id {id_!r} does not match bucket {bucket!r}")
        if id_ in seen:
            raise PromptSetError(f"{where}: duplicate id {id_!r}")
        if not isinstance(prompt, str):
            raise PromptSetError(f"{where}: prompt must be a string")
        if not prompt:
            raise PromptSetError(f"{where}: empty prompt")
        seen.add(id_)
        prompts.append(Prompt(id_, bucket, prompt))
    return prompts


def prompt_set_path(name: str) -> Path:
    if name not in PROMPT_SETS:
        raise KeyError(f"unknown prompt set {name!r}; known: {sorted(PROMPT_SETS)}")
    return PROMPT_DIR / f"{name}.jsonl"


def load_prompt_set(name: str, path: Path | None = None) -> list[Prompt]:
    """Read a pinned prompt set. A file whose SHA-256 is not the pinned one is refused."""
    default = prompt_set_path(name)  # KeyError for an unknown name
    expected = PROMPT_SETS[name]
    data = (path or default).read_bytes()
    actual = _sha256(data)
    if actual != expected:
        raise PromptSetError(f"{name}: file sha256 {actual} is not the pinned {expected}")
    return parse_prompts(data.decode("utf-8"))


def prompt_set_record(name: str) -> dict:
    """What every correctness result records about the prompts it used."""
    prompts = load_prompt_set(name)
    return {
        "name": name,
        "path": prompt_set_path(name).relative_to(ROOT).as_posix(),
        "sha256": PROMPT_SETS[name],
        "count": len(prompts),
    }
