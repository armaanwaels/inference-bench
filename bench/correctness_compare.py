"""Correctness suite, part three: compare condition passes with the reference pass.

Inputs are result files of bench/correctness_client.py (format "correctness-result-v1"): one
reference pass and one or more condition passes. Only like is compared with like: every file must
have the same prompt set (name and SHA-256), the same settings and the same engine (name, version,
mode), or the comparison is refused.

Each output of a condition pass is compared with the reference output of the same prompt:

    match         both requests succeeded and the token hashes and token lists are equal
    mismatch      both succeeded and the tokens differ; first_position is the first token
                  position that differs (correctness.first_difference)
    failed        the request in the condition pass failed
    no_reference  the reference request for that prompt failed

Only "match" counts as a match. A condition passes when every output matches. The token hash is
the verdict. The logprob gap is reported next to it: the largest absolute difference between the
reference logprob and the condition logprob at the same position, over the positions where the
tokens still agree (all positions for a match, positions before first_position for a mismatch).
A null logprob on either side is skipped, never read as zero. No comparable position gives null.

Comparison file format "correctness-comparison-v1" (one JSON object):

    format      "correctness-comparison-v1"
    reference   {"prompt_set", "settings", "engine", "summary"} of the reference pass
    verdict     "pass" when every condition passes, else "fail"
    conditions  one entry per condition file, in the order given:
                condition {"batch_size", "in_flight", "name"} (name like "b16-f1"),
                observed (as the condition file has it), verdict,
                counts {"outputs", "match", "mismatch", "failed", "no_reference"},
                first_position (smallest over the mismatches, or null), mismatched_prompts
                (sorted ids), largest_logprob_gap (or null),
                records: one per output, {"id", "copy", "request", "verdict", "first_position",
                "logprob_gap"}

Command:

    python bench/correctness_compare.py REFERENCE CONDITION [CONDITION ...] [--out FILE]

It prints one line per condition. Exit 0 when every condition passes, 1 when one fails, 2 when the
files cannot be read or compared.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import correctness
import correctness_client as client

FORMAT = "correctness-comparison-v1"
VERDICTS = ("match", "mismatch", "failed", "no_reference")


def _check_comparable(reference: dict, other: dict) -> None:
    if reference.get("format") != client.FORMAT:
        raise ValueError(f"the reference is not a {client.FORMAT} file")
    if reference.get("pass") != "reference":
        raise ValueError("the reference file is not a reference pass")
    if other.get("format") != client.FORMAT:
        raise ValueError(f"a condition file is not a {client.FORMAT} file")
    for key in ("prompt_set", "settings", "engine"):
        if other.get(key) != reference.get(key):
            raise ValueError(f"{key} differs: reference {reference.get(key)!r}, condition {other.get(key)!r}")


def logprob_gap(a: Sequence | None, b: Sequence | None, upto: int) -> float | None:
    """The largest |a[i] - b[i]| for i below `upto` where both are numbers, or None if there is none."""
    gaps = [
        abs(x - y) for x, y in zip((a or [])[:upto], (b or [])[:upto], strict=False) if x is not None and y is not None
    ]
    return max(gaps) if gaps else None


def compare_record(reference: dict | None, record: dict) -> dict:
    """The verdict on one output of a condition pass against the reference record of its prompt."""
    result = {
        "id": record["id"],
        "copy": record.get("copy"),
        "request": record.get("request"),
        "verdict": "failed",
        "first_position": None,
        "logprob_gap": None,
    }
    if record.get("status") != "ok":
        return result
    if reference is None or reference.get("status") != "ok":
        result["verdict"] = "no_reference"
        return result
    ref_tokens, tokens = reference["tokens"], record["tokens"]
    if reference["token_hash"] == record["token_hash"] and ref_tokens == tokens:
        result["verdict"] = "match"
        result["logprob_gap"] = logprob_gap(reference.get("logprobs"), record.get("logprobs"), len(tokens))
        return result
    first = correctness.first_difference(ref_tokens, tokens)
    result["verdict"] = "mismatch"
    result["first_position"] = first
    result["logprob_gap"] = logprob_gap(reference.get("logprobs"), record.get("logprobs"), first or 0)
    return result


def compare_condition(reference: dict, other: dict) -> dict:
    """One condition file against the reference: counts, verdict, first position and logprob gap."""
    _check_comparable(reference, other)
    condition = client.Condition(**other["condition"])
    by_id = {r["id"]: r for r in reference["records"]}
    records = []
    for record in other["records"]:
        if record["id"] not in by_id:
            raise ValueError(f"the condition file has prompt {record['id']!r}, which the reference does not have")
        records.append(compare_record(by_id[record["id"]], record))
    counts = {"outputs": len(records), **{v: sum(1 for r in records if r["verdict"] == v) for v in VERDICTS}}
    positions = [r["first_position"] for r in records if r["first_position"] is not None]
    gaps = [r["logprob_gap"] for r in records if r["logprob_gap"] is not None]
    return {
        "condition": {**condition.record(), "name": condition.name},
        "observed": other.get("observed"),
        "verdict": "pass" if records and counts["match"] == len(records) else "fail",
        "counts": counts,
        "first_position": min(positions) if positions else None,
        "mismatched_prompts": sorted({r["id"] for r in records if r["verdict"] == "mismatch"}),
        "largest_logprob_gap": max(gaps) if gaps else None,
        "records": records,
    }


def comparison(reference: dict, others: Sequence[dict]) -> dict:
    """Every condition file against the reference. Raises ValueError when they cannot be compared."""
    if not others:
        raise ValueError("there is no condition file to compare")
    conditions = [compare_condition(reference, other) for other in others]
    return {
        "format": FORMAT,
        "reference": {key: reference.get(key) for key in ("prompt_set", "settings", "engine", "summary")},
        "verdict": "pass" if all(c["verdict"] == "pass" for c in conditions) else "fail",
        "conditions": conditions,
    }


def _number(value: float | None) -> str:
    return "none" if value is None else f"{value:.4g}"


def render(result: dict) -> str:
    """A plain text report: the reference, then one line per condition, then the verdict."""
    ref = result["reference"]
    engine = ref.get("engine") or {}
    settings = ref.get("settings") or {}
    prompt_set = ref.get("prompt_set") or {}
    summary = ref.get("summary") or {}
    lines = [
        "engine " + " ".join(str(engine.get(k)) for k in ("name", "version", "mode")),
        f"prompt set {prompt_set.get('name')} (sha256 {str(prompt_set.get('sha256'))[:12]}), "
        f"max_tokens {settings.get('max_tokens')}, temperature {settings.get('temperature')}, "
        f"seed {settings.get('seed')}",
        f"reference: {summary.get('ok')} ok, {summary.get('failed')} failed",
    ]
    for entry in result["conditions"]:
        counts = entry["counts"]
        line = (
            f"{entry['condition']['name']:<8} {entry['verdict']}  {counts['outputs']} outputs: "
            f"{counts['match']} match, {counts['mismatch']} mismatch, {counts['failed']} failed, "
            f"{counts['no_reference']} no reference"
        )
        if entry["first_position"] is not None:
            line += f"; first position {entry['first_position']}"
        line += f"; largest logprob gap {_number(entry['largest_logprob_gap'])}"
        if entry["mismatched_prompts"]:
            line += "; prompts " + ", ".join(entry["mismatched_prompts"])
        lines.append(line)
    lines.append(f"verdict: {result['verdict']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reference", type=Path, help="result file of the reference pass")
    ap.add_argument("conditions", type=Path, nargs="+", help="result files of condition passes")
    ap.add_argument("--out", type=Path, help="comparison file to write")
    args = ap.parse_args(argv)
    try:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        others = [json.loads(path.read_text(encoding="utf-8")) for path in args.conditions]
        result = comparison(reference, others)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"correctness_compare: cannot compare: {error}", file=sys.stderr)
        return 2
    print(render(result))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
