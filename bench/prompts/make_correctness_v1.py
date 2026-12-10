"""Writes bench/prompts/correctness_v1.jsonl, the prompt set of the correctness suite.

The committed file is what the suite reads, and its SHA-256 is pinned in bench/correctness.py. This
script only shows how the file was made, so a reviewer can read four short templates instead of
two thousand lines of text. A test checks that it reproduces the committed file byte for byte.

No randomness: every value comes from simple arithmetic on the row number, so the output never
depends on a library version or a seed. The set is frozen. A change makes a new set
(correctness_v2), never a new version of this one.

Short prompts are written out by hand. Medium and long prompts are the same four kinds of document
at two lengths (a weather log, a stock list, a timetable, a small Python module), each followed by
a question about it, so a model has a real task and the output is not trivially short.

    python bench/prompts/make_correctness_v1.py [--out PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "correctness_v1.jsonl"

MEDIUM_ROWS = 20
LONG_ROWS = 110

SHORT = [
    "The capital of France is",
    "Q: What is 17 multiplied by 23?\nA:",
    "List three uses of copper:\n1.",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number, with fibonacci(0) == 0."""\n',
    "Translate into French: The library opens at nine in the morning.\nFrench:",
    "Write one sentence that explains why the sky looks blue during the day.",
]

DIRECTIONS = ["north", "north east", "east", "south east", "south", "south west", "west", "north west"]
ITEMS = ["bolts", "washers", "hinges", "brackets", "springs", "screws", "rivets", "clamps", "pulleys"]
TOWNS = ["Ashford", "Bramley", "Carlow", "Dunmore", "Elton", "Fairley", "Glenroe", "Hartwell"]


def weather(rows: int) -> str:
    lines = ["Weather station log. One line per day, temperatures in degrees Celsius.", ""]
    for day in range(1, rows + 1):
        high = 8 + (day * 7) % 17
        low = high - 3 - (day * 5) % 6
        rain = (day * 11) % 9
        wind = 5 + (day * 13) % 31
        direction = DIRECTIONS[(day * 3) % len(DIRECTIONS)]
        lines.append(f"Day {day}: high {high}, low {low}, rain {rain} mm, wind {wind} km/h from the {direction}.")
    lines += [
        "",
        "Question: On which days was the wind strongest, and what was the lowest temperature in the"
        " whole log? Explain how you found each answer.",
        "Answer:",
    ]
    return "\n".join(lines)


def stock(rows: int) -> str:
    lines = ["Stock list of a small hardware store. One line per bin.", ""]
    for n in range(1, rows + 1):
        shelf = chr(ord("A") + (n - 1) // 12)
        bin_ = (n - 1) % 12 + 1
        count = (n * 37) % 90 + 3
        item = ITEMS[(n * 5) % len(ITEMS)]
        counted = (n * 7) % 28 + 1
        lines.append(f"Shelf {shelf}, bin {bin_}: {count} boxes of {item}, last counted on day {counted} of the month.")
    lines += [
        "",
        "Question: Which item has the most boxes in total across all bins? List the bins that were"
        " counted most recently, then give the total.",
        "Answer:",
    ]
    return "\n".join(lines)


def timetable(rows: int) -> str:
    lines = ["Regional train timetable. Times are on a 24 hour clock.", ""]
    for n in range(1, rows + 1):
        origin = TOWNS[n % len(TOWNS)]
        destination = TOWNS[(n * 3 + 1) % len(TOWNS)]
        if destination == origin:
            destination = TOWNS[(n + 1) % len(TOWNS)]
        start = 5 * 60 + n * 11
        length = 25 + (n * 17) % 70
        end = start + length
        platform = (n * 3) % 6 + 1
        lines.append(
            f"Train {100 + n} leaves {origin} at {start // 60 % 24:02d}:{start % 60:02d} from platform"
            f" {platform} and reaches {destination} at {end // 60 % 24:02d}:{end % 60:02d}."
        )
    lines += [
        "",
        "Question: A traveller is in Bramley at the start of the day and wants to reach Glenroe as"
        " early as possible. Which trains should they take? Give the train numbers and the arrival time.",
        "Answer:",
    ]
    return "\n".join(lines)


def module(rows: int) -> str:
    lines = ['"""Small arithmetic helpers used by the billing scripts."""', ""]
    for n in range(1, rows + 1):
        a = (n * 7) % 11 + 1
        b = (n * 13) % 29
        lines += [
            "",
            f"def step_{n}(x):",
            f'    """Return x times {a}, plus {b}."""',
            f"    return x * {a} + {b}",
        ]
    lines += [
        "",
        "",
        "# Question: which of the functions above return the same value for x = 3? Write a test",
        "# function that checks your answer with assert statements.",
        "",
        "def test_same_value_for_three():",
    ]
    return "\n".join(lines)


DOCUMENTS = [weather, stock, timetable, module]


def records() -> list[dict]:
    out = []
    for n, prompt in enumerate(SHORT, start=1):
        out.append({"id": f"short-{n:02d}", "bucket": "short", "prompt": prompt})
    for bucket, rows in (("medium", MEDIUM_ROWS), ("long", LONG_ROWS)):
        for n, make in enumerate(DOCUMENTS, start=1):
            out.append({"id": f"{bucket}-{n:02d}", "bucket": bucket, "prompt": make(rows)})
    return out


def render() -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.write_text(render(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
