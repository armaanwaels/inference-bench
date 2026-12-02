"""The GPU spend ledger, results/SPEND.md.

One table row per GPU run request, appended after the run and never edited. Each row holds the
date, the request name, the outcome, the GPU, the request's time limit, the measured time, the
minutes charged, the container price per second used, the cost, and the running total.

Rules:

- A run whose outcome is "success" and whose time was measured is charged at the measured time.
  Any other run (failed, timeout, cancelled, unknown, or a success with no measured time) is
  charged at its full time limit, or at the measured time if that is longer.
- The price is the whole container: the GPU, plus CPU cores and memory at the size the Modal app
  asks for, at the prices in `matrix.py`. A run with no GPU ("none") pays CPU and memory only, at
  that same container size, which is an upper bound for a smaller container.
- Charged minutes are rounded up to the next hundredth of a minute and the cost up to the next
  ten-thousandth of a dollar, so rounding never lowers the total.
- A damaged ledger (missing, no table header, a row that does not parse, a cost that does not
  match its minutes and price, a running total that does not add up) is an error. It is never
  read as a zero total, and nothing is appended to it.

The ledger is measured time multiplied by listed prices. The invoice is on Modal's side.

    python bench/spend.py total [--ledger PATH]   prints the running total, exit 2 if damaged
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from dataclasses import dataclass
from decimal import ROUND_UP, Decimal, InvalidOperation
from pathlib import Path

import matrix

LEDGER = Path(__file__).resolve().parents[1] / "results" / "SPEND.md"

OUTCOMES = ("success", "failed", "timeout", "cancelled", "unknown")
GPUS = ("L4", "none")
MINUTES = Decimal("0.01")
MONEY = Decimal("0.0001")
NOT_MEASURED = "-"

HEADER = (
    "| Date (UTC) | Request | Outcome | GPU | Limit min | Measured min | Charged min"
    " | USD per second | Cost USD | Total USD |"
)
SEPARATOR = "|---|---|---|---|---|---|---|---|---|---|"
COLUMNS = HEADER.count("|") - 1

INTRO = """# GPU spend ledger

Written by `bench/spend.py`. One row per GPU run request, appended after the run and never edited.
The project limit is 100 US dollars in total.

- A run that succeeded is charged at its measured time. A run that failed, timed out, was
  cancelled, or whose time is unknown is charged at its full time limit.
- The price per second is the whole container (GPU, CPU and memory) at the prices Modal lists, as
  recorded in `bench/matrix.py` when the row was written.
- Costs are measured time multiplied by listed prices. The invoice is on Modal's side.

"""

REQUEST_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class LedgerError(Exception):
    pass


@dataclass(frozen=True)
class Entry:
    date: str
    request: str
    outcome: str
    gpu: str
    limit_minutes: Decimal | int | float
    measured_minutes: Decimal | int | float | None


@dataclass(frozen=True)
class Row:
    entry: Entry
    charged_minutes: Decimal
    usd_per_second: Decimal
    cost: Decimal
    total: Decimal


def _decimal(value, what: str) -> Decimal:
    try:
        d = Decimal(str(value))
    except InvalidOperation:
        raise LedgerError(f"{what} is not a number: {value!r}") from None
    if not d.is_finite():
        raise LedgerError(f"{what} is not a finite number: {value!r}")
    return d


def usd_per_second(gpu: str) -> Decimal:
    """Price of one container per second at the prices in matrix.py."""
    if gpu not in GPUS:
        raise LedgerError(f"gpu must be one of {', '.join(GPUS)}, got {gpu!r}")
    rate = matrix.CONTAINER_CORES * Decimal(str(matrix.CPU_USD_PER_CORE_SECOND)) + matrix.CONTAINER_GIB * Decimal(
        str(matrix.MEM_USD_PER_GIB_SECOND)
    )
    if gpu != "none":
        rate += Decimal(str(matrix.GPU_USD_PER_SECOND[gpu]))
    return rate


def validate(e: Entry) -> Entry:
    """Check an entry and return it with its minutes as Decimals, rounded up to a hundredth."""
    try:
        datetime.date.fromisoformat(e.date)
    except (TypeError, ValueError):
        raise LedgerError(f"date must be YYYY-MM-DD, got {e.date!r}") from None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", e.date):
        raise LedgerError(f"date must be YYYY-MM-DD, got {e.date!r}")
    if not isinstance(e.request, str) or not REQUEST_NAME.match(e.request) or "\n" in e.request:
        raise LedgerError(f"request name must be letters, digits, '.', '_' or '-', got {e.request!r}")
    if e.outcome not in OUTCOMES:
        raise LedgerError(f"outcome must be one of {', '.join(OUTCOMES)}, got {e.outcome!r}")
    if e.gpu not in GPUS:
        raise LedgerError(f"gpu must be one of {', '.join(GPUS)}, got {e.gpu!r}")
    limit = _decimal(e.limit_minutes, "limit minutes")
    if limit <= 0:
        raise LedgerError(f"limit minutes must be above zero, got {e.limit_minutes!r}")
    measured = None
    if e.measured_minutes is not None:
        measured = _decimal(e.measured_minutes, "measured minutes")
        if measured < 0:
            raise LedgerError(f"measured minutes must not be negative, got {e.measured_minutes!r}")
        measured = measured.quantize(MINUTES, rounding=ROUND_UP)
    return Entry(e.date, e.request, e.outcome, e.gpu, limit.quantize(MINUTES, rounding=ROUND_UP), measured)


def charged_minutes(e: Entry) -> Decimal:
    e = validate(e)
    if e.outcome == "success" and e.measured_minutes is not None:
        return e.measured_minutes
    return max(e.limit_minutes, e.measured_minutes or Decimal(0))


def cost(e: Entry) -> Decimal:
    return _cost(charged_minutes(e), usd_per_second(e.gpu))


def _cost(minutes: Decimal, rate: Decimal) -> Decimal:
    return (minutes * 60 * rate).quantize(MONEY, rounding=ROUND_UP)


def _fmt(d: Decimal) -> str:
    return format(d, "f")


def _format_row(row: Row) -> str:
    e = row.entry
    measured = NOT_MEASURED if e.measured_minutes is None else _fmt(e.measured_minutes)
    cells = [
        e.date,
        e.request,
        e.outcome,
        e.gpu,
        _fmt(e.limit_minutes),
        measured,
        _fmt(row.charged_minutes),
        _fmt(row.usd_per_second),
        _fmt(row.cost),
        _fmt(row.total),
    ]
    return "| " + " | ".join(cells) + " |"


def _parse_row(line: str, number: int, previous_total: Decimal) -> Row:
    if not (line.startswith("| ") and line.endswith(" |")):
        raise LedgerError(f"line {number}: not a table row: {line!r}")
    cells = [c.strip() for c in line[2:-2].split(" | ")]
    if len(cells) != COLUMNS:
        raise LedgerError(f"line {number}: expected {COLUMNS} columns, found {len(cells)}")
    date, request, outcome, gpu, limit, measured, charged, rate, row_cost, row_total = cells
    try:
        e = validate(
            Entry(
                date,
                request,
                outcome,
                gpu,
                _decimal(limit, "limit minutes"),
                None if measured == NOT_MEASURED else _decimal(measured, "measured minutes"),
            )
        )
        charged_d = _decimal(charged, "charged minutes")
        rate_d = _decimal(rate, "USD per second")
        cost_d = _decimal(row_cost, "cost")
        total_d = _decimal(row_total, "total")
    except LedgerError as err:
        raise LedgerError(f"line {number}: {err}") from None
    if charged_d != charged_minutes(e):
        raise LedgerError(f"line {number}: charged minutes {charged} do not follow the charging rule")
    if rate_d <= 0:
        raise LedgerError(f"line {number}: USD per second must be above zero")
    if cost_d != _cost(charged_d, rate_d):
        raise LedgerError(f"line {number}: cost {row_cost} does not equal charged minutes times the price")
    if total_d != previous_total + cost_d:
        raise LedgerError(f"line {number}: running total {row_total} does not add up")
    return Row(e, charged_d, rate_d, cost_d, total_d)


def read(path: Path = LEDGER) -> list[Row]:
    """Parse and check the whole ledger. Any damage is a LedgerError."""
    path = Path(path)
    if not path.exists():
        raise LedgerError(f"ledger missing: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line == HEADER]
    if len(starts) != 1:
        raise LedgerError(f"{path}: expected the table header exactly once, found it {len(starts)} times")
    start = starts[0]
    if start + 1 >= len(lines) or lines[start + 1] != SEPARATOR:
        raise LedgerError(f"{path}: the table header is not followed by its separator line")
    body = lines[start + 2 :]
    while body and body[-1] == "":
        body.pop()
    rows: list[Row] = []
    total = Decimal(0)
    for offset, line in enumerate(body):
        row = _parse_row(line, start + 3 + offset, total)
        rows.append(row)
        total = row.total
    return rows


def total(path: Path = LEDGER) -> Decimal:
    rows = read(path)
    return rows[-1].total if rows else Decimal(0)


def create(path: Path = LEDGER) -> None:
    path = Path(path)
    if path.exists():
        raise LedgerError(f"ledger exists, not overwritten: {path}")
    path.write_text(INTRO + HEADER + "\n" + SEPARATOR + "\n", encoding="utf-8")


def append(path: Path, e: Entry) -> Row:
    """Check the ledger and the entry, then add one row at the end. Old rows are never rewritten."""
    path = Path(path)
    e = validate(e)
    previous = total(path)
    charged = charged_minutes(e)
    rate = usd_per_second(e.gpu)
    row_cost = _cost(charged, rate)
    row = Row(e, charged, rate, row_cost, previous + row_cost)
    text = path.read_bytes()
    with open(path, "a", encoding="utf-8") as f:
        if text and not text.endswith(b"\n"):
            f.write("\n")
        f.write(_format_row(row) + "\n")
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("total", help="print the running total in US dollars")
    t.add_argument("--ledger", type=Path, default=LEDGER)
    args = ap.parse_args(argv)
    try:
        print(_fmt(total(args.ledger)))
    except LedgerError as err:
        print(f"spend: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
