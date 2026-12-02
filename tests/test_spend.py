"""The GPU spend ledger, results/SPEND.md: format, parser, running total, append-only writes, and
the worst case rule (a run that failed or whose time is unknown is charged at its full time limit).

Every number in this file is a test fixture. None of them is a measurement.
"""

import subprocess
import sys
from decimal import ROUND_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import matrix  # noqa: E402
import spend  # noqa: E402


def entry(**fields):
    base = {
        "date": "2026-12-03",
        "request": "2026-12-03-repeats-r01",
        "outcome": "success",
        "gpu": "L4",
        "limit_minutes": 45,
        "measured_minutes": 30,
    }
    base.update(fields)
    return spend.Entry(**base)


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "SPEND.md"
    spend.create(path)
    return path


# The container rate


def test_l4_rate_is_gpu_plus_cpu_plus_memory_from_the_matrix_prices():
    expected = (
        Decimal(str(matrix.GPU_USD_PER_SECOND["L4"]))
        + matrix.CONTAINER_CORES * Decimal(str(matrix.CPU_USD_PER_CORE_SECOND))
        + matrix.CONTAINER_GIB * Decimal(str(matrix.MEM_USD_PER_GIB_SECOND))
    )
    assert spend.usd_per_second("L4") == expected


def test_a_run_with_no_gpu_pays_cpu_and_memory_only():
    assert spend.usd_per_second("none") == spend.usd_per_second("L4") - Decimal(str(matrix.GPU_USD_PER_SECOND["L4"]))


def test_unknown_gpu_is_an_error():
    with pytest.raises(spend.LedgerError, match="gpu"):
        spend.usd_per_second("H100")


# The worst case rule


def test_success_is_charged_at_the_measured_time():
    e = entry(outcome="success", limit_minutes=45, measured_minutes=30)
    assert spend.charged_minutes(e) == Decimal(30)
    exact = Decimal(30) * 60 * spend.usd_per_second("L4")
    assert spend.cost(e) == exact.quantize(spend.MONEY, rounding=ROUND_UP)


def test_rounding_never_lowers_the_cost():
    e = entry(outcome="success", measured_minutes=Decimal("1.231"))
    assert spend.charged_minutes(e) == Decimal("1.24")
    assert spend.cost(e) >= Decimal("1.231") * 60 * spend.usd_per_second("L4")


@pytest.mark.parametrize("outcome", ["failed", "timeout", "cancelled", "unknown"])
def test_any_other_outcome_is_charged_at_the_full_limit(outcome):
    e = entry(outcome=outcome, limit_minutes=45, measured_minutes=3)
    assert spend.charged_minutes(e) == Decimal(45)


def test_success_without_a_measured_time_is_charged_at_the_full_limit():
    e = entry(outcome="success", limit_minutes=45, measured_minutes=None)
    assert spend.charged_minutes(e) == Decimal(45)


def test_a_measured_time_above_the_limit_is_charged_as_measured():
    assert spend.charged_minutes(entry(outcome="success", limit_minutes=10, measured_minutes=12)) == Decimal(12)
    assert spend.charged_minutes(entry(outcome="failed", limit_minutes=10, measured_minutes=12)) == Decimal(12)


@pytest.mark.parametrize(
    "fields, word",
    [
        ({"outcome": "fine"}, "outcome"),
        ({"date": "Dec 3"}, "date"),
        ({"date": "2026-13-03"}, "date"),
        ({"request": ""}, "request"),
        ({"request": "a|b"}, "request"),
        ({"request": "a\nb"}, "request"),
        ({"limit_minutes": 0}, "limit"),
        ({"limit_minutes": -5}, "limit"),
        ({"measured_minutes": -1}, "measured"),
        ({"gpu": "A100"}, "gpu"),
    ],
)
def test_bad_entries_are_refused(fields, word):
    with pytest.raises(spend.LedgerError, match=word):
        spend.validate(entry(**fields))


# A new ledger


def test_create_writes_a_ledger_with_a_zero_total(ledger):
    assert spend.read(ledger) == []
    assert spend.total(ledger) == Decimal(0)


def test_create_refuses_to_overwrite(ledger):
    before = ledger.read_bytes()
    with pytest.raises(spend.LedgerError, match="exists"):
        spend.create(ledger)
    assert ledger.read_bytes() == before


def test_the_committed_ledger_parses():
    path = ROOT / "results" / "SPEND.md"
    assert path.exists()
    spend.total(path)  # raises on a damaged file


# Round trip and total


def test_round_trip(ledger):
    first = entry(request="2026-12-03-smoke", gpu="none", limit_minutes=10, measured_minutes=Decimal("1.5"))
    second = entry(date="2026-12-04", request="2026-12-04-repeats-r01", outcome="failed", measured_minutes=None)
    spend.append(ledger, first)
    spend.append(ledger, second)
    rows = spend.read(ledger)
    assert [r.entry for r in rows] == [first, second]
    assert rows[0].cost == spend.cost(first)
    assert rows[1].total == rows[0].cost + rows[1].cost
    assert spend.total(ledger) == rows[1].total


def test_the_total_is_the_sum_of_the_rows(ledger):
    for i in range(5):
        spend.append(ledger, entry(request=f"r{i}", measured_minutes=10 + i))
    rows = spend.read(ledger)
    assert spend.total(ledger) == sum(r.cost for r in rows)


def test_append_never_rewrites_old_rows(ledger):
    spend.append(ledger, entry(request="one"))
    before = ledger.read_bytes()
    spend.append(ledger, entry(request="two"))
    after = ledger.read_bytes()
    assert after.startswith(before)
    assert after.count(b"\n") == before.count(b"\n") + 1


def test_append_returns_the_written_row(ledger):
    row = spend.append(ledger, entry(outcome="timeout", limit_minutes=20, measured_minutes=None))
    assert row.charged_minutes == Decimal(20)
    assert row.total == spend.total(ledger)


def test_a_bad_entry_leaves_the_ledger_unchanged(ledger):
    before = ledger.read_bytes()
    with pytest.raises(spend.LedgerError):
        spend.append(ledger, entry(outcome="fine"))
    assert ledger.read_bytes() == before


def test_append_to_a_ledger_without_a_final_newline_still_gives_one_row_per_line(ledger):
    ledger.write_bytes(ledger.read_bytes().rstrip(b"\n"))
    spend.append(ledger, entry(request="one"))
    spend.append(ledger, entry(request="two"))
    assert [r.entry.request for r in spend.read(ledger)] == ["one", "two"]


# A damaged ledger is an error, never a zero total


def damage(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_a_missing_ledger_is_an_error(tmp_path):
    with pytest.raises(spend.LedgerError, match="missing"):
        spend.total(tmp_path / "SPEND.md")


def test_an_empty_file_is_an_error(tmp_path):
    path = tmp_path / "SPEND.md"
    path.write_text("")
    with pytest.raises(spend.LedgerError):
        spend.total(path)


def test_a_missing_table_header_is_an_error(ledger):
    damage(ledger, spend.HEADER, "| something else |")
    with pytest.raises(spend.LedgerError, match="header"):
        spend.total(ledger)


def test_a_row_with_a_wrong_column_count_is_an_error(ledger):
    spend.append(ledger, entry())
    with open(ledger, "a") as f:
        f.write("| 2026-12-04 | r | success |\n")
    with pytest.raises(spend.LedgerError, match="columns"):
        spend.total(ledger)


def test_a_cost_that_is_not_a_number_is_an_error(ledger):
    row = spend.append(ledger, entry())
    damage(ledger, f"| {row.cost} |", "| lots |")
    with pytest.raises(spend.LedgerError):
        spend.total(ledger)


def test_a_cost_that_does_not_match_the_minutes_is_an_error(ledger):
    row = spend.append(ledger, entry())
    damage(ledger, f"| {row.cost} | {row.total} |", f"| 0.0000 | {row.total} |")
    with pytest.raises(spend.LedgerError, match="cost"):
        spend.total(ledger)


def test_a_running_total_that_does_not_add_up_is_an_error(ledger):
    spend.append(ledger, entry(request="one"))
    row = spend.append(ledger, entry(request="two"))
    damage(ledger, f"| {row.total} |", "| 0.0100 |")
    with pytest.raises(spend.LedgerError, match="total"):
        spend.total(ledger)


def test_a_deleted_row_breaks_the_running_total(ledger):
    spend.append(ledger, entry(request="one"))
    spend.append(ledger, entry(request="two"))
    lines = ledger.read_text().splitlines(keepends=True)
    one = next(i for i, line in enumerate(lines) if "| one |" in line)
    del lines[one]
    ledger.write_text("".join(lines))
    with pytest.raises(spend.LedgerError, match="total"):
        spend.total(ledger)


def test_text_after_the_table_is_an_error(ledger):
    spend.append(ledger, entry())
    with open(ledger, "a") as f:
        f.write("\nA note someone added.\n")
    with pytest.raises(spend.LedgerError):
        spend.total(ledger)


def test_appending_to_a_damaged_ledger_is_refused_and_changes_nothing(ledger):
    damage(ledger, spend.HEADER, "| something else |")
    before = ledger.read_bytes()
    with pytest.raises(spend.LedgerError):
        spend.append(ledger, entry())
    assert ledger.read_bytes() == before


# Command line


def run(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "bench" / "spend.py"), *args], capture_output=True, text=True, timeout=30
    )


def test_cli_prints_the_total(ledger):
    spend.append(ledger, entry())
    out = run("total", "--ledger", str(ledger))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == str(spend.total(ledger))


def test_cli_exits_non_zero_on_a_damaged_ledger(ledger):
    damage(ledger, spend.HEADER, "| something else |")
    out = run("total", "--ledger", str(ledger))
    assert out.returncode == 2
    assert out.stdout == ""
    assert "header" in out.stderr
