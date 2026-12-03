"""GPU run requests and the budget check (bench/gpu_request.py): the request file format, its
validation, the cost estimate, the worst case from the time limit, and the go or abort decision.

Every number in this file is a test fixture. None of them is a measurement.
"""

import json
import subprocess
import sys
from datetime import UTC, datetime
from decimal import ROUND_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gpu_request  # noqa: E402
import matrix  # noqa: E402
import spend  # noqa: E402

TODAY = "2026-12-04"


def smoke_body(**fields):
    body = {"kind": "smoke", "question": "Does the workflow reach Modal and write the ledger?", "limit_minutes": 20}
    body.update(fields)
    return body


def repeats_body(**fields):
    body = {
        "kind": "repeats",
        "question": "Does a repeated pass work end to end?",
        "limit_minutes": 45,
        "selection": {"engines": ["vllm", "sglang"], "cache": ["on", "off"], "concurrency": [1, 8, 32]},
        "repeats": 1,
    }
    body.update(fields)
    return body


def write(directory: Path, name: str, body) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
    return path


@pytest.fixture
def requests_dir(tmp_path):
    return tmp_path / "runs" / "requests"


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "SPEND.md"
    spend.create(path)
    return path


def decide(req, **overrides):
    args = {"today": TODAY, "other_requests": (), "ledger_total": Decimal(0)}
    args.update(overrides)
    return gpu_request.decide(req, **args)


# Parsing a request file


def test_smoke_request_parses(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    assert req.name == f"{TODAY}-smoke"
    assert req.date == TODAY
    assert req.kind == "smoke"
    assert req.gpu == "none"
    assert req.limit_minutes == 20
    assert req.cells == ()
    assert req.repeats == 1


def test_repeats_request_parses_and_selects_the_whole_matrix(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-repeats-r01", repeats_body()))
    assert req.kind == "repeats"
    assert req.gpu == "L4"
    assert list(req.cells) == matrix.matrix()
    assert req.repeats == 1


def test_selection_keys_default_to_everything(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(selection={})))
    assert list(req.cells) == matrix.matrix()


def test_selection_narrows_the_cells_like_the_modal_entry_point(requests_dir):
    body = repeats_body(selection={"engines": ["vllm"], "cache": ["off"], "concurrency": [32]})
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", body))
    assert len(req.cells) == 3
    assert all(c.engine == "vllm" and not c.prefix_caching and c.concurrency == 32 for c in req.cells)


@pytest.mark.parametrize(
    "file_name",
    ["smoke.json", "2026-12-4-smoke.json", "2026-13-01-smoke.json", f"{TODAY}-.json", f"{TODAY}-a b.json"],
)
def test_bad_file_names_are_refused(tmp_path, file_name):
    path = tmp_path / file_name
    path.write_text(json.dumps(smoke_body()), encoding="utf-8")
    with pytest.raises(gpu_request.RequestError, match="file name"):
        gpu_request.parse(path)


def test_a_file_that_is_not_json_is_refused(requests_dir):
    with pytest.raises(gpu_request.RequestError, match="JSON"):
        gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", "{not json"))


def test_a_json_list_is_refused(requests_dir):
    with pytest.raises(gpu_request.RequestError, match="object"):
        gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", "[]"))


def test_a_repeated_key_is_refused(requests_dir):
    text = '{"kind": "smoke", "question": "q", "limit_minutes": 20, "limit_minutes": 5}'
    with pytest.raises(gpu_request.RequestError, match="limit_minutes"):
        gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", text))


@pytest.mark.parametrize(
    "body, message",
    [
        (smoke_body(kind="benchmark"), "kind"),
        (smoke_body(kind="correctness"), "kind"),
        (smoke_body(extra=1), "extra"),
        (smoke_body(selection={}), "selection"),
        (smoke_body(repeats=2), "repeats"),
        ({"kind": "smoke", "limit_minutes": 20}, "question"),
        (smoke_body(question=""), "question"),
        (smoke_body(question="two\nlines"), "question"),
        ({"kind": "smoke", "question": "q"}, "limit_minutes"),
        (smoke_body(limit_minutes=0), "limit_minutes"),
        (smoke_body(limit_minutes=-5), "limit_minutes"),
        (smoke_body(limit_minutes=20.5), "limit_minutes"),
        (smoke_body(limit_minutes="20"), "limit_minutes"),
        (smoke_body(limit_minutes=True), "limit_minutes"),
        (repeats_body(repeats=0), "repeats"),
        (repeats_body(repeats=True), "repeats"),
        (repeats_body(repeats=11), "repeats"),
        ({k: v for k, v in repeats_body().items() if k != "selection"}, "selection"),
        (repeats_body(selection=[]), "selection"),
        (repeats_body(selection={"engines": ["tgi"]}), "engines"),
        (repeats_body(selection={"engines": []}), "engines"),
        (repeats_body(selection={"engines": "vllm"}), "engines"),
        (repeats_body(selection={"cache": ["maybe"]}), "cache"),
        (repeats_body(selection={"concurrency": [4]}), "concurrency"),
        (repeats_body(selection={"concurrency": [True]}), "concurrency"),
        (repeats_body(selection={"gpu": ["A10"]}), "gpu"),
        (repeats_body(selection={"engines": ["sglang"], "cache": ["off"]}), "no cells"),
    ],
)
def test_invalid_requests_are_refused_with_the_field_named(requests_dir, body, message):
    with pytest.raises(gpu_request.RequestError, match=message):
        gpu_request.parse(write(requests_dir, f"{TODAY}-req", body))


# The estimate and the worst case


def test_repeats_estimate_comes_from_matrix_estimate_at_the_ledger_price(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body()))
    d = decide(req)
    seconds = Decimal(str(matrix.estimate(matrix.matrix())["total_seconds"]))
    assert d.estimate_usd == (seconds * spend.usd_per_second("L4")).quantize(spend.MONEY, rounding=ROUND_UP)
    assert d.estimate_minutes == (seconds / 60).quantize(spend.MINUTES, rounding=ROUND_UP)
    # The same money as matrix.estimate, up to the rounding of the ledger.
    assert abs(float(d.estimate_usd) - matrix.estimate(matrix.matrix())["total_usd"]) < 0.001


def test_repeats_scale_the_estimate(requests_dir):
    one = decide(gpu_request.parse(write(requests_dir, f"{TODAY}-a", repeats_body(limit_minutes=60))))
    two = decide(gpu_request.parse(write(requests_dir, f"{TODAY}-b", repeats_body(limit_minutes=60, repeats=2))))
    assert two.estimate_minutes >= 2 * one.estimate_minutes - spend.MINUTES
    assert two.estimate_usd >= 2 * one.estimate_usd - spend.MONEY


def test_worst_case_is_the_time_limit_charged_as_an_unknown_outcome(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=45)))
    worst = spend.cost(spend.Entry(TODAY, req.name, "unknown", "L4", 45, None))
    assert decide(req).worst_usd == worst


def test_smoke_has_no_time_model_so_its_estimate_is_its_limit_at_the_cpu_price(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body(limit_minutes=20)))
    d = decide(req)
    assert d.estimate_minutes == Decimal(20)
    assert d.estimate_usd == d.worst_usd == spend.cost(spend.Entry(TODAY, req.name, "unknown", "none", 20, None))


# The decision


def test_a_sound_request_goes(requests_dir):
    d = decide(gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body())))
    assert d.go
    assert d.reasons == ()


def test_limit_above_60_minutes_aborts(requests_dir):
    d = decide(gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=61))))
    assert not d.go
    assert any("60" in r for r in d.reasons)


def test_limit_of_exactly_60_minutes_is_allowed(requests_dir):
    assert decide(gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=60)))).go


def test_an_estimate_that_does_not_fit_the_limit_aborts(requests_dir):
    d = decide(gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=10))))
    assert not d.go
    assert any("does not fit" in r for r in d.reasons)


def test_a_date_that_is_not_today_aborts(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    for today in ("2026-12-03", "2026-12-05"):
        d = decide(req, today=today)
        assert not d.go
        assert any("today" in r for r in d.reasons)


def test_another_request_on_the_same_date_aborts(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    d = decide(req, other_requests=(f"{TODAY}-repeats-r01",))
    assert not d.go
    assert any("same date" in r for r in d.reasons)


def test_requests_on_other_dates_do_not_count(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    assert decide(req, other_requests=("2026-12-03-smoke", "2026-12-05-x")).go


def test_a_request_already_in_the_ledger_aborts(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    d = decide(req, ledger_requests=(req.name,))
    assert not d.go
    assert any("already" in r for r in d.reasons)


def test_a_ledger_row_from_today_aborts(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    d = decide(req, ledger_dates=(TODAY,))
    assert not d.go
    assert any("ledger" in r and "today" in r for r in d.reasons)


def test_an_unknown_ledger_total_aborts(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-smoke", smoke_body()))
    d = decide(req, ledger_total=None)
    assert not d.go
    assert any("ledger" in r for r in d.reasons)


def test_estimate_plus_total_past_the_budget_aborts(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body()))
    est = decide(req).estimate_usd
    d = decide(req, ledger_total=Decimal(100) - est + Decimal("0.0001"))
    assert not d.go
    assert any("estimate" in r and "100" in r for r in d.reasons)


def test_worst_case_plus_total_past_the_budget_aborts_even_when_the_estimate_fits(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=60)))
    base = decide(req)
    assert base.worst_usd > base.estimate_usd
    d = decide(req, ledger_total=Decimal(100) - base.worst_usd + Decimal("0.0001"))
    assert not d.go
    assert not any("estimate" in r for r in d.reasons)
    assert any("worst case" in r for r in d.reasons)


def test_reaching_exactly_100_dollars_aborts_because_spend_must_stay_under_100(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=60)))
    worst = decide(req).worst_usd
    assert not decide(req, ledger_total=Decimal(100) - worst).go
    assert decide(req, ledger_total=Decimal(100) - worst - Decimal("0.0001")).go


def test_every_abort_reason_is_listed_not_only_the_first(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-r", repeats_body(limit_minutes=61)))
    d = decide(req, today="2026-12-05", other_requests=(f"{TODAY}-x",), ledger_total=Decimal(100))
    assert len(d.reasons) >= 4


# check(): the file, the other requests in its directory, and the committed ledger


def test_check_reads_the_ledger_and_the_other_requests(requests_dir, ledger):
    path = write(requests_dir, f"{TODAY}-smoke", smoke_body())
    assert gpu_request.check(path, today=TODAY, ledger=ledger).go
    write(requests_dir, f"{TODAY}-other", smoke_body())
    d = gpu_request.check(path, today=TODAY, ledger=ledger)
    assert not d.go
    assert any("same date" in r for r in d.reasons)


def test_check_uses_the_ledger_total_and_rows(requests_dir, ledger):
    spend.append(ledger, spend.Entry("2026-12-02", "2026-12-02-smoke", "failed", "none", 20, None))
    path = write(requests_dir, f"{TODAY}-smoke", smoke_body())
    d = gpu_request.check(path, today=TODAY, ledger=ledger)
    assert d.go
    assert d.ledger_total == spend.total(ledger)


def test_check_aborts_on_a_damaged_ledger_and_never_reads_it_as_zero(requests_dir, tmp_path):
    damaged = tmp_path / "SPEND.md"
    damaged.write_text("# GPU spend ledger\n\nno table here\n", encoding="utf-8")
    d = gpu_request.check(write(requests_dir, f"{TODAY}-smoke", smoke_body()), today=TODAY, ledger=damaged)
    assert not d.go
    assert d.ledger_total is None
    assert any("ledger" in r for r in d.reasons)


def test_check_aborts_on_a_missing_ledger(requests_dir, tmp_path):
    path = write(requests_dir, f"{TODAY}-smoke", smoke_body())
    d = gpu_request.check(path, today=TODAY, ledger=tmp_path / "missing.md")
    assert not d.go


# The command line


def run_cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "bench" / "gpu_request.py"), *args], capture_output=True, text=True, cwd=ROOT
    )


def utc_today():
    return datetime.now(UTC).date().isoformat()


def test_cli_exit_0_on_go(requests_dir, ledger):
    path = write(requests_dir, f"{utc_today()}-smoke", smoke_body())
    done = run_cli("check", str(path), "--ledger", str(ledger))
    assert done.returncode == 0, done.stderr
    assert "decision: go" in done.stdout


def test_cli_exit_1_on_abort_with_the_reasons(requests_dir, ledger):
    path = write(requests_dir, f"{utc_today()}-smoke", smoke_body(limit_minutes=90))
    done = run_cli("check", str(path), "--ledger", str(ledger))
    assert done.returncode == 1
    assert "decision: abort" in done.stdout
    assert "60" in done.stdout


def test_cli_exit_2_on_an_invalid_request(requests_dir, ledger):
    path = write(requests_dir, f"{utc_today()}-smoke", smoke_body(kind="nope"))
    done = run_cli("check", str(path), "--ledger", str(ledger))
    assert done.returncode == 2
    assert "kind" in done.stderr


def test_no_request_is_committed_yet():
    # Slice 12 pushes the first request. Until the workflow exists, none may be committed.
    assert not list((ROOT / "runs" / "requests").glob("*.json"))
