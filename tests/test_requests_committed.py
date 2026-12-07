"""The request files committed under runs/requests/ (PLAN.md slice 12 onward).

Each committed file must be a valid request, at most one per date, and never edited after its
push. The first request is the smoke check of slice 12. Its decision is checked against an empty
ledger on its own date, which is how the workflow saw it at the push. The committed ledger may
already hold its row, so the committed ledger is not used here.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gpu_request  # noqa: E402
import gpu_run  # noqa: E402
import spend  # noqa: E402

REQUESTS = ROOT / "runs" / "requests"
SMOKE = REQUESTS / "2026-12-07-smoke.json"


def committed():
    return sorted(REQUESTS.glob("*"))


def test_the_first_request_is_the_smoke_check():
    assert SMOKE.exists()
    req = gpu_request.parse(SMOKE)
    assert req.kind == "smoke"
    assert req.gpu == "none"
    assert req.date == "2026-12-07"


@pytest.mark.parametrize("path", committed(), ids=lambda p: p.name)
def test_every_committed_request_is_valid(path):
    assert path.suffix == ".json"
    req = gpu_request.parse(path)
    assert req.limit_minutes <= gpu_request.MAX_LIMIT_MINUTES
    assert req.name == path.stem


def test_at_most_one_request_per_date():
    dates = Counter(gpu_request.parse(p).date for p in committed())
    assert all(n == 1 for n in dates.values()), dates


def test_the_smoke_request_passes_the_budget_check_on_its_own_date(tmp_path):
    ledger = tmp_path / "SPEND.md"
    spend.create(ledger)
    decision = gpu_request.check(SMOKE, today="2026-12-07", ledger=ledger, requests_dir=REQUESTS)
    assert decision.go, decision.reasons
    # Smoke has no time model, so the estimate is its whole limit, priced like the ledger prices it.
    assert decision.worst_usd == decision.estimate_usd
    assert decision.worst_usd < 1


def test_the_driver_would_run_the_smoke_entry_point(tmp_path):
    (tmp_path / "results").mkdir()
    spend.create(tmp_path / "results" / "SPEND.md")
    outcome = gpu_run.run_request(SMOKE, root=tmp_path, today="2026-12-07", dry_run=True)
    assert outcome.exit_code == 0, outcome.reason
    assert outcome.outcome == "dry-run"
    assert outcome.argv == ["modal", "run", "bench/modal_app.py::smoke"]
    # A dry run writes nothing.
    assert not (tmp_path / "results" / "runs").exists()


def test_the_smoke_request_says_what_it_answers():
    body = json.loads(SMOKE.read_text(encoding="utf-8"))
    assert set(body) == {"kind", "question", "limit_minutes"}
    assert "Modal" in body["question"]
