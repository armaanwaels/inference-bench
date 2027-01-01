"""GPU run requests and the budget check that runs before anything is launched.

A request is one file, `runs/requests/<YYYY-MM-DD>-<name>.json`. One file is one run. The file
name is the request name in the ledger (`results/SPEND.md`), and its date is the day of the push
in UTC. The file holds one JSON object:

    {
      "kind": "smoke", "repeats", "correctness", "image_smoke", "cold_warm" or "candidate",
      "question": "what this run answers, one line",
      "limit_minutes": 45,
      "selection": {"engines": ["vllm", "sglang"], "cache": ["on", "off"], "concurrency": [1, 8, 32]},
      "repeats": 1
    }

- "smoke" builds the images and checks them on CPU (the `smoke` entry point of `modal_app.py`).
  It takes no "selection" and no "repeats". It uses no GPU.
- "repeats" runs the selected cells of the matrix on one L4, "repeats" passes in a row (1 to 10).
  "selection" is required. Each of its keys is optional and defaults to everything, like the
  arguments of the `main` entry point of `modal_app.py`.
- "correctness" runs the correctness passes of one engine version on one L4 (an entry point of
  `bench/modal_correctness.py`, one app per engine version). It takes "engine", "version" and
  "modes" (a list, run in the order given) and no "selection" or "repeats":

      {"kind": "correctness", "question": "...", "limit_minutes": 45,
       "engine": "vllm", "version": "0.35.0", "modes": ["default", "deterministic"]}

  The engine version must have an image in `matrix.ENGINE_IMAGES`, and each mode must have
  correctness cells for it (SGLang 0.5.2 has no deterministic mode).
- "image_smoke" builds the correctness image of one engine version and checks it on CPU (the
  `smoke_<engine>_<version>` entry point of `bench/modal_correctness.py`). It takes "engine" and
  "version", the same as a correctness request, and no "modes". It uses no GPU.
- "cold_warm" runs the cold and warm arms of vLLM issue 40896 on one L4 (bench/cold_warm.py). It
  takes "engine", "version" and "arms" (a list of names from `matrix.COLD_WARM_ARMS`, run in the
  order given). Only the engine versions in `matrix.COLD_WARM_IMAGES` have it.
- "candidate" runs the performance cells of one engine on a release that is not its pin, on one L4
  (the `candidate_<engine>_<version>` entry point of `modal_app.py`). It takes "engine", "version" and
  an optional "repeats". It takes no "selection": a candidate pass always has every cell the pin has.
  Only the engine versions in `matrix.CANDIDATE_IMAGES` have it.
- Any other kind is refused.
- Unknown keys and repeated keys are refused, so a typo never falls back to a default.

The estimate:

- "repeats" and "candidate": `matrix.estimate` of the cells for the number of passes (each pass starts
  its engines again), priced at the whole container rate the ledger uses (`spend.usd_per_second`).
- "correctness": `matrix.correctness_estimate` of its cells, at the same container rate.
- "cold_warm": `matrix.cold_warm_estimate` of its arms, at the same container rate.
- "smoke" and "image_smoke": `matrix.py` has no time model for them, so the estimate is the time
  limit itself.
- The worst case is the full time limit charged the way the ledger charges a run whose outcome
  is unknown.

The decision is "go" only when every check passes. Otherwise it is "abort" with every reason:

- the time limit is above 60 minutes;
- the estimated time does not fit in the time limit;
- the date in the file name is not today (UTC);
- another request file has the same date, or the ledger already has a row from today;
- the ledger already has a row for this request;
- the ledger cannot be read (a damaged ledger is never read as zero);
- the running total plus the estimate, or plus the worst case, would reach 100 US dollars.
  Spend must stay under 100, so reaching exactly 100 also aborts;
- a correctness, cold_warm or candidate request whose engine version has no image smoke check that
  succeeded: no run record in `results/runs/` with kind "image_smoke", that engine and version,
  and outcome "success". A record that cannot be read never counts.

    python bench/gpu_request.py check FILE [--ledger PATH]
        exit 0 go, 1 abort, 2 the request file is invalid
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from dataclasses import dataclass
from decimal import ROUND_UP, Decimal
from pathlib import Path

import matrix
import spend

ROOT = Path(__file__).resolve().parents[1]
REQUESTS_DIR = ROOT / "runs" / "requests"

BUDGET_USD = Decimal(100)
MAX_LIMIT_MINUTES = matrix.MAX_RUN_MINUTES
MAX_REPEATS = 10

KINDS = ("smoke", "repeats", "correctness", "image_smoke", "cold_warm", "candidate")
GPU_BY_KIND = {kind: "none" if kind in ("smoke", "image_smoke") else matrix.GPU for kind in KINDS}
# Kinds that run one named engine version on a GPU, so its packages must have been checked on CPU.
WAITS_FOR_IMAGE_SMOKE = ("correctness", "cold_warm", "candidate")
KEYS_BY_KIND = {
    "smoke": {"kind", "question", "limit_minutes"},
    "repeats": {"kind", "question", "limit_minutes", "selection", "repeats"},
    "correctness": {"kind", "question", "limit_minutes", "engine", "version", "modes"},
    "image_smoke": {"kind", "question", "limit_minutes", "engine", "version"},
    "cold_warm": {"kind", "question", "limit_minutes", "engine", "version", "arms"},
    "candidate": {"kind", "question", "limit_minutes", "engine", "version", "repeats"},
}
REQUIRED_BY_KIND = {
    "smoke": {"kind", "question", "limit_minutes"},
    "repeats": {"kind", "question", "limit_minutes", "selection"},
    "correctness": {"kind", "question", "limit_minutes", "engine", "version", "modes"},
    "image_smoke": {"kind", "question", "limit_minutes", "engine", "version"},
    "cold_warm": {"kind", "question", "limit_minutes", "engine", "version", "arms"},
    "candidate": {"kind", "question", "limit_minutes", "engine", "version"},
}
SELECTION_VALUES = {
    "engines": ("vllm", "sglang"),
    "cache": ("on", "off"),
    "concurrency": tuple(sorted(matrix.REQUESTS_BY_CONCURRENCY)),
}

FILE_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})-([A-Za-z0-9][A-Za-z0-9._-]*)\.json$")


class RequestError(Exception):
    pass


@dataclass(frozen=True)
class Request:
    name: str
    date: str
    kind: str
    question: str
    limit_minutes: int
    gpu: str
    # matrix.Cell for "repeats" and "candidate", matrix.CorrectnessCell for "correctness", matrix.ColdWarmCell for
    # "cold_warm", empty for the smoke kinds.
    cells: tuple
    repeats: int
    # (engine, version) for every kind except "smoke" and "repeats", which have None.
    image: tuple[str, str] | None = None


@dataclass(frozen=True)
class Decision:
    request: Request
    estimate_minutes: Decimal
    estimate_usd: Decimal
    worst_usd: Decimal
    ledger_total: Decimal | None
    reasons: tuple[str, ...]

    @property
    def go(self) -> bool:
        return not self.reasons


def _no_repeated_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise RequestError(f"key {key!r} appears more than once")
        seen[key] = value
    return seen


def _positive_int(value, what: str, highest: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RequestError(f"{what} must be a whole number above zero, got {value!r}")
    if highest is not None and value > highest:
        raise RequestError(f"{what} must be at most {highest}, got {value!r}")
    return value


def _selection(value) -> tuple[matrix.Cell, ...]:
    if not isinstance(value, dict):
        raise RequestError(f"selection must be an object, got {value!r}")
    unknown = set(value) - set(SELECTION_VALUES)
    if unknown:
        raise RequestError(f"selection has unknown keys: {', '.join(sorted(unknown))}")
    chosen = {}
    for key, allowed in SELECTION_VALUES.items():
        items = value.get(key, list(allowed))
        if not isinstance(items, list) or not items:
            raise RequestError(f"selection {key} must be a list with at least one item, got {items!r}")
        for item in items:
            # bool is an int in Python; true must not pass for concurrency 1.
            if isinstance(item, bool) or item not in allowed:
                raise RequestError(f"selection {key} items must be among {list(allowed)}, got {item!r}")
        chosen[key] = set(items)
    cells = tuple(
        c
        for c in matrix.matrix()
        if c.engine in chosen["engines"]
        and ("on" if c.prefix_caching else "off") in chosen["cache"]
        and c.concurrency in chosen["concurrency"]
    )
    if not cells:
        raise RequestError("selection matches no cells of the matrix")
    return cells


def _engine_version(engine, version) -> tuple[str, str]:
    engines = sorted({e for e, _ in matrix.ENGINE_IMAGES})
    if not isinstance(engine, str) or engine not in engines:
        raise RequestError(f"engine must be one of {', '.join(engines)}, got {engine!r}")
    versions = sorted(v for e, v in matrix.ENGINE_IMAGES if e == engine)
    if not isinstance(version, str) or version not in versions:
        raise RequestError(f"version of {engine} must be one of {', '.join(versions)}, got {version!r}")
    return engine, version


def _correctness_cells(engine, version, modes) -> tuple[matrix.CorrectnessCell, ...]:
    _engine_version(engine, version)
    if not isinstance(modes, list) or not modes:
        raise RequestError(f"modes must be a list with at least one item, got {modes!r}")
    for mode in modes:
        # bool is not a str, but say so plainly rather than relying on that.
        if not isinstance(mode, str) or mode not in matrix.MODES:
            raise RequestError(f"each mode must be one of {', '.join(matrix.MODES)}, got {mode!r}")
    if len(set(modes)) != len(modes):
        raise RequestError(f"a mode is listed twice in modes {modes!r}")
    every = matrix.correctness_cells()
    cells = []
    for mode in modes:
        found = [c for c in every if (c.engine, c.version, c.mode) == (engine, version, mode)]
        if not found:
            raise RequestError(f"{engine} {version} has no correctness cells in {mode} mode")
        cells += found
    return tuple(cells)


def _cold_warm_cells(engine, version, arms) -> tuple[matrix.ColdWarmCell, ...]:
    _engine_version(engine, version)
    if not isinstance(arms, list) or not arms:
        raise RequestError(f"arms must be a list with at least one item, got {arms!r}")
    try:
        return tuple(matrix.cold_warm_cells(engine, version, arms))
    except ValueError as err:
        raise RequestError(str(err)) from None


def _candidate_cells(engine, version) -> tuple[matrix.Cell, ...]:
    _engine_version(engine, version)
    try:
        return tuple(matrix.candidate_cells(engine, version))
    except ValueError as err:
        raise RequestError(str(err)) from None


def parse(path: Path) -> Request:
    """Read and check one request file. Anything wrong is a RequestError naming the field."""
    path = Path(path)
    m = FILE_NAME.match(path.name)
    if not m:
        raise RequestError(f"file name must be YYYY-MM-DD-<name>.json, got {path.name!r}")
    date = m.group(1)
    try:
        datetime.date.fromisoformat(date)
    except ValueError:
        raise RequestError(f"file name date is not a real date: {date!r}") from None
    try:
        body = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_repeated_keys)
    except json.JSONDecodeError as err:
        raise RequestError(f"{path.name} is not valid JSON: {err}") from None
    if not isinstance(body, dict):
        raise RequestError(f"{path.name} must hold a JSON object")

    kind = body.get("kind")
    if kind not in KINDS:
        raise RequestError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
    unknown = set(body) - KEYS_BY_KIND[kind]
    if unknown:
        raise RequestError(f"a {kind} request does not take: {', '.join(sorted(unknown))}")
    missing = REQUIRED_BY_KIND[kind] - set(body)
    if missing:
        raise RequestError(f"a {kind} request needs: {', '.join(sorted(missing))}")

    question = body["question"]
    if not isinstance(question, str) or not question.strip() or "\n" in question or "\r" in question:
        raise RequestError("question must be one line of text")
    limit = _positive_int(body["limit_minutes"], "limit_minutes")

    cells: tuple = ()
    repeats = 1
    image = None
    if kind == "repeats":
        cells = _selection(body["selection"])
        repeats = _positive_int(body.get("repeats", 1), "repeats", MAX_REPEATS)
    elif kind == "correctness":
        cells = _correctness_cells(body["engine"], body["version"], body["modes"])
        image = (body["engine"], body["version"])
    elif kind == "cold_warm":
        cells = _cold_warm_cells(body["engine"], body["version"], body["arms"])
        image = (body["engine"], body["version"])
    elif kind == "candidate":
        cells = _candidate_cells(body["engine"], body["version"])
        repeats = _positive_int(body.get("repeats", 1), "repeats", MAX_REPEATS)
        image = (body["engine"], body["version"])
    elif kind == "image_smoke":
        image = _engine_version(body["engine"], body["version"])

    return Request(path.stem, date, kind, question.strip(), limit, GPU_BY_KIND[kind], cells, repeats, image)


def _estimate_seconds(req: Request) -> Decimal:
    if req.kind in ("smoke", "image_smoke"):
        return Decimal(req.limit_minutes * 60)
    if req.kind == "correctness":
        return Decimal(str(matrix.correctness_estimate(list(req.cells))["total_seconds"]))
    if req.kind == "cold_warm":
        return Decimal(str(matrix.cold_warm_estimate(list(req.cells))["total_seconds"]))
    return Decimal(str(matrix.estimate(list(req.cells), repeats=req.repeats)["total_seconds"]))


def decide(
    req: Request,
    *,
    today: str,
    other_requests: tuple[str, ...] | list[str],
    ledger_total: Decimal | None,
    ledger_requests: tuple[str, ...] | list[str] = (),
    ledger_dates: tuple[str, ...] | list[str] = (),
    smoked_images: frozenset[tuple[str, str]] | set[tuple[str, str]] = frozenset(),
) -> Decision:
    """Go, or abort with every reason. Pure: the caller reads the files.

    smoked_images are the (engine, version) pairs whose image smoke check succeeded.
    """
    seconds = _estimate_seconds(req)
    rate = spend.usd_per_second(req.gpu)
    estimate_minutes = (seconds / 60).quantize(spend.MINUTES, rounding=ROUND_UP)
    estimate_usd = (seconds * rate).quantize(spend.MONEY, rounding=ROUND_UP)
    worst_usd = spend.cost(spend.Entry(req.date, req.name, "unknown", req.gpu, req.limit_minutes, None))

    reasons = []
    if req.limit_minutes > MAX_LIMIT_MINUTES:
        reasons.append(f"time limit {req.limit_minutes} min is above the cap of {MAX_LIMIT_MINUTES} min")
    if estimate_minutes > req.limit_minutes:
        reasons.append(f"estimated {estimate_minutes} min does not fit in the time limit of {req.limit_minutes} min")
    if req.date != today:
        reasons.append(f"request date {req.date} is not today ({today}, UTC)")
    same_date = sorted(n for n in other_requests if n != req.name and n.startswith(req.date + "-"))
    if same_date:
        reasons.append(f"another request has the same date: {', '.join(same_date)}")
    if req.name in ledger_requests:
        reasons.append(f"request {req.name} is already in the ledger")
    if today in ledger_dates:
        reasons.append(f"the ledger already has a row from today ({today})")
    if req.kind in WAITS_FOR_IMAGE_SMOKE and req.image not in smoked_images:
        engine, version = req.image
        reasons.append(f"no image_smoke check of {engine} {version} has succeeded yet, so its packages are untested")
    if ledger_total is None:
        reasons.append("the ledger cannot be read, so the running total is unknown")
    else:
        if ledger_total + estimate_usd >= BUDGET_USD:
            reasons.append(
                f"running total {ledger_total} plus the estimate {estimate_usd} would reach {BUDGET_USD} USD"
            )
        if ledger_total + worst_usd >= BUDGET_USD:
            reasons.append(f"running total {ledger_total} plus the worst case {worst_usd} would reach {BUDGET_USD} USD")
    return Decision(req, estimate_minutes, estimate_usd, worst_usd, ledger_total, tuple(reasons))


def smoked_images(records_dir: Path) -> frozenset[tuple[str, str]]:
    """(engine, version) of every image_smoke run record with outcome "success".

    A record that cannot be read, or is not an object, is skipped: it can only ever hold a request
    back, never let one through.
    """
    found = set()
    directory = Path(records_dir)
    if not directory.is_dir():
        return frozenset()
    for path in sorted(directory.glob("*.json")):
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(body, dict):
            continue
        if body.get("kind") == "image_smoke" and body.get("outcome") == "success":
            engine, version = body.get("engine"), body.get("version")
            if isinstance(engine, str) and isinstance(version, str):
                found.add((engine, version))
    return frozenset(found)


def check(
    path: Path,
    *,
    today: str,
    ledger: Path = spend.LEDGER,
    requests_dir: Path | None = None,
    records_dir: Path | None = None,
) -> Decision:
    """Parse a request file and decide, reading the other requests next to it, the ledger and the
    run records (by default `runs/` next to the ledger, so results/runs/)."""
    path = Path(path)
    req = parse(path)
    directory = Path(requests_dir) if requests_dir is not None else path.parent
    others = tuple(p.stem for p in directory.glob("*.json") if p.name != path.name)
    smoked = smoked_images(Path(records_dir) if records_dir is not None else Path(ledger).parent / "runs")
    try:
        rows = spend.read(ledger)
    except spend.LedgerError as err:
        decision = decide(req, today=today, other_requests=others, ledger_total=None, smoked_images=smoked)
        return Decision(
            decision.request,
            decision.estimate_minutes,
            decision.estimate_usd,
            decision.worst_usd,
            None,
            decision.reasons + (f"ledger error: {err}",),
        )
    return decide(
        req,
        today=today,
        other_requests=others,
        ledger_total=rows[-1].total if rows else Decimal(0),
        ledger_requests=tuple(r.entry.request for r in rows),
        ledger_dates=tuple(r.entry.date for r in rows),
        smoked_images=smoked,
    )


def utc_today() -> str:
    return datetime.datetime.now(datetime.UTC).date().isoformat()


def describe(d: Decision) -> str:
    r = d.request
    total = "unknown" if d.ledger_total is None else format(d.ledger_total, "f")
    lines = [
        f"request {r.name}: {r.kind}, gpu {r.gpu}, {len(r.cells)} cells, {r.repeats} pass(es),"
        f" limit {r.limit_minutes} min",
        f"question: {r.question}",
        f"estimate {d.estimate_minutes} min, {d.estimate_usd} USD; worst case {d.worst_usd} USD;"
        f" ledger total {total} USD; budget {BUDGET_USD} USD",
        "decision: go" if d.go else "decision: abort",
    ]
    lines += [f"- {reason}" for reason in d.reasons]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="check one request file against the budget rules")
    c.add_argument("file", type=Path)
    c.add_argument("--ledger", type=Path, default=spend.LEDGER)
    args = ap.parse_args(argv)
    try:
        decision = check(args.file, today=utc_today(), ledger=args.ledger)
    except (RequestError, OSError) as err:
        print(f"gpu_request: {err}", file=sys.stderr)
        return 2
    print(describe(decision))
    return 0 if decision.go else 1


if __name__ == "__main__":
    sys.exit(main())
