"""The GPU run driver: the one command the GPU workflow calls after a push to `autopilot`.

    python bench/gpu_run.py --before SHA --after SHA [--root DIR] [--dry-run]

Steps, in order. Anything wrong before the launch stops the run with nothing spent.

1. Find the request file the push added: `git diff --name-status --no-renames BEFORE AFTER`,
   paths under `runs/requests/`. Exactly one file must be added. A push that adds none or several,
   or that edits or deletes a request file, is refused.
2. Parse the request and build the Modal command for its kind: `smoke` runs the `smoke` entry
   point; `repeats` runs the `repeats` entry point with the request's selection and passes,
   numbered from one above the highest `results/repeats/rNN/` on disk, so a pass is never written
   twice. The Modal app writes repeats only under `results/repeats/`, never to the
   one-run-per-cell files at the top of `results/`. `correctness` runs the entry point of its
   engine version in `bench/modal_correctness.py` with `--confirm` and the modes in the order of
   the request. A correctness cell that already has a directory in `results/correctness/` is bad
   input, so nothing is launched or charged for a run whose files could not be pulled.
   `image_smoke` runs the `smoke_<engine>_<version>` entry point of `bench/modal_correctness.py`,
   which builds that version's correctness image and checks it on CPU. `cold_warm` runs the
   `cold_warm_<engine>_<version>` entry point of the same file with `--confirm` and the arms in the
   order of the request, and an arm that already has a directory in `results/cold_warm/` is bad
   input. `candidate` runs the `candidate_<engine>_<version>` entry point of `bench/modal_app.py`,
   with passes numbered like repeats but in `results/candidate/<engine>-<version>/rNN/`. A
   correctness, cold_warm or candidate request waits until an image smoke check of its engine
   version has succeeded (step 3b).
3. Check that MODAL_TOKEN_ID and MODAL_TOKEN_SECRET are set and have the shape Modal uses (an id
   starts with "ak-", a secret with "as-", no spaces or line breaks). Problems are named by
   variable only, never with a value. On a problem nothing is launched, no ledger row is written,
   and the run record says what is wrong. A dry run skips this check and says so.
3b. Run the budget check of `bench/gpu_request.py` against `results/SPEND.md` and the run records
   in `results/runs/`. On abort, nothing is launched and no ledger row is written.
4. Run the command with the request's time limit. At the limit the client gets SIGINT, then
   SIGKILL after a grace period. `modal run` stops its app when the client exits, and no command
   here passes `--detach`. Every Modal function also has a fixed timeout (`matrix.py`).
5. Append one ledger row whatever the outcome. The measured time is the wall time of the whole
   `modal run` command, which includes image builds, so it is never less than the GPU time. A run
   that failed, timed out, or whose time is unknown is charged at its full limit (`spend.py`).
6. Write `results/runs/<request>.json` with the decision, the command, the outcome, the cost and
   the last lines of output, with Modal token values removed. A correctness or image smoke record
   also names its engine and version. The next day's cloud run reads it, and the budget check
   reads the image smoke records.

Exit codes: 0 the run succeeded, 1 refused by the token check or the budget check, 2 bad input, 3 the run failed or
timed out. `--dry-run` stops after step 3b and prints the decision and the command.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import gpu_request
import matrix
import spend

ROOT = Path(__file__).resolve().parents[1]
REQUESTS_PREFIX = "runs/requests/"
RECORDS_DIR = Path("results") / "runs"
LEDGER = Path("results") / "SPEND.md"
TAIL_LINES = 60
GRACE_SECONDS = 60
NO_BASE = re.compile(r"^0+$")
SECRET_ENV = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
# The prefix of each variable, from the example in the docstring of modal/config.py (modal 1.5.5):
# token_id = "ak-12345...", token_secret = "as-12345...". The client passes the values on as they
# are, without stripping, so a pasted line break reaches Modal.
TOKEN_PREFIX = {"MODAL_TOKEN_ID": "ak-", "MODAL_TOKEN_SECRET": "as-"}
# Modal token ids start with "ak-" and secrets with "as-". Removed from output even if the
# environment values are not known to this process.
TOKEN_SHAPE = re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{8,}")

COMMANDS = {
    "smoke": ["modal", "run", "bench/modal_app.py::smoke"],
    "repeats": ["modal", "run", "bench/modal_app.py::repeats", "--confirm"],
}
CORRECTNESS_APP = "bench/modal_correctness.py"
CORRECTNESS_DIR = Path("results") / "correctness"
COLD_WARM_DIR = Path("results") / "cold_warm"
# Kinds whose cells each get one directory, which must not exist yet.
CELL_DIRS = {"correctness": CORRECTNESS_DIR, "cold_warm": COLD_WARM_DIR}
REPEATS_DIR = Path("results") / "repeats"
CANDIDATE_DIR = Path("results") / "candidate"
REPEAT_DIR_NAME = re.compile(r"^r(\d{2})$")


class DriverError(Exception):
    """Bad input: nothing is launched and nothing is charged."""


@dataclass(frozen=True)
class RunResult:
    returncode: int | None
    seconds: float
    timed_out: bool
    output: str


@dataclass(frozen=True)
class Outcome:
    exit_code: int
    outcome: str
    reason: str
    argv: list[str] | None
    row: spend.Row | None


def pick_request(name_status: str) -> str:
    """The one request file a push added, from `git diff --name-status --no-renames` output."""
    added = []
    for line in name_status.splitlines():
        if not line.strip():
            continue
        status, _, path = line.partition("\t")
        if not path.startswith(REQUESTS_PREFIX):
            continue
        if status != "A":
            raise DriverError(f"request files are never edited or deleted, this push has {status} {path}")
        if not path.endswith(".json"):
            raise DriverError(f"files under {REQUESTS_PREFIX} must be .json request files, got {path}")
        added.append(path)
    if not added:
        raise DriverError("no request file was added by this push")
    if len(added) > 1:
        raise DriverError(f"this push adds {len(added)} request files, one push may add only one: {', '.join(added)}")
    return added[0]


def changed_files(root: Path, before: str, after: str) -> str:
    if NO_BASE.match(before):
        raise DriverError("the push has no base commit, so the added request file cannot be found")
    done = subprocess.run(
        ["git", "diff", "--name-status", "--no-renames", before, after, "--", REQUESTS_PREFIX],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise DriverError(f"git diff failed: {done.stderr.strip()[:300]}")
    return done.stdout


def next_repeat(root: Path, run_set: Path = REPEATS_DIR) -> int:
    """One above the highest rNN/ of a run set on disk, or 1. Gaps are never filled."""
    directory = Path(root) / run_set
    if not directory.is_dir():
        return 1
    found = [int(m.group(1)) for p in directory.iterdir() if p.is_dir() and (m := REPEAT_DIR_NAME.match(p.name))]
    return max(found, default=0) + 1


def correctness_entrypoint(engine: str, version: str) -> str:
    """The entry point of one engine version in bench/modal_correctness.py (its entrypoint_name).

    Written out here because importing that file imports Modal and defines its apps.
    """
    return f"{engine}_{version.replace('.', '_')}"


def image_smoke_entrypoint(engine: str, version: str) -> str:
    """The CPU smoke entry point of one engine version in bench/modal_correctness.py."""
    return "smoke_" + correctness_entrypoint(engine, version)


def cold_warm_entrypoint(engine: str, version: str) -> str:
    """The cold and warm entry point of one engine version in bench/modal_correctness.py."""
    return "cold_warm_" + correctness_entrypoint(engine, version)


def candidate_entrypoint(engine: str, version: str) -> str:
    """The entry point of one candidate release in bench/modal_app.py."""
    return "candidate_" + correctness_entrypoint(engine, version)


def first_pass(root: Path, req: gpu_request.Request) -> int:
    """The number of the first pass a request writes. Kinds that write no passes get 1."""
    if req.kind == "repeats":
        return next_repeat(root)
    if req.kind == "candidate":
        return next_repeat(root, CANDIDATE_DIR / matrix.candidate_name(*req.image))
    return 1


def existing_cells(root: Path, req: gpu_request.Request) -> list[str]:
    """The cells of a correctness or cold_warm request that already have a result directory."""
    return [c.name for c in req.cells if (Path(root) / CELL_DIRS[req.kind] / c.name).exists()]


def command(req: gpu_request.Request, first_repeat: int = 1) -> list[str]:
    if req.kind == "image_smoke":
        return ["modal", "run", f"{CORRECTNESS_APP}::{image_smoke_entrypoint(*req.image)}"]
    if req.kind == "correctness":
        first = req.cells[0]
        modes = list(dict.fromkeys(c.mode for c in req.cells))
        return [
            "modal",
            "run",
            f"{CORRECTNESS_APP}::{correctness_entrypoint(first.engine, first.version)}",
            "--confirm",
            "--modes",
            ",".join(modes),
        ]
    if req.kind == "cold_warm":
        target = f"{CORRECTNESS_APP}::{cold_warm_entrypoint(*req.image)}"
        return ["modal", "run", target, "--confirm", "--arms", ",".join(c.arm.name for c in req.cells)]
    last = first_repeat + req.repeats - 1
    if req.kind in ("repeats", "candidate") and (first_repeat < 1 or last > matrix.MAX_REPEAT_INDEX):
        raise DriverError(f"passes {first_repeat} to {last} fall outside r01 to r{matrix.MAX_REPEAT_INDEX:02d}")
    numbers = ["--passes", str(req.repeats), "--first", str(first_repeat)]
    if req.kind == "candidate":
        return ["modal", "run", f"bench/modal_app.py::{candidate_entrypoint(*req.image)}", "--confirm", *numbers]
    if req.kind not in COMMANDS:
        raise DriverError(f"kind {req.kind} is not wired to the Modal app yet")
    argv = list(COMMANDS[req.kind])
    if req.kind == "repeats":

        def joined(values) -> str:
            return ",".join(str(v) for v in sorted(set(values)))

        argv += [
            "--engines",
            joined(c.engine for c in req.cells),
            "--cache",
            joined("on" if c.prefix_caching else "off" for c in req.cells),
            "--concurrency",
            joined(c.concurrency for c in req.cells),
            *numbers,
        ]
    return argv


def token_problems(env: Mapping[str, str]) -> list[str]:
    """What is wrong with the two Modal token variables, by name only.

    Never puts a value, a part of a value or a length into the text, because the text goes into
    the run record that is committed to the repository.
    """
    problems = []
    for name, prefix in TOKEN_PREFIX.items():
        value = env.get(name)
        if value is None:
            problems.append(f"{name} is not set")
        elif value == "":
            problems.append(f"{name} is empty")
        elif any(ch.isspace() for ch in value):
            problems.append(f"{name} has a space or line break in it, at the ends or inside")
        elif not value.startswith(prefix):
            other = next(p for n, p in TOKEN_PREFIX.items() if n != name)
            if value.startswith(other):
                problems.append(f"{name} starts with {other}, so the id and the secret look swapped")
            else:
                problems.append(f"{name} does not start with {prefix}")
        elif value == prefix:
            problems.append(f"{name} has nothing after {prefix}")
    return problems


def real_runner(argv: list[str], *, cwd: Path, timeout_s: int) -> RunResult:
    """Run argv, stopping it at timeout_s: SIGINT to its process group, then SIGKILL."""
    started = time.monotonic()
    proc = subprocess.Popen(
        argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return RunResult(proc.returncode, time.monotonic() - started, False, out or "")
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            out, _ = proc.communicate(timeout=GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
        return RunResult(None, time.monotonic() - started, True, out or "")


def redact(text: str) -> str:
    for name in SECRET_ENV:
        value = os.environ.get(name, "")
        if value:
            text = text.replace(value, "[redacted]")
    return TOKEN_SHAPE.sub("[redacted]", text)


def _tail(output: str) -> list[str]:
    return redact(output).splitlines()[-TAIL_LINES:]


def _write_record(root: Path, name: str, record: dict) -> None:
    """Write once. A record that exists is never overwritten, so a refused retry keeps the first."""
    directory = root / RECORDS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    if path.exists():
        return
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def run_request(
    path: Path,
    *,
    root: Path,
    today: str,
    runner=real_runner,
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
) -> Outcome:
    """Steps 2 to 6 for one request file. Pure apart from the runner, the files under root and env.

    env is where the token check looks (step 3). None means the process environment.
    """
    root = Path(root)
    path = Path(path)
    try:
        req = gpu_request.parse(path)
        argv = command(req, first_pass(root, req))
        if req.kind in CELL_DIRS and (there := existing_cells(root, req)):
            raise DriverError(
                f"{CELL_DIRS[req.kind]} already has these cells, refusing to run them again: {', '.join(there)}"
            )
    except (gpu_request.RequestError, DriverError, OSError) as err:
        return Outcome(2, "invalid", str(err), None, None)

    identity = {
        "request": req.name,
        "kind": req.kind,
        "question": req.question,
        "limit_minutes": req.limit_minutes,
        "gpu": req.gpu,
    }
    if req.image is not None:
        identity["engine"], identity["version"] = req.image
    if not dry_run:
        problems = token_problems(os.environ if env is None else env)
        if problems:
            record = {
                **identity,
                "decision": ["token check: refused, nothing was launched and no ledger row was written"],
                "reasons": problems,
                "outcome": "refused",
                "argv": None,
                "checked_at": _now(),
            }
            _write_record(root, req.name, record)
            return Outcome(1, "refused", "; ".join(problems), None, None)

    decision = gpu_request.check(
        path, today=today, ledger=root / LEDGER, requests_dir=path.parent, records_dir=root / RECORDS_DIR
    )
    base = {
        **identity,
        "decision": gpu_request.describe(decision).splitlines(),
        "reasons": list(decision.reasons),
    }
    if not decision.go:
        if not dry_run:
            _write_record(root, req.name, {**base, "outcome": "refused", "argv": None, "checked_at": _now()})
        return Outcome(1, "refused", "; ".join(decision.reasons), None, None)
    if dry_run:
        described = gpu_request.describe(decision) + "\ntoken check skipped in a dry run"
        return Outcome(0, "dry-run", described, argv, None)

    started_at = _now()
    result: RunResult | None = None
    error = ""
    try:
        result = runner(argv, cwd=root, timeout_s=req.limit_minutes * 60)
    except Exception as err:  # noqa: BLE001 - any failure still gets its ledger row
        error = f"{type(err).__name__}: {err}"

    if result is None:
        outcome, measured, returncode, output = "unknown", None, None, error
    else:
        measured = Decimal(str(result.seconds)) / 60
        returncode = result.returncode
        output = result.output
        if result.timed_out:
            outcome = "timeout"
        elif result.returncode == 0:
            outcome = "success"
        else:
            outcome = "failed"
    row = spend.append(root / LEDGER, spend.Entry(today, req.name, outcome, req.gpu, req.limit_minutes, measured))
    _write_record(
        root,
        req.name,
        {
            **base,
            "outcome": outcome,
            "argv": argv,
            "returncode": returncode,
            "started_at": started_at,
            "finished_at": _now(),
            "measured_minutes": None if measured is None else str(row.entry.measured_minutes),
            "charged_minutes": str(row.charged_minutes),
            "charged_usd": str(row.cost),
            "ledger_total_usd": str(row.total),
            "error": redact(error) or None,
            "output_tail": _tail(output),
        },
    )
    return Outcome(0 if outcome == "success" else 3, outcome, redact(error), argv, row)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--before", required=True, help="commit before the push")
    ap.add_argument("--after", required=True, help="commit after the push")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root")
    ap.add_argument("--dry-run", action="store_true", help="check and print, launch nothing, write nothing")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    try:
        relative = pick_request(changed_files(root, args.before, args.after))
    except DriverError as err:
        print(f"gpu_run: {err}", file=sys.stderr)
        return 2
    outcome = run_request(root / relative, root=root, today=gpu_request.utc_today(), dry_run=args.dry_run)
    if outcome.argv:
        print("command: " + " ".join(outcome.argv))
    print(f"outcome: {outcome.outcome}")
    if outcome.reason:
        print(outcome.reason)
    if outcome.row:
        print(
            f"charged {outcome.row.charged_minutes} min, {outcome.row.cost} USD; ledger total {outcome.row.total} USD"
        )
    return outcome.exit_code


if __name__ == "__main__":
    sys.exit(main())
