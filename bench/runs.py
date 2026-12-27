"""Run sets: read the repeated passes in results/repeats/rNN/ and group them by cell.

Standard library only. Slice 26 computes intervals from what this returns, and the gate (slices
31 and 34) compares a baseline run set with a candidate run set.

Layout read (written by `modal_app.py repeats` and the Go load generator):

- `<root>/rNN/` is one pass, r01 to r99. Any other directory under the root is refused.
- In a pass, each cell is a summary `<engine>-<bucket>-c<concurrency>[-nocache].json` and its
  per-request records `<same stem>.jsonl`, one JSON object per request. `coldstart-*.json` files
  are skipped. Any other file is refused.

What is refused, as `RunSetError`, and never turned into a run set:

- No pass, a pass with no cell files, a summary without its records or records without their
  summary, a cell that is not in the expected cells (the matrix by default).
- A summary that is not JSON, lacks a field, or whose engine, bucket, concurrency or prefix
  caching disagree with its file name.
- Records that are not JSON objects, lack a field, belong to another cell, carry a time that is
  not a finite number of zero or more, or whose count or failed count differs from the summary.
- Runs that were not set up the same way. Within one cell every pass must agree on every field in
  `SETUP_FIELDS`. Across the whole set model, model revision, dtype, GPU and max_tokens must agree,
  and each engine has one engine version. Commit and timestamp may differ.

Cells that a pass does not have are not an error. They are listed in `RunSet.missing`, and
`RunSet.complete_cells()` gives the cells every pass has.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from matrix import Cell, matrix  # noqa: E402

RUN_DIR = re.compile(r"^r(0[1-9]|[1-9][0-9])$")
CELL_FILE = re.compile(r"^(?P<engine>[a-z]+)-(?P<bucket>[a-z]+)-c(?P<concurrency>[0-9]+)(?P<nocache>-nocache)?$")
COLDSTART = re.compile(r"^coldstart-[A-Za-z0-9_-]+\.json$")

SETUP_FIELDS = ("model", "model_revision", "dtype", "gpu", "engine_version", "server_flags", "max_tokens")
SET_WIDE_FIELDS = ("model", "model_revision", "dtype", "gpu", "max_tokens")
SUMMARY_FIELDS = (
    "engine",
    "model",
    "dtype",
    "gpu",
    "bucket",
    "concurrency",
    "prefix_caching",
    "requests",
    "errors",
    "max_tokens",
    "output_tokens",
    "wall_seconds",
    "output_tokens_per_s",
    "ttft_ms",
    "latency_ms",
    "environment",
    "server_flags",
)
ENVIRONMENT_FIELDS = ("engine_version", "model_revision")
RECORD_FIELDS = ("index", "engine", "bucket", "concurrency", "ttft_ms", "latency_ms", "completion_tokens")
RECORD_TIMES = ("ttft_ms", "latency_ms")


class RunSetError(ValueError):
    """The files cannot be read as one run set."""


@dataclass(frozen=True)
class CellRun:
    """One cell in one pass: its summary, its per-request records, and how it was set up."""

    run: str
    cell: Cell
    summary: dict
    records: tuple[dict, ...]
    setup: dict

    @property
    def ok_records(self) -> tuple[dict, ...]:
        return tuple(r for r in self.records if not r.get("error"))


@dataclass(frozen=True)
class RunSet:
    root: Path
    runs: tuple[str, ...]
    cells: dict[Cell, tuple[CellRun, ...]]
    missing: dict[str, tuple[Cell, ...]]
    expected: tuple[Cell, ...]

    def complete_cells(self) -> list[Cell]:
        """The cells that every pass has, in matrix order."""
        return [c for c, crs in self.cells.items() if len(crs) == len(self.runs)]


def _load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise RunSetError(f"{path}: not readable as JSON ({err})") from err


def _finite_non_negative(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def _cell_from_name(path: Path, expected: tuple[Cell, ...]) -> Cell:
    m = CELL_FILE.match(path.name.removesuffix(path.suffix))
    if not m:
        raise RunSetError(f"{path}: not a cell file name")
    cell = Cell(m["engine"], int(m["concurrency"]), m["bucket"], prefix_caching=not m["nocache"])
    if cell not in expected:
        raise RunSetError(f"{path}: {cell.label} is not a cell of the matrix")
    return cell


def _check_summary(path: Path, cell: Cell, summary: object) -> dict:
    if not isinstance(summary, dict):
        raise RunSetError(f"{path}: a summary must be a JSON object")
    absent = [k for k in SUMMARY_FIELDS if k not in summary]
    if absent:
        raise RunSetError(f"{path}: summary lacks {', '.join(absent)}")
    env = summary["environment"]
    if not isinstance(env, dict):
        raise RunSetError(f"{path}: environment must be a JSON object")
    absent = [k for k in ENVIRONMENT_FIELDS if k not in env]
    if absent:
        raise RunSetError(f"{path}: environment lacks {', '.join(absent)}")
    named = {
        "engine": cell.engine,
        "bucket": cell.bucket,
        "concurrency": cell.concurrency,
        "prefix_caching": cell.prefix_caching,
    }
    for key, want in named.items():
        if summary[key] != want or type(summary[key]) is not type(want):
            raise RunSetError(f"{path}: {key} is {summary[key]!r} but the file name says {want!r}")
    for key in ("requests", "errors", "max_tokens"):
        v = summary[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise RunSetError(f"{path}: {key} must be a whole number of zero or more, got {v!r}")
    if not isinstance(summary["server_flags"], list):
        raise RunSetError(f"{path}: server_flags must be a list")
    return summary


def _load_records(path: Path, cell: Cell, summary: dict) -> tuple[dict, ...]:
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as err:
        raise RunSetError(f"{path}: not readable ({err})") from err
    records = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        where = f"{path}, line {number}"
        try:
            r = json.loads(line)
        except json.JSONDecodeError as err:
            raise RunSetError(f"{where}: not JSON ({err})") from err
        if not isinstance(r, dict):
            raise RunSetError(f"{where}: a record must be a JSON object")
        absent = [k for k in RECORD_FIELDS if k not in r]
        if absent:
            raise RunSetError(f"{where}: record lacks {', '.join(absent)}")
        for key, want in (("engine", cell.engine), ("bucket", cell.bucket), ("concurrency", cell.concurrency)):
            if r[key] != want:
                raise RunSetError(f"{where}: {key} is {r[key]!r}, this file is {cell.label}")
        for key in RECORD_TIMES:
            if not _finite_non_negative(r[key]):
                raise RunSetError(f"{where}: {key} must be a finite number of zero or more, got {r[key]!r}")
        records.append(r)
    if len(records) != summary["requests"]:
        raise RunSetError(f"{path}: {len(records)} records, summary says {summary['requests']}")
    failed = sum(1 for r in records if r.get("error"))
    if failed != summary["errors"]:
        raise RunSetError(f"{path}: {failed} failed records, summary says {summary['errors']}")
    return tuple(records)


def _setup(summary: dict) -> dict:
    env = summary["environment"]
    return {
        "model": summary["model"],
        "model_revision": env["model_revision"],
        "dtype": summary["dtype"],
        "gpu": summary["gpu"],
        "engine_version": env["engine_version"],
        "server_flags": tuple(summary["server_flags"]),
        "max_tokens": summary["max_tokens"],
    }


def load_run(run_dir: Path, expected: tuple[Cell, ...]) -> list[CellRun]:
    """The cells of one pass, in matrix order."""
    run = run_dir.name
    summaries: dict[str, Path] = {}
    record_files: dict[str, Path] = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_dir():
            raise RunSetError(f"{path}: a pass holds files only")
        if COLDSTART.match(path.name):
            continue
        if path.suffix == ".json":
            summaries[path.stem] = path
        elif path.suffix == ".jsonl":
            record_files[path.stem] = path
        else:
            raise RunSetError(f"{path}: not a cell file or a cold start file ({path.name})")
    if not summaries and not record_files:
        raise RunSetError(f"{run} has no cell files ({run_dir})")
    for stem_name in sorted(set(record_files) - set(summaries)):
        raise RunSetError(f"{record_files[stem_name]}: records with no summary next to them")
    out = []
    for stem_name, path in summaries.items():
        if stem_name not in record_files:
            raise RunSetError(f"{path}: no per-request records next to it ({stem_name}.jsonl)")
        cell = _cell_from_name(path, expected)
        summary = _check_summary(path, cell, _load_json(path))
        records = _load_records(record_files[stem_name], cell, summary)
        out.append(CellRun(run=run, cell=cell, summary=summary, records=records, setup=_setup(summary)))
    order = {c: i for i, c in enumerate(expected)}
    return sorted(out, key=lambda cr: order[cr.cell])


def _check_same_setup(cell_runs: list[CellRun]) -> None:
    # Within a cell: every field.
    by_cell: dict[Cell, list[CellRun]] = {}
    for cr in cell_runs:
        by_cell.setdefault(cr.cell, []).append(cr)
    for cell, crs in by_cell.items():
        first = crs[0]
        for cr in crs[1:]:
            for key in SETUP_FIELDS:
                if cr.setup[key] != first.setup[key]:
                    raise RunSetError(
                        f"{cell.label}: {key} differs between {first.run} ({first.setup[key]!r})"
                        f" and {cr.run} ({cr.setup[key]!r}); runs set up differently are not mixed"
                    )
    # Across the set: the fields that do not depend on the engine, and one version per engine.
    first = cell_runs[0]
    for cr in cell_runs[1:]:
        for key in SET_WIDE_FIELDS:
            if cr.setup[key] != first.setup[key]:
                raise RunSetError(
                    f"{key} differs between {first.cell.label} in {first.run} ({first.setup[key]!r})"
                    f" and {cr.cell.label} in {cr.run} ({cr.setup[key]!r}); one run set has one {key}"
                )
    per_engine: dict[str, CellRun] = {}
    for cr in cell_runs:
        seen = per_engine.setdefault(cr.cell.engine, cr)
        if cr.setup["engine_version"] != seen.setup["engine_version"]:
            raise RunSetError(
                f"engine_version of {cr.cell.engine} differs between {seen.cell.label} in {seen.run}"
                f" ({seen.setup['engine_version']!r}) and {cr.cell.label} in {cr.run}"
                f" ({cr.setup['engine_version']!r}); one run set has one version per engine"
            )


def load_run_set(root: Path, expected: list[Cell] | None = None) -> RunSet:
    """Read every pass under `root` and group the cells. Raises RunSetError on bad input."""
    root = Path(root)
    if not root.is_dir():
        raise RunSetError(f"{root}: not a directory")
    want = tuple(expected if expected is not None else matrix())
    run_dirs = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if not RUN_DIR.match(path.name):
            raise RunSetError(f"{path}: not a run directory (expected r01 to r99)")
        run_dirs.append(path)
    if not run_dirs:
        raise RunSetError(f"{root}: no run directories (r01 to r99)")
    all_runs: list[CellRun] = []
    missing: dict[str, tuple[Cell, ...]] = {}
    for run_dir in run_dirs:
        loaded = load_run(run_dir, want)
        have = {cr.cell for cr in loaded}
        missing[run_dir.name] = tuple(c for c in want if c not in have)
        all_runs.extend(loaded)
    _check_same_setup(all_runs)
    cells = {c: tuple(cr for cr in all_runs if cr.cell == c) for c in want}
    return RunSet(
        root=root,
        runs=tuple(p.name for p in run_dirs),
        cells={c: crs for c, crs in cells.items() if crs},
        missing=missing,
        expected=want,
    )


def describe(rs: RunSet) -> str:
    n = len(rs.runs)
    lines = [f"{rs.root}: {n} run{'s' if n != 1 else ''} ({', '.join(rs.runs)})"]
    for cell, crs in rs.cells.items():
        lines.append(f"  {cell.label}: {len(crs)} run{'s' if len(crs) != 1 else ''}")
    for run, cells in rs.missing.items():
        if cells:
            lines.append(f"{run} is missing: {', '.join(c.label for c in cells)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, nargs="?", default=Path("results/repeats"))
    args = ap.parse_args(argv)
    try:
        rs = load_run_set(args.root)
    except RunSetError as err:
        print(f"runs: {err}", file=sys.stderr)
        return 2
    print(describe(rs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
