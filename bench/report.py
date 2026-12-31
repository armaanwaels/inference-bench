"""Turn the per-cell summaries in results/ into a markdown table and one chart.

When results/repeats/ exists, add a table with bootstrap intervals from the repeated runs, and a second
chart with error bars. Without it the output is the one-run-per-cell report and nothing else.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bootstrap  # noqa: E402
import metrics  # noqa: E402
from bootstrap import Interval  # noqa: E402
from matrix import Cell  # noqa: E402

import runs  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPEATS_CHART = "tokens_per_sec_repeats.png"
GPU_USD_PER_SECOND = {"L4": 0.000222, "A10": 0.000306}


def load() -> tuple[list[dict], list[dict]]:
    """Cell summaries and cold-start records, kept apart by filename."""
    summaries, cold = [], []
    for path in sorted(RESULTS.glob("*.json")):
        record = json.loads(path.read_text())
        (cold if path.name.startswith("coldstart-") else summaries).append(record)
    if not summaries:
        sys.exit(f"no summaries in {RESULTS}; run `make bench` first")
    return summaries, cold


def cost_per_million_output_tokens(s: dict) -> float | None:
    price = GPU_USD_PER_SECOND.get(s["gpu"])
    if not price or not s["output_tokens_per_s"]:
        return None
    return price / s["output_tokens_per_s"] * 1_000_000


def table(summaries: list[dict]) -> str:
    head = (
        "| Engine | Prefix cache | Bucket | Concurrency | Output tok/s | TTFT p50 ms | TTFT p95 ms |"
        " TTFT p99 ms | Latency p95 ms | $/1M output tokens |"
    )
    rows = [head, "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(summaries, key=lambda x: (x["engine"], x["prefix_caching"], x["bucket"], x["concurrency"])):
        cost = cost_per_million_output_tokens(s)
        rows.append(
            f"| {s['engine']} | {'on' if s['prefix_caching'] else 'off'} | {s['bucket']} | {s['concurrency']} |"
            f" {s['output_tokens_per_s']:.1f} | {s['ttft_ms']['p50']:.0f} | {s['ttft_ms']['p95']:.0f} |"
            f" {s['ttft_ms']['p99']:.0f} | {s['latency_ms']['p95']:.0f} |"
            f" {'' if cost is None else f'${cost:.2f}'} |"
        )
    first = summaries[0]
    commits = sorted({s["commit"] for s in summaries})
    stamps = sorted(s["timestamp_utc"] for s in summaries)
    rows.append("")
    rows.append(
        f"Model {first['model']}, dtype {first['dtype']}, GPU {first['gpu']}, "
        f"max_tokens {first['max_tokens']}. Cells measured between {stamps[0]} and {stamps[-1]} "
        f"at commit{'s' if len(commits) > 1 else ''} {', '.join(commits)}. Each cell's own commit and "
        f"timestamp are in its JSON file."
    )
    return "\n".join(rows) + "\n"


def cold_start_table(cold: list[dict]) -> str:
    if not cold:
        return ""
    rows = [
        "",
        "## Cold start",
        "",
        "Time from launching the server process to the first healthy response, then the discarded"
        " warm-up pass. Neither is in the measurements above.",
        "",
        "| Engine | Prefix cache | Server ready (s) | Warm-up (s) |",
        "|---|---|---|---|",
    ]
    for c in sorted(cold, key=lambda x: (x["engine"], not x["prefix_caching"])):
        rows.append(
            f"| {c['engine']} | {'on' if c['prefix_caching'] else 'off'} |"
            f" {c['server_ready_s']:.0f} | {c['warm_up_s']:.0f} |"
        )
    return "\n".join(rows) + "\n"


def environment_block(cold: list[dict]) -> str:
    if not cold:
        return ""
    rows = ["", "## Environment", ""]
    for c in sorted(cold, key=lambda x: (x["engine"], not x["prefix_caching"])):
        rows += [
            f"**{c['engine']} {c['engine_version']}, prefix caching {'on' if c['prefix_caching'] else 'off'}**",
            "",
            f"- GPU: {c['gpu_name']}, driver {c['driver_version']}, {c['gpu_memory_total']}",
            f"- Base image: {c['cuda_base_image']}",
            f"- torch {c['torch_version']}, dtype {c['dtype']}, max model len {c['max_model_len']},"
            f" gpu memory fraction {c['gpu_memory_fraction']}",
            f"- Model: {c['model']} revision {c['model_revision'] or 'unrecorded'}",
            f"- Server flags: `{' '.join(c['server_flags'])}`",
            "",
        ]
    return "\n".join(rows)


@dataclass(frozen=True)
class Repeats:
    """A run set and the intervals of its cells. A cell with too few runs has no entry in `intervals`."""

    run_set: runs.RunSet
    intervals: dict[Cell, metrics.CellIntervals]


def load_repeats(directory: Path, **settings) -> Repeats | None:
    """The repeated runs in results/repeats/, or None when there are none.

    Raises ValueError on a run set that cannot be read, so a damaged pass is never a silent gap.
    `settings` (level, resamples, seed) go to the bootstrap.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    run_set = runs.load_run_set(directory)
    intervals = {
        cell: metrics.cell_intervals(cell_runs, **settings)
        for cell, cell_runs in run_set.cells.items()
        if len(cell_runs) >= bootstrap.MIN_VALUES
    }
    return Repeats(run_set, intervals)


def _table_order(cell: Cell) -> tuple:
    return (cell.engine, cell.prefix_caching, cell.bucket, cell.concurrency)


def _interval_text(iv: Interval, digits: int) -> str:
    return f"{iv.estimate:.{digits}f} [{iv.low:.{digits}f}, {iv.high:.{digits}f}]"


def repeats_section(repeats: Repeats | None) -> str:
    """Markdown for the repeated runs, or "" when there are none. No number without an interval."""
    if repeats is None:
        return ""
    run_set, intervals = repeats.run_set, repeats.intervals
    n = len(run_set.runs)
    passes = f"{n} pass{'es' if n != 1 else ''} ({', '.join(run_set.runs)})"
    lines = [
        "",
        "## Repeated runs",
        "",
        f"{passes} of the matrix, separate from the table at the top of this file, which is one run per cell.",
    ]
    if not intervals:
        lines[-1] += f" An interval needs at least {bootstrap.MIN_VALUES} runs of a cell, so there is none yet."
        return "\n".join(lines) + "\n"

    iv = next(iter(intervals.values())).throughput
    lines += [
        f"Each entry is the estimate and its {iv.level * 100:g}% bootstrap interval ({iv.resamples} resamples,"
        f" seed {iv.seed}). Output tok/s is the mean over runs, resampled over runs. The other columns are"
        " nearest rank percentiles of the requests of all runs together, resampled over runs and then over"
        " requests inside each run. With this few runs an interval describes the runs that exist. It cannot"
        " reach past the slowest request seen, so the true p99 can be higher than its upper end.",
        "",
        "| Engine | Prefix cache | Bucket | Concurrency | Runs | Requests | Failed | Output tok/s | TTFT p50 ms |"
        " TTFT p95 ms | TTFT p99 ms | Latency p95 ms |",
        "|" + "---|" * 12,
    ]
    for cell in sorted(intervals, key=_table_order):
        ci = intervals[cell]
        entries = [
            cell.engine,
            "on" if cell.prefix_caching else "off",
            cell.bucket,
            cell.concurrency,
            len(ci.runs),
            ci.requests,
            ci.failed,
            _interval_text(ci.throughput, 1),
            *(_interval_text(ci.ttft_ms[p], 0) for p in ("p50", "p95", "p99")),
            _interval_text(ci.latency_ms["p95"], 0),
        ]
        lines.append("| " + " | ".join(str(e) for e in entries) + " |")

    short = sorted((c for c in run_set.expected if c not in intervals), key=_table_order)
    if short:
        named = ", ".join(f"{c.label} ({len(run_set.cells.get(c, ()))})" for c in short)
        lines += ["", f"No interval, fewer than {bootstrap.MIN_VALUES} runs: {named}."]

    cell_runs = [cr for crs in run_set.cells.values() for cr in crs]
    setup = cell_runs[0].setup
    versions = sorted({f"{cr.cell.engine} {cr.setup['engine_version']}" for cr in cell_runs})
    commits = sorted({str(cr.summary.get("commit", "unrecorded")) for cr in cell_runs})
    lines += [
        "",
        f"Model {setup['model']}, dtype {setup['dtype']}, GPU {setup['gpu']}, max_tokens {setup['max_tokens']},"
        f" {', '.join(versions)}, measured at commit{'s' if len(commits) > 1 else ''} {', '.join(commits)}. The"
        " files are in `results/repeats/`, one directory per pass.",
    ]
    return "\n".join(lines) + "\n"


def repeats_series(repeats: Repeats) -> dict[str, tuple[list, list, list, list]]:
    """Per chart line: concurrency, mean tokens per second, and the distance down and up to the interval ends."""
    series: dict[str, tuple[list, list, list, list]] = {}
    for cell in sorted(repeats.intervals, key=_table_order):
        if not cell.prefix_caching:
            continue
        iv = repeats.intervals[cell].throughput
        points = (cell.concurrency, iv.estimate, iv.estimate - iv.low, iv.high - iv.estimate)
        for column, value in zip(
            series.setdefault(f"{cell.engine} {cell.bucket}", ([], [], [], [])), points, strict=True
        ):
            column.append(value)
    return series


COMPARISON_FORMAT = "correctness-comparison-v1"
VERDICTS = ("pass", "fail")
BACKEND_NOTE_VERSIONS = {"0.20.2", "0.35.0"}


def _version_key(version: str) -> tuple:
    parts = str(version).split(".")
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def _read_comparison(path: Path) -> dict:
    """One comparison.json, checked against the name of its directory. Anything odd is a ValueError."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} cannot be read: {error}") from error
    if not isinstance(doc, dict) or doc.get("format") != COMPARISON_FORMAT:
        raise ValueError(f"{path} is not a {COMPARISON_FORMAT} file")
    if doc.get("verdict") not in VERDICTS:
        raise ValueError(f"{path} has verdict {doc.get('verdict')!r}, expected pass or fail")
    try:
        engine = doc["reference"]["engine"]
        profile = doc["reference"]["settings"]["profile"]
        name = f"{engine['name']}-{engine['version']}-{engine['mode']}-{profile}"
        doc["conditions"], doc["stability"]  # noqa: B018
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} is missing a field: {error}") from error
    if name != path.parent.name:
        raise ValueError(f"{path} is for {name}, which does not match its directory {path.parent.name}")
    return doc


def counts_text(entry: dict) -> str:
    """'3 of 16 differ, from token 5, 2 failed, 1 no reference', leaving out the parts that are zero."""
    counts = entry["counts"]
    text = f"{counts['mismatch']} of {counts['outputs']} differ"
    if entry.get("first_position") is not None:
        text += f", from token {entry['first_position']}"
    if counts.get("failed"):
        text += f", {counts['failed']} failed"
    if counts.get("no_reference"):
        text += f", {counts['no_reference']} no reference"
    return text


def largest_gap(comparison: dict) -> float | None:
    """The largest logprob gap over the conditions and the restart check, or None if none was measured."""
    gaps = [c.get("largest_logprob_gap") for c in comparison["conditions"]]
    if comparison.get("stability"):
        gaps.append(comparison["stability"]["restart"].get("largest_logprob_gap"))
    gaps = [g for g in gaps if g is not None]
    return max(gaps) if gaps else None


def correctness_section(directory: Path) -> str:
    """Markdown for the comparison.json files in results/correctness/<cell>/, or "" when there are none.

    Raises ValueError on a file that cannot be read, so a damaged result is never a silent gap.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return ""
    cells = sorted(p for p in directory.iterdir() if p.is_dir())
    if not cells:
        return ""
    docs = [_read_comparison(p / "comparison.json") for p in cells if (p / "comparison.json").is_file()]
    incomplete = [p.name for p in cells if not (p / "comparison.json").is_file()]

    def key(doc: dict) -> tuple:
        engine = doc["reference"]["engine"]
        return (
            engine["name"],
            _version_key(engine["version"]),
            engine["mode"],
            doc["reference"]["settings"]["profile"],
        )

    docs.sort(key=key)
    conditions: list[str] = []
    for doc in docs:
        for entry in doc["conditions"]:
            if entry["condition"]["name"] not in conditions:
                conditions.append(entry["condition"]["name"])

    lines = [
        "",
        "## Correctness",
        "",
        "Each cell sends the same prompts with the same settings alone (the reference pass) and under"
        " each condition below, and compares the output token lists. A condition `bN-fM` sends batches"
        " of N prompts with M requests in flight; `-sN` shuffles the order with seed N and `-gN` adds N"
        " streams of background requests. Restart compares the reference pass of a second fresh server"
        " with the first. Cold compares the first request of each server with its warm repeat. The"
        " token lists decide the verdict; the logprob gap is reported next to them. Every cell runs"
        " with prefix caching off. One run of the suite per cell.",
        "",
    ]
    if docs:
        head = ["Engine", "Version", "Mode", "Profile", "Verdict", "Restart", "Cold", *conditions]
        head += ["Largest logprob gap", "On mismatch"]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "---|" * len(head))
        reasons: list[str] = []
        for doc in docs:
            ref = doc["reference"]
            engine, settings = ref["engine"], ref["settings"]
            stable = doc["stability"]
            restart = "not run" if stable is None else counts_text(stable["restart"])
            cold = "not run" if stable is None else ", ".join(c["verdict"].replace("_", " ") for c in stable["cold"])
            by_name = {c["condition"]["name"]: c for c in doc["conditions"]}
            gap = largest_gap(doc)
            rule = (ref.get("expectation") or {}).get("mismatch", "fail")
            if rule == "report":
                reason = (ref.get("expectation") or {}).get("reason")
                if reason and reason not in reasons:
                    reasons.append(reason)
            cells = [
                engine["name"],
                engine["version"],
                engine["mode"],
                settings["profile"],
                doc["verdict"],
                restart,
                cold,
                *(counts_text(by_name[n]) if n in by_name else "not run" for n in conditions),
                "none" if gap is None else f"{gap:.4g}",
                "report only" if rule == "report" else "fail",
            ]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
        prompt_sets = sorted(
            {
                f"{d['reference']['prompt_set']['name']} (sha256 {d['reference']['prompt_set']['sha256'][:12]})"
                for d in docs
            }
        )
        max_tokens = sorted({str(d["reference"]["settings"]["max_tokens"]) for d in docs})
        profiles = sorted(
            {
                f"{d['reference']['settings']['profile']} (temperature {d['reference']['settings']['temperature']},"
                f" top_p {d['reference']['settings']['top_p']}, seed {d['reference']['settings']['seed']})"
                for d in docs
            }
        )
        lines.append(
            f"Prompt set {', '.join(prompt_sets)}, max_tokens {', '.join(max_tokens)}. Profiles: {'; '.join(profiles)}."
            " Each cell's files are in `results/correctness/<cell>/`."
        )
        for reason in reasons:
            lines += ["", f'On mismatch "report only": {reason}. Such a mismatch is shown and does not fail the gate.']
        vllm_versions = {
            d["reference"]["engine"]["version"] for d in docs if d["reference"]["engine"]["name"] == "vllm"
        }
        if BACKEND_NOTE_VERSIONS <= vllm_versions:
            lines += [
                "",
                "vLLM 0.35.0 serves this model through its Transformers backend and the pin 0.20.2 through"
                " vLLM's own model code (read in the released source, see `AUTOPILOT/UPSTREAM.md`), so a"
                " difference between the two vLLM versions can come from that.",
            ]
    if incomplete:
        lines += ["", f"Incomplete, no comparison.json: {', '.join(incomplete)}."]
    return "\n".join(lines) + "\n"


def _new_chart():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt.subplots(figsize=(7, 4.5))


def _save_chart(fig, ax, title: str, path: Path) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xlabel("concurrent requests")
    ax.set_ylabel("output tokens / second")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def chart(summaries: list[dict], path: Path) -> None:
    fig, ax = _new_chart()
    for engine in sorted({s["engine"] for s in summaries}):
        for bucket in sorted({s["bucket"] for s in summaries}):
            points = sorted(
                (s["concurrency"], s["output_tokens_per_s"])
                for s in summaries
                if s["engine"] == engine and s["bucket"] == bucket and s["prefix_caching"]
            )
            if points:
                xs, ys = zip(*points, strict=True)
                ax.plot(xs, ys, marker="o", label=f"{engine} {bucket}")
    _save_chart(fig, ax, f"{summaries[0]['model']} on {summaries[0]['gpu']}", path)


def repeats_chart(repeats: Repeats, path: Path) -> None:
    fig, ax = _new_chart()
    for label, (xs, ys, below, above) in repeats_series(repeats).items():
        ax.errorbar(xs, ys, yerr=[below, above], marker="o", capsize=3, label=label)
    first = next(iter(repeats.intervals.values()))
    setup = repeats.run_set.cells[first.cell][0].setup
    counts = sorted({len(ci.runs) for ci in repeats.intervals.values()})
    n = f"{counts[0]} runs" if len(counts) == 1 else f"{counts[0]} to {counts[-1]} runs"
    title = f"{setup['model']} on {setup['gpu']}, mean of {n}, {first.throughput.level * 100:g}% interval"
    _save_chart(fig, ax, title, path)


def main() -> None:
    summaries, cold = load()
    try:
        repeats = load_repeats(RESULTS / "repeats")
        extra = repeats_section(repeats) + correctness_section(RESULTS / "correctness")
    except ValueError as error:
        sys.exit(f"report: {error}")
    (RESULTS / "summary.md").write_text(table(summaries) + cold_start_table(cold) + environment_block(cold) + extra)
    chart(summaries, RESULTS / "tokens_per_sec.png")
    print(f"wrote {RESULTS / 'summary.md'} and {RESULTS / 'tokens_per_sec.png'} from {len(summaries)} cells")
    if repeats is not None and repeats.intervals:
        repeats_chart(repeats, RESULTS / REPEATS_CHART)
        print(f"wrote {RESULTS / REPEATS_CHART} from {len(repeats.run_set.runs)} passes")


if __name__ == "__main__":
    main()
