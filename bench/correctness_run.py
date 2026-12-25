"""Correctness suite, part four: every pass of one engine mode, next to the engine.

run_mode takes the correctness cells (bench/matrix.py) that share an engine version and a mode,
so they differ in sampling profile only, and starts the engine twice:

    process 1   the reference pass of each profile, then every condition pass of each profile
    process 2   the reference pass of each profile again

Both processes serve the same requests up to the end of the reference passes, so a difference
between the two reference passes is a difference between processes (vLLM 58899) and not between
histories. The conditions are compared with the reference pass of their own process. Only the
first request of a process is cold, so only the first profile has a cold record.

Files, in <out_dir>/<cell name>/ for each cell:

    reference-1.json, reference-2.json   the two reference passes (bench/correctness_client.py)
    <condition name>.json                one per condition pass, for example b16-f1.json
    server.json                          what ran: the engine, the command, mode variables and
                                         start time of each process, the environment
    comparison.json                      the comparison (bench/correctness_compare.py)

comparison.json is written last, so a directory without it is incomplete. A mismatch or a failed
request is a result and does not stop the run. An engine that exits, or a reference pass in which
no request succeeded, stops it with EngineError, because what follows would only cost GPU time.

engine_starts gives the `start` argument of run_mode for a real engine process. Each process gets
its own empty VLLM_CACHE_ROOT and TRITON_CACHE_DIR: vLLM saves autotuning results on disk, so a
second process could read the pick of the first one and agree with it for the wrong reason.
SGLang sends itself a warm-up request after /v1/models already answers, so its command must skip
that request (engine_server.correctness_command), or the cold record would be its second request.
engine_starts refuses a command without the flag, and server.json records the choice.

There is no command line. The Modal entry point of slice 22b calls this module inside the engine
container. Standard library and the bench modules only.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import correctness
import correctness_client as client
import correctness_compare
import engine_server
import matrix

SERVER_FORMAT = "correctness-server-v1"
PROMPT_SET = "correctness_v1"
CONDITIONS = client.CONDITIONS + client.NEIGHBOUR_CONDITIONS
CACHE_VARIABLES = ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR")
READY_LIMIT_S = 900.0
STOP_LIMIT_S = 120.0


class EngineError(RuntimeError):
    """The engine did not start, exited, or answered nothing. The run stops."""


@dataclass(frozen=True)
class Running:
    """One started engine process. check raises EngineError when it is no longer running."""

    url: str
    ready_s: float
    details: dict = field(default_factory=dict)
    check: Callable[[], None] = lambda: None
    process: subprocess.Popen | None = None


Start = Callable[[int], AbstractContextManager[Running]]


# The passes


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_cells(cells: Sequence[matrix.CorrectnessCell], environment: Mapping, out_dir: Path) -> None:
    """Everything that can be refused before an engine is started."""
    if not cells:
        raise ValueError("no cells to run")
    if len({(c.engine, c.version, c.mode) for c in cells}) > 1:
        raise ValueError("cells that share a server must have the same engine, version and mode")
    if len({c.name for c in cells}) != len(cells):
        raise ValueError("a cell is listed twice")
    installed = environment.get("engine_version")
    if installed is not None and installed != cells[0].version:
        raise ValueError(f"the cells are for {cells[0].engine} {cells[0].version}, but {installed} is installed")
    for cell in cells:
        if (out_dir / cell.name).exists():
            raise FileExistsError(f"refusing to overwrite {out_dir / cell.name}")


def run_mode(
    cells: Sequence[matrix.CorrectnessCell],
    *,
    start: Start,
    out_dir: Path,
    model: str = matrix.MODEL,
    environment: Mapping | None = None,
    commit: str = "",
    timeout: float = client.DEFAULT_TIMEOUT_S,
) -> list[dict]:
    """Run the cells, write their files and return their comparisons, in the order of the cells.

    start(number) is a context manager that starts engine process 1 or 2 and gives a Running.
    """
    environment = dict(environment or {})
    out_dir = Path(out_dir)
    _check_cells(cells, environment, out_dir)
    prompts = correctness.load_prompt_set(PROMPT_SET)
    settings = {
        c.name: client.Settings.for_profile(c.profile, model=model, max_tokens=matrix.CORRECTNESS_MAX_TOKENS)
        for c in cells
    }
    docs: dict[str, dict[str, dict]] = {c.name: {} for c in cells}
    processes = []

    def keep(cell: matrix.CorrectnessCell, name: str, doc: dict) -> None:
        docs[cell.name][name] = doc
        _write(out_dir / cell.name / f"{name}.json", doc)
        print(f"   {cell.name} {name}: {doc['summary']['ok']} ok, {doc['summary']['failed']} failed", flush=True)

    def reference(running: Running, cell: matrix.CorrectnessCell, number: int, first: bool) -> None:
        started, cold = _now(), None
        if first:
            cold, records = client.fresh_reference_pass(running.url, prompts, settings[cell.name], timeout)
        else:
            records = client.reference_pass(running.url, prompts, settings[cell.name], timeout)
        running.check()
        doc = client.result_document(
            records, PROMPT_SET, settings[cell.name], cell.engine_record(), started, _now(), cold=cold
        )
        keep(cell, f"reference-{number}", doc)
        if doc["summary"]["ok"] == 0:
            raise EngineError(f"no request of the reference pass succeeded, the first error is: {records[0]['error']}")

    def condition(running: Running, cell: matrix.CorrectnessCell, wanted: client.Condition) -> None:
        started = _now()
        records, observed = client.condition_pass(running.url, prompts, settings[cell.name], wanted, timeout)
        running.check()
        doc = client.result_document(
            records,
            PROMPT_SET,
            settings[cell.name],
            cell.engine_record(),
            started,
            _now(),
            condition=wanted,
            observed=observed,
        )
        keep(cell, wanted.name, doc)

    for cell in cells:
        (out_dir / cell.name).mkdir(parents=True)
    for number in range(1, matrix.CORRECTNESS_ENGINE_STARTS + 1):
        with start(number) as running:
            processes.append({"number": number, "ready_s": round(running.ready_s, 1), **running.details})
            for position, cell in enumerate(cells):
                reference(running, cell, number, first=position == 0)
            if number == 1:
                for cell in cells:
                    for wanted in CONDITIONS:
                        condition(running, cell, wanted)

    comparisons = []
    for cell in cells:
        done = docs[cell.name]
        server = {
            "format": SERVER_FORMAT,
            "cell": cell.name,
            "engine": cell.engine_record(),
            "model": model,
            "prefix_caching": False,
            "commit": commit,
            "processes": processes,
            "environment": environment,
        }
        _write(out_dir / cell.name / "server.json", server)
        comparison = correctness_compare.comparison(
            done["reference-1"], [done[c.name] for c in CONDITIONS], second_reference=done["reference-2"]
        )
        _write(out_dir / cell.name / "comparison.json", comparison)
        comparisons.append(comparison)
    return comparisons


# The engine process


def server_env(engine: str, mode: str, scratch: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of one engine process: base, the mode's variables and empty cache directories.

    A mode variable found in base is dropped first, so default mode never inherits it.
    """
    env = dict(os.environ if base is None else base)
    for variables in matrix.DETERMINISTIC_ENV.values():
        for name in variables:
            env.pop(name, None)
    env.update(matrix.mode_env(engine, mode))
    for name in CACHE_VARIABLES:
        directory = Path(scratch) / name.lower()
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError(f"{directory} is not empty, so this process would not start fresh")
        env[name] = str(directory)
    return env


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def _stop(proc: subprocess.Popen, url: str, limit_s: float) -> None:
    """SIGTERM to the engine, then SIGKILL to whatever is left of its process group.

    An engine runs workers in child processes. One that outlives its parent would keep the GPU
    memory and the port that the next process needs.
    """
    proc.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=limit_s)
    # No process left gives ProcessLookupError, and on macOS PermissionError when only zombies are left.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    deadline = time.monotonic() + 10
    while _answers(url) and time.monotonic() < deadline:
        time.sleep(0.05)


def engine_starts(
    engine: str,
    mode: str,
    command: Sequence[str],
    port: int,
    *,
    ready_limit_s: float = READY_LIMIT_S,
    stop_limit_s: float = STOP_LIMIT_S,
    poll_s: float = 2.0,
) -> Start:
    """The `start` argument of run_mode: command as a child process that serves on 127.0.0.1:port.

    A command that lacks a correctness flag of its engine (engine_server.CORRECTNESS_FLAGS) is
    refused here, before anything starts: an SGLang server that sends itself its warm-up request
    would take the place of the cold record (plan slice 23b).
    """
    missing = [flag for flag in engine_server.CORRECTNESS_FLAGS[engine] if flag not in command]
    if missing:
        raise ValueError(f"the {engine} command lacks {', '.join(missing)}, so the cold record would not be first")
    url = f"http://127.0.0.1:{port}"

    @contextlib.contextmanager
    def start(number: int) -> Iterator[Running]:
        if _answers(url):
            raise EngineError(f"{url} already answers, so process {number} could not be told apart from it")
        with tempfile.TemporaryDirectory(prefix=f"engine-{number}-", ignore_cleanup_errors=True) as scratch:
            env = server_env(engine, mode, Path(scratch))
            began = time.monotonic()
            # Its own session, so the whole process group can be stopped.
            proc = subprocess.Popen(list(command), env=env, start_new_session=True)

            def check() -> None:
                if proc.poll() is not None:
                    raise EngineError(f"engine process {number} exited with code {proc.returncode}")

            try:
                while not _answers(url):
                    check()
                    if time.monotonic() - began > ready_limit_s:
                        raise EngineError(f"engine process {number} was not ready after {ready_limit_s:.0f} s")
                    time.sleep(poll_s)
                details = {
                    "command": list(command),
                    "mode_env": matrix.mode_env(engine, mode),
                    "empty_cache_dirs": list(CACHE_VARIABLES),
                    "server_warmup": engine_server.server_warmup(engine),
                }
                yield Running(url, time.monotonic() - began, details, check, proc)
            finally:
                _stop(proc, url, stop_limit_s)

    return start
