"""Correctness passes on Modal: one app per engine version, one L4, the runner next to the engine.

    modal run bench/modal_correctness.py::vllm_0_35_0                     # prints the estimate only
    modal run bench/modal_correctness.py::vllm_0_35_0 --confirm           # both modes
    modal run bench/modal_correctness.py::sglang_0_5_2 --confirm --modes default

Each engine version has its own app, because `modal run` creates every function of an app before
it starts and so builds every image of the app (read in modal 1.5.5, runner.py). One image tag that
does not exist can then stop only its own version, never the others or bench/modal_app.py.

Inside the container bench/correctness_run.py runs every pass of each mode asked for, writing
to a staging directory on the volume under a run id. Back on the local side, only cells whose
directory has comparison.json are pulled into results/correctness/<cell>/. A cell that is already
there is refused before anything is launched. Exit code 1 when a mode stopped early or a cell came
back incomplete.

The image keeps the files at /root/inference-bench/bench/..., because every result file records
the prompt set path relative to the parent of bench/ (bench/correctness.py). The weights are read
from the same volume as bench/modal_app.py; a container that finds them missing downloads them
first, which costs GPU time once.
"""

from __future__ import annotations

import datetime
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath

import modal
from modal.volume import FileEntryType

# Locally this is bench/. In the container this file is in /root and the rest of bench/ is below
# IMAGE_ROOT, so both are put on the path.
IMAGE_ROOT = "/root/inference-bench"
for _path in (str(Path(__file__).resolve().parent), f"{IMAGE_ROOT}/bench"):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from matrix import (  # noqa: E402
    CONTAINER_CORES,
    CONTAINER_GIB,
    ENGINE_IMAGES,
    FUNCTION_TIMEOUT_S,
    GPU,
    MODEL,
    MODES,
    CorrectnessCell,
    correctness_cells,
    correctness_estimate,
    engine_image,
)

# Everything the container needs from this repository, by path from the repository root.
IMAGE_FILES = (
    "bench/matrix.py",
    "bench/engine_server.py",
    "bench/correctness.py",
    "bench/correctness_client.py",
    "bench/correctness_compare.py",
    "bench/correctness_run.py",
    "bench/prompts/correctness_v1.jsonl",
)
REMOTE_STAGING = "correctness-staging"
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
COMPARISON = "comparison.json"

vol = modal.Volume.from_name("inference-bench", create_if_missing=True)


# Pure helpers, tested in tests/test_modal_correctness.py


def entrypoint_name(engine: str, version: str) -> str:
    return f"{engine}_{version.replace('.', '_')}"


def cells_by_mode(engine: str, version: str, modes: str) -> dict[str, list[CorrectnessCell]]:
    """The correctness cells of one engine version, grouped by mode in the order asked for."""
    wanted = [m.strip() for m in modes.split(",") if m.strip()]
    if not wanted:
        raise ValueError("no mode was asked for")
    if len(set(wanted)) != len(wanted):
        raise ValueError(f"a mode is listed twice in {modes!r}")
    unknown = [m for m in wanted if m not in MODES]
    if unknown:
        raise ValueError(f"unknown mode {unknown[0]!r}, expected one of {', '.join(MODES)}")
    groups = {}
    for mode in wanted:
        cells = [c for c in correctness_cells() if (c.engine, c.version, c.mode) == (engine, version, mode)]
        if not cells:
            raise ValueError(f"there are no correctness cells for {engine} {version} in {mode} mode")
        groups[mode] = cells
    return groups


def remote_dir(run_id: str, engine: str, version: str) -> str:
    """Where one run writes its cell directories on the volume. Never under results/."""
    if not RUN_ID.match(run_id) or ".." in run_id:
        raise ValueError(f"a run id must be letters, digits, dots, dashes or underscores, got {run_id!r}")
    return f"{REMOTE_STAGING}/{run_id}/{engine}-{version}"


def pull_targets(
    entries: Sequence[tuple[str, bool]], remote: str, local_root: Path
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Map the files of complete cells on the volume to local paths, and name the incomplete cells.

    entries are (path, is_file) as a recursive listing of remote gives them. A path may be from the
    volume root or from remote, with or without a leading slash, because this was not checked
    against a real listing. Every file must be directly in one cell directory below remote. A cell
    is complete when it has comparison.json, which the runner writes last.
    """
    files: dict[str, list[str]] = {}
    cells: set[str] = set()
    base = PurePosixPath(remote).parts
    for path, is_file in entries:
        parts = PurePosixPath(path.lstrip("/")).parts
        inside = all(p not in ("", ".", "..") for p in parts)
        below = parts[len(base) :] if parts[: len(base)] == base else parts
        if not is_file:
            if not inside or len(below) != 1:
                raise ValueError(f"{path} is not a cell directory directly in {remote}")
            cells.add(below[0])
            continue
        if not inside or len(below) != 2:
            raise ValueError(f"{path} is not a file directly in a cell directory of {remote}")
        cells.add(below[0])
        files.setdefault(below[0], []).append(below[1])
    complete = sorted(cell for cell in files if COMPARISON in files[cell])
    if not complete:
        raise ValueError(f"no cell in {remote} has {COMPARISON}, so no cell finished")
    targets = [
        (f"{remote}/{cell}/{name}", Path(local_root) / cell / name) for cell in complete for name in sorted(files[cell])
    ]
    return targets, sorted(cells - set(complete))


def refuse_existing(local_root: Path, cells: Sequence[CorrectnessCell]) -> None:
    for cell in cells:
        if (Path(local_root) / cell.name).exists():
            raise FileExistsError(f"refusing to overwrite {Path(local_root) / cell.name}")


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def launch(
    engine: str,
    version: str,
    modes: str,
    *,
    confirm: bool,
    run: Callable[[str, str, str], list[dict]],
    pull: Callable[[str, Path], tuple[list, list[str]]],
    results: Path = Path("results"),
    commit: str | None = None,
) -> int:
    """The local side of a run: estimate, refusals, the container, then the pull. Returns the exit code."""
    groups = cells_by_mode(engine, version, modes)
    cells = [c for group in groups.values() for c in group]
    est = correctness_estimate(cells)
    print(
        f"{len(cells)} correctness cells of {engine} {version} ({', '.join(groups)}) on one {GPU}"
        f" into results/correctness/, about {est['total_seconds'] / 60:.1f} GPU-minutes,"
        f" estimated ${est['total_usd']:.2f}",
        flush=True,
    )
    if not confirm:
        print("Nothing was launched. Re-run with --confirm to spend money.")
        return 0
    local_root = Path(results) / "correctness"
    refuse_existing(local_root, cells)
    commit = _commit() if commit is None else commit
    run_id = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{commit or 'nocommit'}"
    report = run(",".join(groups), commit, run_id)
    for mode in report:
        print(f"== {mode['mode']}: {'done' if mode['ok'] else 'stopped: ' + mode.get('error', '')}", flush=True)
    pulled, incomplete = pull(remote_dir(run_id, engine, version), local_root)
    print(f"pulled {len(pulled)} files into {local_root}", flush=True)
    for cell in incomplete:
        print(f"incomplete, not pulled: {cell}", flush=True)
    return 1 if incomplete or not all(mode["ok"] for mode in report) else 0


# The container side


def correctness_image(engine: str, version: str) -> modal.Image:
    """The engine packages of matrix.ENGINE_IMAGES and the files of IMAGE_FILES. No load generator."""
    spec = engine_image(engine, version)
    if spec.cuda_base:
        image = modal.Image.from_registry(spec.cuda_base, add_python="3.11").apt_install("libnuma1")
    else:
        image = modal.Image.debian_slim(python_version="3.11")
    image = image.pip_install(*spec.packages).env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
    for name in IMAGE_FILES:
        image = image.add_local_file(name, f"{IMAGE_ROOT}/{name}", copy=True)
    return image


def _run(engine: str, version: str, modes: str, commit: str, run_id: str) -> list[dict]:
    """Every mode asked for, one after another. An engine that fails stops its mode, not the next."""
    import correctness_run
    import engine_server
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    vol.commit()
    out_dir = Path("/vol") / remote_dir(run_id, engine, version)
    environment = engine_server.environment(engine)
    report = []
    try:
        for mode, cells in cells_by_mode(engine, version, modes).items():
            command = engine_server.server_command(engine, prefix_caching=False, mode=mode)
            start = correctness_run.engine_starts(engine, mode, command, engine_server.PORT)
            print(f"== {engine} {version} {mode}: {', '.join(c.name for c in cells)}", flush=True)
            try:
                correctness_run.run_mode(cells, start=start, out_dir=out_dir, environment=environment, commit=commit)
                report.append({"mode": mode, "ok": True})
            except correctness_run.EngineError as err:
                report.append({"mode": mode, "ok": False, "error": str(err)[:500]})
            vol.commit()
    finally:
        vol.commit()
    return report


def _pull(remote: str, local_root: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    entries = [(e.path, e.type == FileEntryType.FILE) for e in vol.listdir(remote, recursive=True)]
    targets, incomplete = pull_targets(entries, remote, local_root)
    for source, local in targets:
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "xb") as out:  # never overwrites
            out.write(b"".join(vol.read_file(source)))
    return targets, incomplete


def _app(engine: str, version: str) -> modal.App:
    return modal.App(f"inference-bench-correctness-{engine}-{version.replace('.', '-')}")


def _gpu_function(app: modal.App, engine: str, version: str):
    return app.function(
        image=correctness_image(engine, version),
        gpu=GPU,
        volumes={"/vol": vol},
        timeout=FUNCTION_TIMEOUT_S,
        cpu=CONTAINER_CORES,
        memory=CONTAINER_GIB * 1024,
    )


# One app per engine version. Modal needs functions at module level, so each is written out.

app_vllm_0_20_2 = _app("vllm", "0.20.2")
app_vllm_0_35_0 = _app("vllm", "0.35.0")
app_sglang_0_5_2 = _app("sglang", "0.5.2")
app_sglang_1_0_0 = _app("sglang", "1.0.0")


@_gpu_function(app_vllm_0_20_2, "vllm", "0.20.2")
def run_vllm_0_20_2(modes: str, commit: str, run_id: str) -> list[dict]:
    return _run("vllm", "0.20.2", modes, commit, run_id)


@_gpu_function(app_vllm_0_35_0, "vllm", "0.35.0")
def run_vllm_0_35_0(modes: str, commit: str, run_id: str) -> list[dict]:
    return _run("vllm", "0.35.0", modes, commit, run_id)


@_gpu_function(app_sglang_0_5_2, "sglang", "0.5.2")
def run_sglang_0_5_2(modes: str, commit: str, run_id: str) -> list[dict]:
    return _run("sglang", "0.5.2", modes, commit, run_id)


@_gpu_function(app_sglang_1_0_0, "sglang", "1.0.0")
def run_sglang_1_0_0(modes: str, commit: str, run_id: str) -> list[dict]:
    return _run("sglang", "1.0.0", modes, commit, run_id)


@app_vllm_0_20_2.local_entrypoint()
def vllm_0_20_2(confirm: bool = False, modes: str = "default,deterministic") -> None:
    raise SystemExit(launch("vllm", "0.20.2", modes, confirm=confirm, run=run_vllm_0_20_2.remote, pull=_pull))


@app_vllm_0_35_0.local_entrypoint()
def vllm_0_35_0(confirm: bool = False, modes: str = "default,deterministic") -> None:
    raise SystemExit(launch("vllm", "0.35.0", modes, confirm=confirm, run=run_vllm_0_35_0.remote, pull=_pull))


@app_sglang_0_5_2.local_entrypoint()
def sglang_0_5_2(confirm: bool = False, modes: str = "default") -> None:
    raise SystemExit(launch("sglang", "0.5.2", modes, confirm=confirm, run=run_sglang_0_5_2.remote, pull=_pull))


@app_sglang_1_0_0.local_entrypoint()
def sglang_1_0_0(confirm: bool = False, modes: str = "default,deterministic") -> None:
    raise SystemExit(launch("sglang", "1.0.0", modes, confirm=confirm, run=run_sglang_1_0_0.remote, pull=_pull))


APPS = {
    ("vllm", "0.20.2"): app_vllm_0_20_2,
    ("vllm", "0.35.0"): app_vllm_0_35_0,
    ("sglang", "0.5.2"): app_sglang_0_5_2,
    ("sglang", "1.0.0"): app_sglang_1_0_0,
}
assert set(APPS) == set(ENGINE_IMAGES), "every engine version needs its own correctness app"
