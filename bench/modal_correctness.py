"""Correctness passes on Modal: one app per engine version, one L4, the runner next to the engine.

    modal run bench/modal_correctness.py::vllm_0_35_0                     # prints the estimate only
    modal run bench/modal_correctness.py::vllm_0_35_0 --confirm           # both modes
    modal run bench/modal_correctness.py::sglang_0_5_2 --confirm --modes default
    modal run bench/modal_correctness.py::smoke_vllm_0_35_0               # the image on CPU, no GPU
    modal run bench/modal_correctness.py::cold_warm_vllm_0_35_0 --confirm # the arms of vLLM 40896

Each engine version has its own app, because `modal run` creates every function of an app before
it starts and so builds every image of the app (read in modal 1.5.5, runner.py). One image tag that
does not exist can then stop only its own version, never the others or bench/modal_app.py.

Inside the container bench/correctness_run.py runs every pass of each mode asked for, writing
to a staging directory on the volume under a run id. Back on the local side, only cells whose
directory has comparison.json are pulled into results/correctness/<cell>/. A cell that is already
there is refused before anything is launched. Exit code 1 when a mode stopped early or a cell came
back incomplete.

Each app also has a smoke entry point, smoke_<engine>_<version>. It builds the same image as the
GPU function and checks it in a CPU container (image_check): the installed engine version is the
one asked for, the engine imports (an error that only says there is no GPU counts as working),
every file of IMAGE_FILES is there, the bench modules import from the image's copy, the prompt set
matches its pinned SHA-256, and a server command builds for every mode of that version. Exit code 1
when a check fails. A correctness request waits for this check to succeed (bench/gpu_request.py).

The app of vLLM 0.35.0 also has cold_warm_vllm_0_35_0 for vLLM issue 40896. It runs the arms of
bench/cold_warm.py one after another in the same image, and pulls the finished ones into
results/cold_warm/<engine>-<version>-<arm>/ under the same rules.

The image keeps the files at /root/inference-bench/bench/..., because every result file records
the prompt set path relative to the parent of bench/ (bench/correctness.py). The weights are read
from the same volume as bench/modal_app.py; a container that finds them missing downloads them
first, which costs GPU time once.
"""

from __future__ import annotations

import datetime
import json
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
    SMOKE_TIMEOUT_S,
    ColdWarmCell,
    CorrectnessCell,
    cold_warm_cells,
    cold_warm_estimate,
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
    "bench/cold_warm.py",
    "bench/prompts/correctness_v1.jsonl",
)
REMOTE_STAGING = "correctness-staging"
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
COMPARISON = "comparison.json"

vol = modal.Volume.from_name("inference-bench", create_if_missing=True)


# Pure helpers, tested in tests/test_modal_correctness.py


def entrypoint_name(engine: str, version: str) -> str:
    return f"{engine}_{version.replace('.', '_')}"


def _names(text: str) -> list[str]:
    """The items of a comma separated argument."""
    return [item.strip() for item in text.split(",") if item.strip()]


def cells_by_mode(engine: str, version: str, modes: str) -> dict[str, list[CorrectnessCell]]:
    """The correctness cells of one engine version, grouped by mode in the order asked for."""
    wanted = _names(modes)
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


def refuse_existing(local_root: Path, cells: Sequence[CorrectnessCell | ColdWarmCell]) -> None:
    for cell in cells:
        if (Path(local_root) / cell.name).exists():
            raise FileExistsError(f"refusing to overwrite {Path(local_root) / cell.name}")


def modes_of(engine: str, version: str) -> list[str]:
    """The modes that have correctness cells for one engine version, in the order of MODES."""
    return [m for m in MODES if any((c.engine, c.version, c.mode) == (engine, version, m) for c in correctness_cells())]


# The modules a correctness run imports inside the container, and the prompt set they read.
BENCH_MODULES = (
    "correctness",
    "correctness_client",
    "correctness_compare",
    "correctness_run",
    "cold_warm",
    "engine_server",
)
PROMPT_SET = "correctness_v1"


def _bench_check(root: Path, engine: str, modes: list[str]) -> tuple[dict | None, str]:
    """Import the bench modules from root/bench in a fresh interpreter, as the container would."""
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(Path(root) / 'bench')!r})\n"
        f"import {', '.join(BENCH_MODULES)}\n"
        f"record = correctness.prompt_set_record({PROMPT_SET!r})\n"
        f"commands = {{m: engine_server.correctness_command({engine!r}, m) for m in {modes!r}}}\n"
        "print(json.dumps({'prompt_set': record['path'], 'commands': commands}))\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=root, capture_output=True, text=True)
    if done.returncode != 0:
        lines = done.stderr.strip().splitlines()
        return None, (lines[-1] if lines else f"exit code {done.returncode}")[:200]
    return json.loads(done.stdout), ""


def image_check(
    engine: str,
    version: str,
    *,
    root: Path = Path(IMAGE_ROOT),
    installed: Callable[[str], str],
    try_import: Callable[[str], tuple[int, str]],
) -> dict:
    """What a correctness container needs before a GPU is worth paying for. Runs on CPU.

    installed(engine) gives the installed package version and try_import(engine) the return code
    and stderr of `import <engine>` in a fresh interpreter; the container passes the real ones.
    """
    import engine_server  # here, so the GPU-free import path of this module stays the same

    root = Path(root)
    modes = modes_of(engine, version)
    report: dict = {"engine": engine, "version": version, "modes": modes}
    try:
        report["installed_version"] = installed(engine)
    except Exception as err:  # noqa: BLE001 - a missing package is a failed check, not a crash
        report["installed_version"] = None
        report["installed_version_error"] = f"{type(err).__name__}: {err}"[:200]
    report["version_matches"] = report["installed_version"] == version
    returncode, stderr = try_import(engine)
    report["engine_import"], error = engine_server.import_result(returncode, stderr)
    if error:
        report["engine_import_error"] = error[:200]
    report["missing_files"] = [name for name in IMAGE_FILES if not (root / name).is_file()]
    report["files_present"] = not report["missing_files"]
    result, error = _bench_check(root, engine, modes)
    report["bench_import"] = result is not None
    if error:
        report["bench_import_error"] = error
    report["prompt_set"] = result["prompt_set"] if result else None
    commands = result["commands"] if result else {}
    report["server_commands"] = bool(modes) and all("--port" in commands.get(m, []) for m in modes)
    # Plan slice 23b: the image's copy of engine_server must skip SGLang's own warm-up request too.
    flags = engine_server.CORRECTNESS_FLAGS[engine]
    report["correctness_flags"] = bool(modes) and all(all(flag in commands.get(m, []) for flag in flags) for m in modes)
    checks = (
        "version_matches",
        "engine_import",
        "files_present",
        "bench_import",
        "server_commands",
        "correctness_flags",
    )
    report["ok"] = all(report[k] for k in checks)
    return report


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def _run_and_pull(
    engine: str,
    version: str,
    selection: Sequence[str],
    cells: Sequence[CorrectnessCell | ColdWarmCell],
    local_root: Path,
    *,
    unit: str,
    run: Callable[[str, str, str], list[dict]],
    pull: Callable[[str, Path], tuple[list, list[str]]],
    commit: str | None,
) -> int:
    """After --confirm: refuse existing results, run the container, pull what finished.

    unit is the key that names each entry of the container's report ("mode" or "arm").
    """
    refuse_existing(local_root, cells)
    commit = _commit() if commit is None else commit
    run_id = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{commit or 'nocommit'}"
    report = run(",".join(selection), commit, run_id)
    for entry in report:
        print(f"== {entry[unit]}: {'done' if entry['ok'] else 'stopped: ' + entry.get('error', '')}", flush=True)
    pulled, incomplete = pull(remote_dir(run_id, engine, version), local_root)
    print(f"pulled {len(pulled)} files into {local_root}", flush=True)
    for cell in incomplete:
        print(f"incomplete, not pulled: {cell}", flush=True)
    return 1 if incomplete or not all(entry["ok"] for entry in report) else 0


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
    return _run_and_pull(
        engine, version, list(groups), cells, local_root, unit="mode", run=run, pull=pull, commit=commit
    )


def cold_warm_launch(
    engine: str,
    version: str,
    arms: str,
    *,
    confirm: bool,
    run: Callable[[str, str, str], list[dict]],
    pull: Callable[[str, Path], tuple[list, list[str]]],
    results: Path = Path("results"),
    commit: str | None = None,
) -> int:
    """The local side of a cold and warm run (vLLM 40896), with the same steps as launch."""
    cells = cold_warm_cells(engine, version, _names(arms))
    names = [c.arm.name for c in cells]
    est = cold_warm_estimate(cells)
    print(
        f"{len(cells)} cold and warm arms of {engine} {version} ({', '.join(names)}) on one {GPU}"
        f" into results/cold_warm/, about {est['total_seconds'] / 60:.1f} GPU-minutes,"
        f" estimated ${est['total_usd']:.2f}",
        flush=True,
    )
    if not confirm:
        print("Nothing was launched. Re-run with --confirm to spend money.")
        return 0
    local_root = Path(results) / "cold_warm"
    return _run_and_pull(engine, version, names, cells, local_root, unit="arm", run=run, pull=pull, commit=commit)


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


def _installed(engine: str) -> str:
    from importlib.metadata import version

    return version(engine)


def _try_import(engine: str) -> tuple[int, str]:
    done = subprocess.run([sys.executable, "-c", f"import {engine}"], capture_output=True, text=True)
    return done.returncode, done.stderr


def _smoke(engine: str, version: str) -> dict:
    return image_check(engine, version, installed=_installed, try_import=_try_import)


def smoke_launch(engine: str, version: str, *, run: Callable[[], dict]) -> int:
    """The local side of a smoke check: print the report, exit 1 when a check failed."""
    report = run()
    print(f"{engine} {version}: {'ok' if report['ok'] else 'FAILED'}  {json.dumps(report)}", flush=True)
    return 0 if report["ok"] else 1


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
            command = engine_server.correctness_command(engine, mode)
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


def _run_cold_warm(engine: str, version: str, arms: str, commit: str, run_id: str) -> list[dict]:
    """The arms asked for, one after another (cold_warm.run_arms). The volume is saved after each."""
    import cold_warm
    import correctness_run
    import engine_server
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    vol.commit()

    def start_for(arm):
        return correctness_run.engine_starts(engine, arm.mode, cold_warm.arm_command(arm), engine_server.PORT)

    return cold_warm.run_arms(
        [cell.arm for cell in cold_warm_cells(engine, version, _names(arms))],
        version,
        start_for=start_for,
        out_dir=Path("/vol") / remote_dir(run_id, engine, version),
        after_arm=vol.commit,
        environment=engine_server.environment(engine),
        commit=commit,
    )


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


# One image per engine version, shared by its GPU function and its smoke function.
IMAGES = {key: correctness_image(*key) for key in sorted(ENGINE_IMAGES)}


def gpu_function_options(engine: str, version: str) -> dict:
    return {
        "image": IMAGES[(engine, version)],
        "gpu": GPU,
        "volumes": {"/vol": vol},
        "timeout": FUNCTION_TIMEOUT_S,
        "cpu": CONTAINER_CORES,
        "memory": CONTAINER_GIB * 1024,
    }


def smoke_function_options(engine: str, version: str) -> dict:
    """No GPU and no volume: the smoke check reads nothing but the image."""
    return {"image": IMAGES[(engine, version)], "timeout": SMOKE_TIMEOUT_S}


def _gpu_function(app: modal.App, engine: str, version: str):
    return app.function(**gpu_function_options(engine, version))


def _smoke_function(app: modal.App, engine: str, version: str):
    return app.function(**smoke_function_options(engine, version))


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


@_gpu_function(app_vllm_0_35_0, "vllm", "0.35.0")
def run_cold_warm_vllm_0_35_0(arms: str, commit: str, run_id: str) -> list[dict]:
    return _run_cold_warm("vllm", "0.35.0", arms, commit, run_id)


@_smoke_function(app_vllm_0_20_2, "vllm", "0.20.2")
def run_smoke_vllm_0_20_2() -> dict:
    return _smoke("vllm", "0.20.2")


@_smoke_function(app_vllm_0_35_0, "vllm", "0.35.0")
def run_smoke_vllm_0_35_0() -> dict:
    return _smoke("vllm", "0.35.0")


@_smoke_function(app_sglang_0_5_2, "sglang", "0.5.2")
def run_smoke_sglang_0_5_2() -> dict:
    return _smoke("sglang", "0.5.2")


@_smoke_function(app_sglang_1_0_0, "sglang", "1.0.0")
def run_smoke_sglang_1_0_0() -> dict:
    return _smoke("sglang", "1.0.0")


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


@app_vllm_0_35_0.local_entrypoint()
def cold_warm_vllm_0_35_0(confirm: bool = False, arms: str = "cache-on,cache-off,batch-invariant") -> None:
    run = run_cold_warm_vllm_0_35_0.remote
    raise SystemExit(cold_warm_launch("vllm", "0.35.0", arms, confirm=confirm, run=run, pull=_pull))


@app_vllm_0_20_2.local_entrypoint()
def smoke_vllm_0_20_2() -> None:
    raise SystemExit(smoke_launch("vllm", "0.20.2", run=run_smoke_vllm_0_20_2.remote))


@app_vllm_0_35_0.local_entrypoint()
def smoke_vllm_0_35_0() -> None:
    raise SystemExit(smoke_launch("vllm", "0.35.0", run=run_smoke_vllm_0_35_0.remote))


@app_sglang_0_5_2.local_entrypoint()
def smoke_sglang_0_5_2() -> None:
    raise SystemExit(smoke_launch("sglang", "0.5.2", run=run_smoke_sglang_0_5_2.remote))


@app_sglang_1_0_0.local_entrypoint()
def smoke_sglang_1_0_0() -> None:
    raise SystemExit(smoke_launch("sglang", "1.0.0", run=run_smoke_sglang_1_0_0.remote))


APPS = {
    ("vllm", "0.20.2"): app_vllm_0_20_2,
    ("vllm", "0.35.0"): app_vllm_0_35_0,
    ("sglang", "0.5.2"): app_sglang_0_5_2,
    ("sglang", "1.0.0"): app_sglang_1_0_0,
}
assert set(APPS) == set(ENGINE_IMAGES), "every engine version needs its own correctness app"
