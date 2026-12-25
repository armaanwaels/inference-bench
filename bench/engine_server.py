"""How an engine server is started, and what is recorded about the container it runs in.

Shared by the performance app (bench/modal_app.py) and the correctness app
(bench/modal_correctness.py), so both start the same server with the same settings. Moved here
from modal_app.py in plan slice 22b with no change to the commands.

Standard library and bench/matrix.py only, because it is copied into the Modal images.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from matrix import DTYPE, MODEL, engine_image, mode_flags

MAX_MODEL_LEN = 4096
GPU_MEMORY_FRACTION = 0.90
PORT = 8000


def server_command(engine: str, prefix_caching: bool, mode: str = "default") -> list[str]:
    """Start command. A mode may also need environment variables: matrix.mode_env."""
    extra = mode_flags(engine, mode)
    if engine == "vllm":
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            MODEL,
            "--dtype",
            DTYPE,
            "--port",
            str(PORT),
            "--max-model-len",
            str(MAX_MODEL_LEN),
            "--gpu-memory-utilization",
            str(GPU_MEMORY_FRACTION),
        ]
        return cmd + ([] if prefix_caching else ["--no-enable-prefix-caching"]) + extra
    if engine == "sglang":
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            MODEL,
            "--dtype",
            DTYPE,
            "--port",
            str(PORT),
            "--context-length",
            str(MAX_MODEL_LEN),
            "--mem-fraction-static",
            str(GPU_MEMORY_FRACTION),
        ]
        return cmd + ([] if prefix_caching else ["--disable-radix-cache"]) + extra
    raise ValueError(engine)


# Plan slice 23b. SGLang answers /v1/models before it has sent itself its warm-up request (0.5.2
# and 1.0.0, read from the PyPI wheels on Dec 24 and Dec 25, 2026), so the correctness runner's
# cold record could be the second request of the process. Both versions take this flag, and 0.5.2
# has no endpoint that says the warm-up is over without generating a token of its own.
SKIP_WARMUP_FLAG = "--skip-server-warmup"
CORRECTNESS_FLAGS = {"vllm": (), "sglang": (SKIP_WARMUP_FLAG,)}


def correctness_command(engine: str, mode: str) -> list[str]:
    """Start command of a correctness server: no prefix caching, and the warm-up of SGLang skipped.

    The performance cells keep server_command as it is, warm-up included.
    """
    if engine not in CORRECTNESS_FLAGS:
        raise ValueError(engine)
    return server_command(engine, prefix_caching=False, mode=mode) + list(CORRECTNESS_FLAGS[engine])


def server_warmup(engine: str) -> str:
    """What server.json says about the engine's own warm-up request in a correctness run."""
    if engine not in CORRECTNESS_FLAGS:
        raise ValueError(engine)
    return f"skipped with {SKIP_WARMUP_FLAG}" if CORRECTNESS_FLAGS[engine] else "engine default"


# Words in the last line of a failed `import <engine>` on a CPU container that mean only "no GPU here".
GPU_ONLY_WORDS = ("CUDA", "GPU", "libcuda", "nvml", "Torch not compiled")


def import_result(returncode: int, stderr: str) -> tuple[bool, str]:
    """Whether `import <engine>` worked on a CPU container, and the last line of its error.

    Importing for real is the point of a smoke check: a missing .so only shows up on import. An
    error that only says there is no GPU still counts as a working image.
    """
    lines = (stderr or "").strip().splitlines()
    error = lines[-1] if returncode and lines else ""
    return returncode == 0 or any(word in error for word in GPU_ONLY_WORDS), error


def environment(engine: str) -> dict:
    """Everything needed to say what produced the numbers."""
    from importlib.metadata import version

    def sh(*cmd: str) -> str:
        out = subprocess.run(cmd, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else ""

    gpu = sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader").split(", ")
    revision = ""
    snapshots = Path("/vol/hf/hub") / f"models--{MODEL.replace('/', '--')}" / "snapshots"
    if snapshots.exists():
        revision = next((d.name for d in snapshots.iterdir() if d.is_dir()), "")
    installed = version(engine)
    return {
        "engine": engine,
        "engine_version": installed,
        "torch_version": version("torch"),
        "gpu_name": gpu[0] if gpu else "",
        "driver_version": gpu[1] if len(gpu) > 1 else "",
        "gpu_memory_total": gpu[2] if len(gpu) > 2 else "",
        "cuda_base_image": engine_image(engine, installed).cuda_base or "debian_slim (prebuilt kernels)",
        "model": MODEL,
        "model_revision": revision,
        "dtype": DTYPE,
        "max_model_len": MAX_MODEL_LEN,
        "gpu_memory_fraction": GPU_MEMORY_FRACTION,
    }
