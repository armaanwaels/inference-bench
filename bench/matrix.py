"""Run matrix and its cost estimate. Printing it spends nothing."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

MODEL = "Qwen/Qwen2.5-7B-Instruct"
DTYPE = "bfloat16"
GPU = "L4"
MAX_TOKENS = 128
WARMUP = 4

# Modal published prices, read from modal.com/pricing on 2026-09-22.
GPU_USD_PER_SECOND = {"L4": 0.000222, "A10": 0.000306}
CPU_USD_PER_CORE_SECOND = 0.0000131
MEM_USD_PER_GIB_SECOND = 0.00000222
CONTAINER_CORES = 4
CONTAINER_GIB = 32

# Estimate inputs, not measurements. Single-stream decode on an L4 is bounded by
# memory bandwidth: about 300 GB/s over 15.2 GB of bf16 weights is roughly 19 tokens/s,
# and I assume 15 to leave headroom. Batched throughput saturates well below c x single.
SINGLE_STREAM_TOKENS_PER_S = 15.0
SATURATION_TOKENS_PER_S = 400.0
ENGINE_START_SECONDS = 180

REQUESTS_BY_CONCURRENCY = {1: 8, 8: 32, 32: 64}

# Hard time limits. A GPU run request may ask for at most MAX_RUN_MINUTES (bench/gpu_request.py),
# and no Modal function may run longer than that either. The smoke functions only check images.
MAX_RUN_MINUTES = 60
FUNCTION_TIMEOUT_S = MAX_RUN_MINUTES * 60
SMOKE_TIMEOUT_S = 600

# Repeated passes are written to results/repeats/r01/ to r99/, one directory per pass.
MAX_REPEAT_INDEX = 99

# Engine versions. The one-run-per-cell results and the repeats are on the pins and nothing else. A
# candidate pass is on a release in CANDIDATE_IMAGES and has its own directory. The correctness cells
# also run on one current release of each engine, the newest final release on PyPI on the date
# below. Any other version is refused until someone has read what it needs.
ENGINE_PINS = {"vllm": "0.20.2", "sglang": "0.5.2"}
CURRENT_RELEASES = {"vllm": "0.35.0", "sglang": "1.0.0"}
CURRENT_RELEASES_READ = "2026-12-17"

# Engine modes. "deterministic" is each engine's batch-invariant mode: an environment variable in
# vLLM, a server flag in SGLang. The SGLang attention backend is named so that it is on record.
# fa3 is what SGLang 1.0.0 itself picks in this mode for Hopper and older cards, the L4 included.
MODES = ("default", "deterministic")
DETERMINISTIC_ENV = {"vllm": {"VLLM_BATCH_INVARIANT": "1"}, "sglang": {}}
DETERMINISTIC_FLAGS = {
    "vllm": [],
    "sglang": ["--enable-deterministic-inference", "--attention-backend", "fa3"],
}
NO_DETERMINISTIC_MODE = {("sglang", "0.5.2")}  # the flag first ships in 0.5.3

# Correctness cells. This file is copied into the Modal images alone, so it cannot import
# correctness_client.py; tests/test_correctness_cells.py checks that these match the client.
CORRECTNESS_PROFILES = ("greedy", "seeded")
CORRECTNESS_MAX_TOKENS = 64
CORRECTNESS_PROMPTS = 14
# One entry per condition pass: outputs running at once, outputs sent, background streams.
CORRECTNESS_CONDITIONS = ((4, 16, 0), (16, 16, 0), (8, 14, 0), (32, 32, 0), (8, 14, 0), (8, 14, 4))
# Two reference passes, each on its own fresh engine process. The conditions run on the first.
CORRECTNESS_ENGINE_STARTS = 2
# An assumption, not a measurement: nobody has timed deterministic mode on an L4 for this project.
DETERMINISTIC_SLOWDOWN = 3.0


@dataclass(frozen=True)
class EngineImage:
    """What to install for one engine version. cuda_base is None when plain Debian is enough."""

    packages: tuple[str, ...]
    cuda_base: str | None = None


# The pins keep the packages the one-run-per-cell results were made with. The current releases
# need a newer huggingface_hub than 0.36.0 (1.31 or later), so they choose their own. SGLang
# compiles FlashInfer kernels at startup and needs nvcc, so it starts from a CUDA devel image of
# the CUDA major version its torch is built for (2.8.0: CUDA 12, 2.14.1: CUDA 13).
ENGINE_IMAGES = {
    ("vllm", "0.20.2"): EngineImage(("vllm==0.20.2", "huggingface_hub[hf_transfer]==0.36.0")),
    ("sglang", "0.5.2"): EngineImage(
        ("sglang[all]==0.5.2", "huggingface_hub[hf_transfer]==0.36.0"), "nvidia/cuda:12.8.1-devel-ubuntu22.04"
    ),
    ("vllm", "0.35.0"): EngineImage(("vllm==0.35.0",)),
    ("sglang", "1.0.0"): EngineImage(("sglang==1.0.0",), "nvidia/cuda:13.2.1-devel-ubuntu24.04"),
}


def engine_image(engine: str, version: str) -> EngineImage:
    if (engine, version) not in ENGINE_IMAGES:
        raise ValueError(f"no image is defined for {engine} {version}")
    return ENGINE_IMAGES[(engine, version)]


def _check_mode(engine: str, mode: str) -> None:
    if engine not in ENGINE_PINS:
        raise ValueError(f"unknown engine {engine!r}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {', '.join(MODES)}")


def mode_flags(engine: str, mode: str) -> list[str]:
    """Server flags a mode adds."""
    _check_mode(engine, mode)
    return list(DETERMINISTIC_FLAGS[engine]) if mode == "deterministic" else []


def mode_env(engine: str, mode: str) -> dict[str, str]:
    """Environment variables a mode sets for the server process."""
    _check_mode(engine, mode)
    return dict(DETERMINISTIC_ENV[engine]) if mode == "deterministic" else {}


@dataclass(frozen=True)
class Cell:
    engine: str
    concurrency: int
    bucket: str
    prefix_caching: bool = True

    @property
    def requests(self) -> int:
        return REQUESTS_BY_CONCURRENCY[self.concurrency]

    @property
    def label(self) -> str:
        suffix = "" if self.prefix_caching else " (prefix caching off)"
        return f"{self.engine} c={self.concurrency} {self.bucket}{suffix}"

    def estimated_seconds(self) -> float:
        tokens = (self.requests + WARMUP) * MAX_TOKENS
        rate = min(self.concurrency * SINGLE_STREAM_TOKENS_PER_S, SATURATION_TOKENS_PER_S)
        return tokens / rate


def matrix() -> list[Cell]:
    cells = [
        Cell(engine, concurrency, bucket)
        for engine in ("vllm", "sglang")
        for concurrency in (1, 8, 32)
        for bucket in ("short", "medium", "long")
    ]
    # Prefix caching is on by default in both engines. This one extra pass turns it off
    # in vLLM at the highest concurrency, which is where a shared prefix pays most.
    cells += [replace(c, prefix_caching=False) for c in cells if c.engine == "vllm" and c.concurrency == 32]
    return cells


def select(engines: set[str], cache: set[str], concurrency: set[int]) -> list[Cell]:
    """The cells of the matrix with these engines, cache settings ("on", "off") and concurrency levels.

    An empty concurrency set means every level. The Modal entry points and the GPU run driver both
    select through here, so a request and the run it starts agree on the cells.
    """
    return [
        c
        for c in matrix()
        if c.engine in engines
        and ("on" if c.prefix_caching else "off") in cache
        and (not concurrency or c.concurrency in concurrency)
    ]


# Candidate releases for the gate (plan slice 29): the performance cells of one engine on a release
# that is not its pin. Only the versions listed here have a Modal entry point for it. vLLM 0.35.0
# serves the model through the Transformers backend and the pin does not (read on Dec 18, 2026), so
# whatever compares the two has to say so.
CANDIDATE_IMAGES = (("vllm", "0.35.0"),)


def candidate_name(engine: str, version: str) -> str:
    """The directory of one candidate run set below results/candidate/."""
    return f"{engine}-{version}"


def candidate_cells(engine: str, version: str) -> list[Cell]:
    """Every cell the pin of this engine has, so the gate can compare the two cell by cell."""
    if (engine, version) not in CANDIDATE_IMAGES:
        raise ValueError(f"there is no candidate run for {engine} {version}")
    return [c for c in matrix() if c.engine == engine]


def repeat_name(index: int) -> str:
    """Directory name of one repeated pass: r01 to r99."""
    if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= MAX_REPEAT_INDEX:
        raise ValueError(f"a pass number must be a whole number from 1 to {MAX_REPEAT_INDEX}, got {index!r}")
    return f"r{index:02d}"


def engine_starts(cells: list[Cell]) -> int:
    """Each distinct engine configuration loads the model once."""
    return len({(c.engine, c.prefix_caching) for c in cells})


def estimate(cells: list[Cell], repeats: int = 1) -> dict[str, float]:
    """Time and cost of `repeats` passes over the cells. Each pass starts its engines again."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be a whole number above zero, got {repeats!r}")
    bench_seconds = sum(c.estimated_seconds() for c in cells) * repeats
    return _priced(bench_seconds, engine_starts(cells) * ENGINE_START_SECONDS * repeats)


def _priced(bench_seconds: float, startup_seconds: float) -> dict[str, float]:
    total_seconds = bench_seconds + startup_seconds
    gpu = total_seconds * GPU_USD_PER_SECOND[GPU]
    cpu = total_seconds * (CONTAINER_CORES * CPU_USD_PER_CORE_SECOND + CONTAINER_GIB * MEM_USD_PER_GIB_SECOND)
    return {
        "bench_seconds": bench_seconds,
        "startup_seconds": startup_seconds,
        "total_seconds": total_seconds,
        "gpu_usd": gpu,
        "cpu_and_memory_usd": cpu,
        "total_usd": gpu + cpu,
    }


@dataclass(frozen=True)
class CorrectnessCell:
    """One engine version in one mode with one sampling profile.

    Prefix caching is off in every cell. With it on, the reference pass would fill the cache the
    condition passes then read, so a mismatch could come from the cache and not from batching.
    """

    engine: str
    version: str
    mode: str
    profile: str

    def __post_init__(self):
        _check_mode(self.engine, self.mode)
        engine_image(self.engine, self.version)
        if self.mode == "deterministic" and (self.engine, self.version) in NO_DETERMINISTIC_MODE:
            raise ValueError(f"{self.engine} {self.version} has no deterministic mode")
        if self.profile not in CORRECTNESS_PROFILES:
            raise ValueError(f"unknown profile {self.profile!r}, expected one of {', '.join(CORRECTNESS_PROFILES)}")

    @property
    def name(self) -> str:
        return f"{self.engine}-{self.version}-{self.mode}-{self.profile}"

    def engine_record(self) -> dict[str, str]:
        """The "engine" field of the result files (bench/correctness_client.py)."""
        return {"name": self.engine, "version": self.version, "mode": self.mode}

    def estimated_seconds(self) -> float:
        """Two reference passes, each with its cold request, then every condition pass."""

        def seconds(at_once: int, outputs: int, background: int) -> float:
            rate = min(SINGLE_STREAM_TOKENS_PER_S, SATURATION_TOKENS_PER_S / (at_once + background))
            return math.ceil(outputs / at_once) * CORRECTNESS_MAX_TOKENS / rate

        total = CORRECTNESS_ENGINE_STARTS * seconds(1, CORRECTNESS_PROMPTS + 1, 0)
        total += sum(seconds(*condition) for condition in CORRECTNESS_CONDITIONS)
        return total * (DETERMINISTIC_SLOWDOWN if self.mode == "deterministic" else 1.0)


def correctness_cells() -> list[CorrectnessCell]:
    """Every mode of the pin and of the current release of each engine, with both profiles."""
    return [
        CorrectnessCell(engine, version, mode, profile)
        for engine in ENGINE_PINS
        for version in (ENGINE_PINS[engine], CURRENT_RELEASES[engine])
        for mode in MODES
        if mode == "default" or (engine, version) not in NO_DETERMINISTIC_MODE
        for profile in CORRECTNESS_PROFILES
    ]


def correctness_estimate(cells: list[CorrectnessCell]) -> dict[str, float]:
    """Time and cost. Cells that differ only in profile share their engine processes."""
    if not cells:
        raise ValueError("no cells to estimate")
    servers = {(c.engine, c.version, c.mode) for c in cells}
    startup_seconds = len(servers) * CORRECTNESS_ENGINE_STARTS * ENGINE_START_SECONDS
    return _priced(sum(c.estimated_seconds() for c in cells), startup_seconds)


# The cold and warm run for vLLM issue 40896 (bench/cold_warm.py). One arm is one fresh server that
# gets the prompt set twice. Only the images listed here have a Modal entry point for it.
COLD_WARM_IMAGES = (("vllm", "0.35.0"),)
COLD_WARM_PASSES = 2


@dataclass(frozen=True)
class ColdWarmArm:
    name: str
    mode: str
    prefix_caching: bool


COLD_WARM_ARMS = (
    ColdWarmArm("cache-on", "default", True),
    ColdWarmArm("cache-off", "default", False),
    ColdWarmArm("batch-invariant", "deterministic", True),
)


@dataclass(frozen=True)
class ColdWarmCell:
    """One arm on one engine version."""

    engine: str
    version: str
    arm: ColdWarmArm

    @property
    def name(self) -> str:
        return f"{self.engine}-{self.version}-{self.arm.name}"

    def estimated_seconds(self) -> float:
        """Every prompt of every pass, one at a time. Cached prompt tokens save nothing here."""
        seconds = COLD_WARM_PASSES * CORRECTNESS_PROMPTS * CORRECTNESS_MAX_TOKENS / SINGLE_STREAM_TOKENS_PER_S
        return seconds * (DETERMINISTIC_SLOWDOWN if self.arm.mode == "deterministic" else 1.0)


def cold_warm_cells(engine: str, version: str, arms: list[str]) -> list[ColdWarmCell]:
    """The named arms on one engine version, in the order asked for."""
    if (engine, version) not in COLD_WARM_IMAGES:
        raise ValueError(f"there is no cold and warm run for {engine} {version}")
    known = {arm.name: arm for arm in COLD_WARM_ARMS}
    if not arms:
        raise ValueError("no arm was asked for")
    for name in arms:
        if not isinstance(name, str) or name not in known:
            raise ValueError(f"unknown arm {name!r}, expected one of {', '.join(known)}")
    if len(set(arms)) != len(arms):
        raise ValueError(f"an arm is listed twice in {arms!r}")
    return [ColdWarmCell(engine, version, known[name]) for name in arms]


def cold_warm_estimate(cells: list[ColdWarmCell]) -> dict[str, float]:
    """Time and cost. Every arm starts its own engine."""
    if not cells:
        raise ValueError("no cells to estimate")
    return _priced(sum(c.estimated_seconds() for c in cells), len(cells) * ENGINE_START_SECONDS)


def _print_correctness(as_json: bool) -> None:
    cells = correctness_cells()
    est = correctness_estimate(cells)
    if as_json:
        import json

        print(json.dumps({"cells": [c.__dict__ for c in cells], "estimate": est}, indent=2))
        return
    print(f"model {MODEL}, dtype {DTYPE}, GPU {GPU}, max_tokens {CORRECTNESS_MAX_TOKENS}, prefix caching off")
    print(f"current releases read on {CURRENT_RELEASES_READ}\n")
    print(f"{'correctness cell':<44} {'est. seconds':>13}")
    for c in cells:
        print(f"{c.name:<44} {c.estimated_seconds():>13.0f}")
    print(f"\n{est['total_seconds'] / 60:.1f} GPU-minutes with engine starts, ${est['total_usd']:.2f}")
    print(
        f"Times are estimates. Deterministic mode is assumed {DETERMINISTIC_SLOWDOWN:.0f} times slower, not measured."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="print the matrix as JSON")
    ap.add_argument("--repeats", type=int, default=1, help="number of passes over the matrix (default 1)")
    ap.add_argument("--correctness", action="store_true", help="print the correctness cells instead")
    args = ap.parse_args()
    if args.correctness:
        if args.repeats != 1:
            ap.error("--repeats does not apply to the correctness cells")
        _print_correctness(args.json)
        return

    cells = matrix()
    try:
        est = estimate(cells, repeats=args.repeats)
    except ValueError as err:
        ap.error(str(err))
    if args.json:
        import json

        print(json.dumps({"cells": [c.__dict__ for c in cells], "repeats": args.repeats, "estimate": est}, indent=2))
        return

    print(f"model {MODEL}, dtype {DTYPE}, GPU {GPU}, max_tokens {MAX_TOKENS}, warmup {WARMUP}")
    passes = "1 pass" if args.repeats == 1 else f"{args.repeats} passes"
    print(f"{len(cells)} cells, {engine_starts(cells)} engine starts per pass, {passes}\n")
    print(f"{'cell':<44} {'requests':>9} {'est. seconds':>13}")
    for c in cells:
        print(f"{c.label:<44} {c.requests:>9} {c.estimated_seconds():>13.0f}")
    print(
        f"\n{passes}: benchmark {est['bench_seconds'] / 60:.1f} min + startup {est['startup_seconds'] / 60:.1f} min"
        f" = {est['total_seconds'] / 60:.1f} GPU-minutes"
    )
    print(
        f"cost: GPU ${est['gpu_usd']:.2f} + CPU/memory ${est['cpu_and_memory_usd']:.2f}"
        f" = ${est['total_usd']:.2f} at ${GPU_USD_PER_SECOND[GPU]}/s for {GPU}"
    )
    print("Times are estimates. The recorded wall time per cell is in results/.")


if __name__ == "__main__":
    main()
