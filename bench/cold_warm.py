"""Does the first pass over the prompts on a fresh vLLM server equal the second one (vLLM 40896)?

The issue: with prefix caching on, the first request at temperature 0 can differ from identical
repeats, because the repeat reads part of its prompt from the cache. One arm is one fresh server
that gets the whole prompt set twice, one request at a time. The first pass is the cold one and
the second the warm one. Three arms, each with its own server:

    cache-on         prefix caching on, default mode       the case of the issue
    cache-off        prefix caching off, default mode      the control: nothing to reuse
    batch-invariant  prefix caching on, VLLM_BATCH_INVARIANT=1

No request is sent before the first pass, not even the cold record of the correctness suite,
because it would warm the cache. Some prompts share their first words, so a few requests of the
first pass can already read the cache. The hit counter says how much.

The tokens alone do not settle the question: the thread of the issue reports equal tokens with
different logprobs. So the answer of an arm, cold_equals_warm, is one of:

    exact            every token and every logprob is equal
    logprobs differ  every token is equal, some logprob is not
    tokens differ    at least one prompt has other tokens
    unknown          no tokens differ, but a request failed or a prompt has no logprobs to compare

An arm only shows something when the cache did what the arm says. vLLM counts the prompt tokens
it read from the cache, and cache_as_intended compares three readings: before the first pass,
after it, and after the second.

    true    cache on: no hits before the first pass, and more hits during the second pass.
            cache off: no hits at all.
    false   anything else, so cold_equals_warm of this arm answers nothing
    null    a reading is missing or the counter went down

Files, in <out_dir>/<engine>-<version>-<arm>/:

    first.json, second.json   the two passes (reference passes of bench/correctness_client.py)
    server.json               what ran
    cache.json                the answer: cold_equals_warm, cache_as_intended, the readings
    comparison.json           first against second, per prompt (bench/correctness_compare.py). Its
                              "restart" entry is cold against warm here, and its verdict looks at
                              tokens only.

comparison.json is written last, so a directory without it is incomplete. A difference is a result
and does not stop an arm. An engine that exits, or a pass in which no request succeeded, stops it
with correctness_run.EngineError.

There is no command line. The cold_warm entry point of bench/modal_correctness.py calls run_arms
inside the engine container. Standard library and the bench modules only.
"""

from __future__ import annotations

import http.client
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import correctness
import correctness_client as client
import correctness_compare
import correctness_run
import engine_server
import matrix

ENGINE = "vllm"
SERVER_FORMAT = "cold-warm-server-v1"
CACHE_FORMAT = "cold-warm-cache-v1"
PROMPT_SET = correctness_run.PROMPT_SET
# Names in vllm/v1/metrics/loggers.py (0.35.0), as the Prometheus client writes a counter. Both
# count prompt tokens, not requests.
COUNTERS = {"hits": "vllm:prefix_cache_hits_total", "queries": "vllm:prefix_cache_queries_total"}
# vLLM hands out the last token of a request before it updates its counters (output_handler in
# vllm/v1/engine/async_llm.py, 0.35.0), so a reading right after a pass could miss a request.
SETTLE_S = 2.0

Counters = dict[str, float]


# Defined in matrix.py, because the budget check needs the arms too.
Arm = matrix.ColdWarmArm
ARMS = matrix.COLD_WARM_ARMS


def cell_name(arm: Arm, version: str) -> str:
    return matrix.ColdWarmCell(ENGINE, version, arm).name


def arm_command(arm: Arm) -> list[str]:
    """The server command of an arm. The cache setting is named even when it is the default."""
    command = engine_server.server_command(ENGINE, arm.prefix_caching, arm.mode)
    return command + (["--enable-prefix-caching"] if arm.prefix_caching else [])


# The cache counters


def parse_counters(text: str) -> Counters | None:
    """Both counters, each added up over its label sets, or None when one is missing or unreadable."""
    totals = {}
    for key, name in COUNTERS.items():
        # A sample is `name{labels} value` or `name value`. The label values here hold no spaces.
        lines = [line for line in text.splitlines() if line.startswith((name + "{", name + " "))]
        try:
            values = [float(line.split()[-1]) for line in lines]
        except ValueError:
            return None
        if not values:
            return None
        totals[key] = sum(values)
    return totals


def read_counters(url: str) -> Counters | None:
    """The counters of a running server, or None when it has no readable metrics page."""
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=60) as response:
            return parse_counters(response.read().decode("utf-8", errors="replace"))
    except (OSError, http.client.HTTPException):
        return None


def _hit_tokens(readings: Sequence[Counters | None]) -> dict[str, float] | None:
    """Hits before the first pass, during it and during the second, or None when that is unknown."""
    if any(reading is None for reading in readings):
        return None
    before, after_first, after_second = (reading["hits"] for reading in readings)
    if not before <= after_first <= after_second:
        return None
    return {"before": before, "first": after_first - before, "second": after_second - after_first}


def _as_intended(arm: Arm, hits: dict[str, float] | None) -> bool | None:
    if hits is None:
        return None
    if arm.prefix_caching:
        return hits["before"] == 0 and hits["second"] > 0
    return not any(hits.values())


# The answer


def _cold_equals_warm(restart: dict) -> str:
    counts = restart["counts"]
    if counts["mismatch"]:
        return "tokens differ"
    gaps = [record["logprob_gap"] for record in restart["records"]]
    if any(gap is not None and gap > 0 for gap in gaps):
        return "logprobs differ"
    if counts["match"] < counts["outputs"] or any(gap is None for gap in gaps):
        return "unknown"
    return "exact"


def run_arm(
    arm: Arm,
    version: str,
    *,
    start: correctness_run.Start,
    out_dir: Path,
    model: str = matrix.MODEL,
    environment: Mapping | None = None,
    commit: str = "",
    timeout: float = client.DEFAULT_TIMEOUT_S,
    counters: Callable[[str], Counters | None] = read_counters,
    settle_s: float = SETTLE_S,
) -> dict:
    """Run one arm on one fresh server, write its files and return the content of cache.json.

    start is a context manager factory as in correctness_run.run_mode. For a real engine it is
    correctness_run.engine_starts(ENGINE, arm.mode, arm_command(arm), port).
    """
    environment = dict(environment or {})
    installed = environment.get("engine_version")
    if installed is not None and installed != version:
        raise ValueError(f"the arm is for {ENGINE} {version}, but {installed} is installed")
    directory = Path(out_dir) / cell_name(arm, version)
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite {directory}")
    prompts = correctness.load_prompt_set(PROMPT_SET)
    settings = client.Settings.for_profile("greedy", model=model, max_tokens=matrix.CORRECTNESS_MAX_TOKENS)
    engine = {"name": ENGINE, "version": version, "mode": arm.mode}
    write, now = correctness_run._write, correctness_run._now

    directory.mkdir(parents=True)
    passes = []
    with start(1) as running:
        readings = [counters(running.url)]
        for name in ("first", "second"):
            started = now()
            records = client.reference_pass(running.url, prompts, settings, timeout)
            running.check()
            doc = client.result_document(records, PROMPT_SET, settings, engine, started, now())
            write(directory / f"{name}.json", doc)
            print(
                f"   {directory.name} {name}: {doc['summary']['ok']} ok, {doc['summary']['failed']} failed", flush=True
            )
            if doc["summary"]["ok"] == 0:
                raise correctness_run.EngineError(
                    f"no request of the {name} pass succeeded, the first error is: {records[0]['error']}"
                )
            passes.append(doc)
            time.sleep(settle_s)
            readings.append(counters(running.url))
        process = {"ready_s": round(running.ready_s, 1), **running.details}

    comparison = correctness_compare.comparison(passes[0], [], second_reference=passes[1])
    restart = comparison["stability"]["restart"]
    hits = _hit_tokens(readings)
    result = {
        "format": CACHE_FORMAT,
        "arm": arm.name,
        "cold_equals_warm": _cold_equals_warm(restart),
        "cache_as_intended": _as_intended(arm, hits),
        "counts": restart["counts"],
        "mismatched_prompts": restart["mismatched_prompts"],
        "largest_logprob_gap": restart["largest_logprob_gap"],
        "hit_tokens": hits,
        "counters": readings,
    }
    server = {
        "format": SERVER_FORMAT,
        "arm": arm.name,
        "engine": engine,
        "model": model,
        "prefix_caching": arm.prefix_caching,
        "commit": commit,
        "process": process,
        "environment": environment,
    }
    write(directory / "server.json", server)
    write(directory / "cache.json", result)
    write(directory / "comparison.json", comparison)
    return result


def run_arms(
    arms: Sequence[Arm],
    version: str,
    *,
    start_for: Callable[[Arm], correctness_run.Start],
    out_dir: Path,
    after_arm: Callable[[], None] = lambda: None,
    **options,
) -> list[dict]:
    """Run the arms one after another and report on each. An arm that stops does not stop the next.

    start_for gives the engine start of an arm, after_arm is called when an arm has ended either way
    (the container saves the volume there), and options go to run_arm. Any error stops only its own
    arm: the GPU is paid for by then, and an error that left this loop would lose the other arms.
    """
    report = []
    for arm in arms:
        print(f"== {cell_name(arm, version)}", flush=True)
        try:
            result = run_arm(arm, version, start=start_for(arm), out_dir=out_dir, **options)
        except Exception as err:  # noqa: BLE001 - reported, and the run then exits 1
            report.append({"arm": arm.name, "ok": False, "error": f"{type(err).__name__}: {err}"[:500]})
        else:
            answer = {key: result[key] for key in ("cold_equals_warm", "cache_as_intended")}
            report.append({"arm": arm.name, "ok": True, **answer})
        after_arm()
    return report
