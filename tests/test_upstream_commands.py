"""The reproduction commands in AUTOPILOT/UPSTREAM.md run as written (PLAN.md slice 21).

A block marked `<!-- suite: NAME -->` in UPSTREAM.md holds shell commands for this repository's
correctness suite. Each test runs its block with bash against the mock server: only the server URL
and the python command are replaced, and lines that start with curl are left out, because the mock
has no metrics. The mock has no prefix cache and no compiler, so this shows that the commands run
and that they would catch a difference. It says nothing about vLLM.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import matrix  # noqa: E402
import mock_server  # noqa: E402

UPSTREAM = ROOT / "AUTOPILOT" / "UPSTREAM.md"
MODELS = {"40896": matrix.MODEL, "58899": "Qwen/Qwen3-0.6B"}  # Qwen2.5 lacks the kernel of 58899

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


def blocks():
    found = re.findall(r"<!-- suite: (\S+) -->\s*```\n(.*?)```", UPSTREAM.read_text(encoding="utf-8"), re.DOTALL)
    assert len(found) == len({name for name, _ in found}), "a suite block name is used twice"
    return dict(found)


def run_block(name, server, cwd, **variables):
    text = blocks()[name]
    assert "http://127.0.0.1:8000" in text
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("curl "))
    text = text.replace("http://127.0.0.1:8000", server.url)
    text = text.replace("python bench/", f"{shlex.quote(sys.executable)} {shlex.quote(str(ROOT / 'bench'))}/")
    env = {**os.environ, **variables}
    return subprocess.run(
        ["bash", "-eu", "-c", text], cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False
    )


def comparison(cwd, name):
    return json.loads((cwd / "results" / "correctness" / f"{name}.json").read_text(encoding="utf-8"))


def test_the_marked_blocks_are_the_ones_tested_here():
    assert set(blocks()) == set(MODELS)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_blocks_name_the_current_release_and_their_model(name):
    text = blocks()[name]
    assert f"--engine-version {matrix.CURRENT_RELEASES['vllm']}" in text
    assert f"--model {MODELS[name]} " in text


def test_cold_and_warm_passes_run_on_one_server(tmp_path):
    with mock_server.MockServer() as server:
        done = run_block("40896", server, tmp_path, ARM="cache-on", MODE="default")
        assert done.returncode == 0, done.stdout + done.stderr
        # Two passes of 14 prompts and nothing before them: the first pass must meet an empty cache.
        assert server.completions_seen == 28
    stability = comparison(tmp_path, "40896-cache-on")["stability"]
    assert stability["restart"]["counts"]["match"] == 14
    assert [c["verdict"] for c in stability["cold"]] == ["not_recorded", "not_recorded"]


def test_the_restart_commands_catch_output_that_changes_between_processes(tmp_path):
    script = mock_server.parse_script({"restart_fault": {"from_position": 3}})
    for instance, run in ((1, "first"), (2, "second")):
        with mock_server.MockServer(script=script, instance=instance) as server:
            done = run_block("58899", server, tmp_path, RUN=run, MODE="deterministic")
    assert done.returncode == 1, done.stdout + done.stderr
    restart = comparison(tmp_path, "58899-deterministic")["stability"]["restart"]
    assert restart["counts"]["mismatch"] == 14
    assert restart["first_position"] == 3
