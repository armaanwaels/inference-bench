"""The GPU run workflow, .github/workflows/gpu-run.yml, read as text (PLAN.md, "GPU runs").

The workflow is the only place a Modal token reaches. These tests fail when it gains a trigger
other than a push to `autopilot` that changes a request file, an action outside the three
allowed, a missing time limit, shell tracing or an environment dump, a secret outside the one
step that calls Modal, or a commit step that could reach anything but `results/` on `autopilot`.

The repository has no YAML library on purpose (standard library only), so the file is read line
by line. The workflow is kept in the simple layout these helpers expect, and a test fails if it
is not.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gpu_run  # noqa: E402
import matrix  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "gpu-run.yml"
ALLOWED_ACTIONS = {"actions/checkout", "actions/setup-go", "actions/setup-python"}
SECRET_NAMES = {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"}
FORBIDDEN_TRIGGERS = (
    "pull_request",
    "pull_request_target",
    "schedule",
    "cron",
    "workflow_dispatch",
    "workflow_run",
    "workflow_call",
    "repository_dispatch",
    "release",
    "issue_comment",
)
# Setup before the driver (checkout, Go build, pip install) and the commit step after it.
SETUP_AND_COMMIT_MINUTES = 10


def text() -> str:
    assert WORKFLOW.is_file(), f"{WORKFLOW.relative_to(ROOT)} is missing"
    return WORKFLOW.read_text(encoding="utf-8")


def lines() -> list[str]:
    return text().splitlines()


def top_level_block(key: str) -> list[str]:
    """The lines under a top-level key, up to the next top-level key. Comments dropped."""
    out: list[str] = []
    inside = False
    for line in lines():
        if re.match(r"^[A-Za-z_]", line):
            inside = line.split(":", 1)[0] == key
            if inside:
                rest = line.split(":", 1)[1].strip()
                if rest:
                    out.append(rest)
            continue
        if inside and line.strip() and not line.strip().startswith("#"):
            out.append(line.rstrip())
    return out


def steps() -> list[str]:
    """Each step of the one job as one block of text, in order."""
    all_lines = lines()
    starts = [i for i, line in enumerate(all_lines) if re.match(r"^\s+steps:\s*$", line)]
    assert len(starts) == 1, "the workflow must have exactly one job with one steps list"
    indent = len(all_lines[starts[0]]) - len(all_lines[starts[0]].lstrip())
    blocks: list[list[str]] = []
    for line in all_lines[starts[0] + 1 :]:
        if not line.strip() or line.strip().startswith("#"):
            continue
        current = len(line) - len(line.lstrip())
        if current <= indent:
            break
        if line.lstrip().startswith("- ") and current == indent + 2:
            blocks.append([line])
        else:
            assert blocks, f"step content before the first step: {line!r}"
            blocks[-1].append(line)
    return ["\n".join(block) for block in blocks]


def driver_step() -> str:
    found = [s for s in steps() if "bench/gpu_run.py" in s]
    assert len(found) == 1, "exactly one step must call bench/gpu_run.py"
    return found[0]


def commit_step() -> str:
    found = [s for s in steps() if "git push" in s]
    assert len(found) == 1, "exactly one step must push"
    return found[0]


def minutes(block: str) -> int:
    found = re.findall(r"^\s+timeout-minutes:\s*(\d+)\s*$", block, re.MULTILINE)
    assert len(found) == 1, f"expected one timeout-minutes, found {found}"
    return int(found[0])


def job_block() -> str:
    """The job's own keys, without its steps."""
    jobs = top_level_block("jobs")
    out = []
    for line in jobs:
        if re.match(r"^\s+steps:\s*$", line):
            break
        out.append(line)
    return "\n".join(out)


# Triggers


def test_the_only_trigger_is_a_push_to_autopilot_that_changes_a_request_file():
    assert top_level_block("on") == [
        "  push:",
        "    branches: [autopilot]",
        '    paths: ["runs/requests/**"]',
    ]


@pytest.mark.parametrize("word", FORBIDDEN_TRIGGERS)
def test_no_other_trigger_word_appears_anywhere(word):
    assert not re.search(rf"\b{word}\b", text()), f"{word} must not appear in the workflow"


# Actions


def test_only_the_three_allowed_actions_are_used():
    uses = re.findall(r"^\s*(?:-\s*)?uses:\s*(\S+)\s*$", text(), re.MULTILINE)
    assert uses, "no actions found"
    names = set()
    for ref in uses:
        name, at, version = ref.partition("@")
        assert at and version, f"{ref} must name a version"
        names.add(name)
    assert names <= ALLOWED_ACTIONS, names - ALLOWED_ACTIONS
    assert ALLOWED_ACTIONS <= names, "checkout, setup-go and setup-python are all expected"
    assert "docker://" not in text()


def test_checkout_fetches_the_history_the_driver_diffs():
    checkout = [s for s in steps() if "actions/checkout@" in s]
    assert len(checkout) == 1
    assert re.search(r"^\s+fetch-depth:\s*0\s*$", checkout[0], re.MULTILINE)


def test_modal_is_installed_at_the_locked_version():
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    locked = re.search(r'^name = "modal"\nversion = "([^"]+)"$', lock, re.MULTILINE)
    assert locked, "modal is not in uv.lock"
    assert f'"modal=={locked.group(1)}"' in text()


# Time limits


def test_the_driver_step_has_a_time_limit_that_covers_the_request_cap_and_the_grace():
    floor = matrix.MAX_RUN_MINUTES + math.ceil(gpu_run.GRACE_SECONDS / 60)
    assert minutes(driver_step()) > floor


def test_the_job_has_a_time_limit_that_leaves_room_for_setup_and_the_commit():
    job = minutes(job_block())
    assert job >= minutes(driver_step()) + SETUP_AND_COMMIT_MINUTES
    assert job <= 120, "the job limit should stay close to what a run needs"


def test_every_step_that_runs_a_command_has_a_time_limit():
    for step in steps():
        if re.search(r"^\s+(?:-\s+)?run:", step, re.MULTILINE):
            minutes(step)


# Rights, secrets and output


def test_rights_are_contents_write_only():
    assert top_level_block("permissions") == ["  contents: write"]
    assert "write-all" not in text()
    assert "permissions:" not in job_block()


def test_two_runs_never_overlap():
    assert top_level_block("concurrency") == ["  group: gpu-run", "  cancel-in-progress: false"]


def test_secrets_reach_only_the_driver_step_as_two_environment_variables():
    whole = text()
    used = re.findall(r"secrets\.([A-Za-z_]+)", whole)
    assert sorted(used) == sorted(SECRET_NAMES)
    driver = driver_step()
    for name in SECRET_NAMES:
        assert re.search(rf"^\s+{name}: \$\{{\{{ secrets\.{name} \}}\}}\s*$", driver, re.MULTILINE)
    for step in steps():
        if step is not driver and step != driver:
            assert "secrets" not in step
    assert "secrets" not in job_block()
    assert "secrets" not in "\n".join(top_level_block("env"))


def test_expressions_appear_only_as_environment_values():
    # Values from the event reach a script through the environment, never pasted into its text.
    for line in lines():
        if "${{" in line:
            assert re.match(r"^\s+[A-Z][A-Z0-9_]*: \$\{\{ [A-Za-z0-9_.]+ \}\}\s*$", line), line


@pytest.mark.parametrize(
    "pattern",
    [
        r"set -x",
        r"set -o xtrace",
        r"\bprintenv\b",
        r"^\s*(?:run:\s*)?env\s*$",
        r"\bexport -p\b",
        r"\bdeclare -p\b",
        r"toJSON\(",
        r"ACTIONS_STEP_DEBUG",
        r"ACTIONS_RUNNER_DEBUG",
        r"\becho\b[^\n]*\$MODAL",
        r"\bcat\b[^\n]*/proc/",
    ],
)
def test_nothing_prints_the_environment_or_traces_the_shell(pattern):
    assert not re.search(pattern, text(), re.MULTILINE), pattern


# The driver


def test_the_driver_gets_the_push_range_through_the_environment():
    driver = driver_step()
    assert re.search(r"^\s+PUSH_BEFORE: \$\{\{ github\.event\.before \}\}\s*$", driver, re.MULTILINE)
    assert re.search(r"^\s+PUSH_AFTER: \$\{\{ github\.event\.after \}\}\s*$", driver, re.MULTILINE)
    assert 'python bench/gpu_run.py --before "$PUSH_BEFORE" --after "$PUSH_AFTER"' in driver
    assert "--dry-run" not in driver
    assert "--detach" not in text()


def test_the_load_generator_is_built_before_the_driver_runs():
    order = steps()
    build = [i for i, s in enumerate(order) if re.search(r"\bmake loadgen\b", s)]
    driver = [i for i, s in enumerate(order) if "bench/gpu_run.py" in s]
    assert build and driver and build[0] < driver[0]


# The commit back to autopilot


def test_the_commit_step_runs_whatever_the_driver_did():
    assert re.search(r"^\s+if: always\(\)\s*$", commit_step(), re.MULTILINE)


def test_the_commit_step_stages_only_results_and_pushes_only_to_autopilot():
    step = commit_step()
    adds = re.findall(r"git add\b[^\n]*", step)
    assert adds == ["git add -- results/"], adds
    pushes = [p.strip() for p in re.findall(r"git push\b[^\n;&|]*", step)]
    assert pushes and all(p == "git push origin HEAD:refs/heads/autopilot" for p in pushes), pushes
    assert "git add -A" not in text() and "git add ." not in text()
    assert "git commit -a" not in text()


def test_the_commit_step_refuses_a_staged_file_outside_results():
    step = commit_step()
    assert "git diff --cached --name-only" in step
    assert "results/" in step


@pytest.mark.parametrize("word", ["--force", "-f ", "+HEAD", "main", "master", "git tag", "gh "])
def test_nothing_forces_or_reaches_another_branch(word):
    assert word not in commit_step()


def test_the_commit_step_has_no_secrets_and_no_token_in_a_url():
    step = commit_step()
    assert "secrets" not in step
    assert "x-access-token" not in text()
    assert "GITHUB_TOKEN" not in text()
