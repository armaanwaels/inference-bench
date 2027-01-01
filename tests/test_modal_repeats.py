"""The repeats layout of the Modal app (plan slice 13b). Pure functions only: nothing reaches Modal.

Each pass of a repeats run writes to its own directory on the volume, under a run id, and is
pulled back to `results/repeats/rNN/`. The one-run-per-cell files at the top of `results/` are
never written by a repeats run.
"""

import ast
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import modal_app  # noqa: E402


def test_remote_repeat_dirs_are_under_a_run_id_and_never_under_results():
    remote = modal_app.remote_repeat_dir("20261209T2300Z-abc1234", 1)
    assert remote == "repeats-staging/20261209T2300Z-abc1234/r01"
    assert not remote.startswith("results")


@pytest.mark.parametrize("bad", ["", "a/b", "..", "has space"])
def test_a_run_id_with_a_slash_or_space_is_refused(bad):
    with pytest.raises(ValueError):
        modal_app.remote_repeat_dir(bad, 1)


def test_local_repeat_dirs_are_results_repeats_rnn():
    assert modal_app.local_repeat_dir(Path("results"), 3) == Path("results/repeats/r03")


def test_repeat_indices_start_at_first_and_count_passes(tmp_path):
    assert modal_app.repeat_indices(tmp_path, first=2, passes=3) == [2, 3, 4]


def test_repeat_indices_refuse_to_overwrite_a_pass_that_exists(tmp_path):
    (tmp_path / "repeats" / "r02").mkdir(parents=True)
    with pytest.raises(SystemExit, match="r02"):
        modal_app.repeat_indices(tmp_path, first=1, passes=2)


@pytest.mark.parametrize(("first", "passes"), [(0, 1), (1, 0), (99, 2)])
def test_repeat_indices_refuse_numbers_outside_r01_to_r99(tmp_path, first, passes):
    with pytest.raises((SystemExit, ValueError)):
        modal_app.repeat_indices(tmp_path, first=first, passes=passes)


REMOTE = "repeats-staging/run1/r01"


def test_pull_targets_map_each_file_of_the_pass_to_the_local_directory():
    entries = [
        (f"{REMOTE}/vllm-short-c1.json", True),
        (f"{REMOTE}/vllm-short-c1.jsonl", True),
        (f"/{REMOTE}/coldstart-vllm-pc.json", True),
    ]
    local = Path("results/repeats/r01")
    assert modal_app.pull_targets(entries, REMOTE, local) == [
        (f"{REMOTE}/vllm-short-c1.json", local / "vllm-short-c1.json"),
        (f"{REMOTE}/vllm-short-c1.jsonl", local / "vllm-short-c1.jsonl"),
        (f"{REMOTE}/coldstart-vllm-pc.json", local / "coldstart-vllm-pc.json"),
    ]


def test_pull_targets_accept_bare_names_and_skip_directories():
    entries = [("vllm-short-c1.json", True), (f"{REMOTE}/sub", False)]
    assert modal_app.pull_targets(entries, REMOTE, Path("x")) == [
        (f"{REMOTE}/vllm-short-c1.json", Path("x") / "vllm-short-c1.json")
    ]


@pytest.mark.parametrize(
    "path",
    ["results/vllm-short-c1.json", "repeats-staging/run1/r02/a.json", f"{REMOTE}/sub/a.json", f"{REMOTE}/.."],
)
def test_pull_targets_refuse_files_outside_the_pass_directory(path):
    with pytest.raises(ValueError):
        modal_app.pull_targets([(path, True)], REMOTE, Path("x"))


def test_pull_targets_refuse_an_empty_pass():
    """A pass that wrote nothing is a failure, never an empty result directory."""
    with pytest.raises(ValueError):
        modal_app.pull_targets([], REMOTE, Path("x"))


def test_the_engine_functions_write_to_results_unless_told_otherwise():
    """The `main` entry point keeps writing the one-run-per-cell files where it always did."""
    param = inspect.signature(modal_app._run_cells).parameters["out_subdir"]
    assert param.default == "results"


def _entrypoints():
    tree = ast.parse((ROOT / "bench" / "modal_app.py").read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if any(ast.unparse(d) == "app.local_entrypoint()" for d in node.decorator_list):
                found[node.name] = node
    return found


def test_the_repeats_entry_point_takes_the_options_the_driver_passes():
    node = _entrypoints()["repeats"]
    names = [a.arg for a in node.args.args]
    assert names == ["confirm", "engines", "cache", "concurrency", "passes", "first"]
    defaults = dict(zip(names[-len(node.args.defaults) :], (ast.unparse(d) for d in node.args.defaults), strict=True))
    assert defaults["confirm"] == "False", "nothing may launch without --confirm"


def test_the_repeats_entry_point_never_pulls_into_the_top_of_results():
    """Only `main` may write the one-run-per-cell files; `repeats` pulls through pull_targets."""
    source = ast.unparse(_entrypoints()["repeats"])
    assert "vol." not in source
    assert "launch_passes" in source and "set_dir=REPEATS_SET" in source
    shared = inspect.getsource(modal_app.launch_passes)
    assert "vol." not in shared
    assert "_pull_pass" in shared


def test_per_request_records_of_repeats_are_not_ignored_by_git():
    """The ignore rule `results/*.jsonl` covers the top of results/ only; repeats keep their records."""
    import subprocess

    if subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("not a git checkout")
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", "results/repeats/r01/vllm-short-c1.jsonl"], cwd=ROOT
    )
    assert ignored.returncode == 1, "per-request records of repeats would not be committed"
    top = subprocess.run(["git", "check-ignore", "-q", "--no-index", "results/vllm-short-c1.jsonl"], cwd=ROOT)
    assert top.returncode == 0
