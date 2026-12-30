"""The correctness app on Modal and the server module it shares with modal_app (plan slice 22b).

Pure functions and module layout only. Nothing here reaches Modal, an engine or the network.
"""

import ast
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

import modal
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import engine_server  # noqa: E402
import matrix  # noqa: E402
import modal_app  # noqa: E402
import modal_correctness as mc  # noqa: E402

RUN_ID = "20261220T2330Z-abc1234"
LOCAL_BENCH_MODULES = {p.stem for p in (ROOT / "bench").glob("*.py")}


def _bench_imports(path: Path, *, top_level_only: bool) -> set[str]:
    """Names of modules in bench/ that the file imports."""
    tree = ast.parse(path.read_text())
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names & LOCAL_BENCH_MODULES


# The shared server module


def test_the_server_command_and_environment_left_modal_app():
    tree = ast.parse((ROOT / "bench" / "modal_app.py").read_text())
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not defined & {"_server_command", "_environment", "server_command", "environment"}
    assert "engine_server" in _bench_imports(ROOT / "bench" / "modal_app.py", top_level_only=True)


def test_the_server_module_needs_neither_modal_nor_the_correctness_code():
    path = ROOT / "bench" / "engine_server.py"
    assert _bench_imports(path, top_level_only=False) == {"matrix"}
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "modal" not in imported


@pytest.mark.parametrize(
    ("engine", "mode", "wanted"),
    [
        ("vllm", "default", ["--no-enable-prefix-caching"]),
        ("vllm", "deterministic", ["--no-enable-prefix-caching"]),
        ("sglang", "default", ["--disable-radix-cache"]),
        (
            "sglang",
            "deterministic",
            ["--disable-radix-cache", "--enable-deterministic-inference", "--attention-backend", "fa3"],
        ),
    ],
)
def test_a_correctness_server_has_the_cache_off_and_the_mode_flags(engine, mode, wanted):
    command = engine_server.server_command(engine, prefix_caching=False, mode=mode)
    assert command[-len(wanted) :] == wanted
    assert command[command.index("--port") + 1] == str(engine_server.PORT)


def test_every_bench_module_modal_app_imports_is_in_each_of_its_images():
    imported = _bench_imports(ROOT / "bench" / "modal_app.py", top_level_only=True)
    assert imported == {Path(name).stem for name in modal_app.LOCAL_MODULES}
    for name in modal_app.LOCAL_MODULES:
        assert (ROOT / "bench" / name).is_file()


# The image of the correctness app


def test_every_bench_module_the_correctness_code_imports_is_in_the_image():
    listed = {Path(f).stem for f in mc.IMAGE_FILES if f.endswith(".py")}
    for module in listed | {"modal_correctness"}:
        assert _bench_imports(ROOT / "bench" / f"{module}.py", top_level_only=False) <= listed, module
    for name in mc.IMAGE_FILES:
        assert name.startswith("bench/")
        assert (ROOT / name).is_file(), name


def test_the_listed_files_alone_import_and_keep_the_prompt_set_path(tmp_path):
    copy = tmp_path / "inference-bench"
    for name in mc.IMAGE_FILES:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, copy / name)
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(copy / 'bench')!r})\n"
        "import correctness, correctness_run, engine_server\n"
        "print(json.dumps(correctness.prompt_set_record('correctness_v1')))\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    record = json.loads(done.stdout)
    assert record["path"] == "bench/prompts/correctness_v1.jsonl"
    assert mc.IMAGE_ROOT.endswith("/inference-bench")


# One app per engine version


def test_there_is_one_app_per_engine_version_each_with_its_run_and_smoke_entry_points():
    assert set(mc.APPS) == set(matrix.ENGINE_IMAGES)
    names = [app.name for app in mc.APPS.values()]
    assert len(set(names)) == len(names)
    assert "inference-bench" not in names
    runnables = [m for _, m in inspect.getmembers(mc) if isinstance(m, (modal.Function, modal.app.LocalEntrypoint))]
    for (engine, version), app in mc.APPS.items():
        entry = mc.entrypoint_name(engine, version)
        assert getattr(mc, entry).app is app
        assert getattr(mc, f"run_{entry}").app is app
        assert getattr(mc, f"smoke_{entry}").app is app
        assert getattr(mc, f"run_smoke_{entry}").app is app
        # The run and the smoke check, each a function and an entry point, and the same two for
        # the cold and warm run where there is one (slice 27b).
        wanted = 6 if (engine, version) in matrix.COLD_WARM_IMAGES else 4
        assert len([r for r in runnables if r.app is app]) == wanted


def test_entry_point_names_are_python_names():
    assert mc.entrypoint_name("vllm", "0.35.0") == "vllm_0_35_0"
    assert mc.entrypoint_name("sglang", "1.0.0") == "sglang_1_0_0"


# What one run covers


def test_cells_are_grouped_by_mode_with_both_profiles():
    groups = mc.cells_by_mode("vllm", "0.35.0", "default,deterministic")
    assert list(groups) == ["default", "deterministic"]
    for mode, cells in groups.items():
        assert {(c.engine, c.version, c.mode) for c in cells} == {("vllm", "0.35.0", mode)}
        assert [c.profile for c in cells] == list(matrix.CORRECTNESS_PROFILES)


def test_one_mode_can_be_asked_for_alone():
    assert list(mc.cells_by_mode("sglang", "1.0.0", "deterministic")) == ["deterministic"]


@pytest.mark.parametrize(
    ("engine", "version", "modes"),
    [
        ("sglang", "0.5.2", "deterministic"),
        ("vllm", "0.35.0", "exact"),
        ("vllm", "0.35.0", ""),
        ("vllm", "0.35.0", "default,default"),
        ("vllm", "0.34.0", "default"),
    ],
)
def test_a_selection_with_no_cells_or_an_unknown_part_is_refused(engine, version, modes):
    with pytest.raises(ValueError):
        mc.cells_by_mode(engine, version, modes)


def test_the_sglang_pin_runs_its_default_mode():
    groups = mc.cells_by_mode("sglang", "0.5.2", "default")
    assert [c.name for c in groups["default"]] == ["sglang-0.5.2-default-greedy", "sglang-0.5.2-default-seeded"]


# Files on the volume and in the repository


def test_the_staging_directory_is_under_a_run_id_and_never_under_results():
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    assert remote == f"correctness-staging/{RUN_ID}/vllm-0.35.0"


@pytest.mark.parametrize("bad", ["", "a/b", "..", "has space"])
def test_a_bad_run_id_is_refused(bad):
    with pytest.raises(ValueError):
        mc.remote_dir(bad, "vllm", "0.35.0")


def _entries(remote: str, files: dict[str, list[str]]) -> list[tuple[str, bool]]:
    entries = []
    for cell, names in files.items():
        entries.append((f"{remote}/{cell}", False))
        entries += [(f"{remote}/{cell}/{name}", True) for name in names]
    return entries


def test_only_cells_with_a_comparison_are_pulled(tmp_path):
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    done = ["reference-1.json", "reference-2.json", "b16-f1.json", "server.json", "comparison.json"]
    entries = _entries(remote, {"vllm-0.35.0-default-greedy": done, "vllm-0.35.0-default-seeded": done[:2]})
    targets, incomplete = mc.pull_targets(entries, remote, tmp_path)
    assert incomplete == ["vllm-0.35.0-default-seeded"]
    assert sorted(local.name for _, local in targets) == sorted(done)
    for source, local in targets:
        assert source.startswith(f"{remote}/vllm-0.35.0-default-greedy/")
        assert local.parent == tmp_path / "vllm-0.35.0-default-greedy"


def test_paths_may_come_without_the_leading_part_or_with_a_slash(tmp_path):
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    entries = [("/" + path, is_file) for path, is_file in _entries(remote, {"c": ["comparison.json"]})]
    targets, _ = mc.pull_targets(entries, remote, tmp_path)
    assert targets == [(f"{remote}/c/comparison.json", tmp_path / "c" / "comparison.json")]


def test_paths_relative_to_the_run_directory_are_read_the_same(tmp_path):
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    entries = [("c", False), ("c/comparison.json", True)]
    targets, _ = mc.pull_targets(entries, remote, tmp_path)
    assert targets == [(f"{remote}/c/comparison.json", tmp_path / "c" / "comparison.json")]


@pytest.mark.parametrize(
    "path",
    ["other-run/c/comparison.json", "{remote}/c/deeper/x.json", "{remote}/loose.json", "{remote}/../c/x.json"],
)
def test_a_file_outside_one_cell_directory_is_refused(tmp_path, path):
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    entries = _entries(remote, {"c": ["comparison.json"]}) + [(path.format(remote=remote), True)]
    with pytest.raises(ValueError):
        mc.pull_targets(entries, remote, tmp_path)


def test_a_run_with_no_complete_cell_is_an_error(tmp_path):
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    with pytest.raises(ValueError, match="no cell"):
        mc.pull_targets(_entries(remote, {"c": ["reference-1.json"]}), remote, tmp_path)


def test_cells_already_in_the_repository_are_refused(tmp_path):
    cells = mc.cells_by_mode("vllm", "0.35.0", "default")["default"]
    mc.refuse_existing(tmp_path, cells)
    (tmp_path / cells[1].name).mkdir()
    with pytest.raises(FileExistsError, match=cells[1].name):
        mc.refuse_existing(tmp_path, cells)


# The local side of a run


class Fake:
    def __init__(self, report=None, pulled=(["a"], [])):
        self.report = report if report is not None else [{"mode": "default", "ok": True}]
        self.pulled = pulled
        self.calls = []

    def run(self, modes, commit, run_id):
        self.calls.append(("run", modes, commit, run_id))
        return self.report

    def pull(self, remote, local):
        self.calls.append(("pull", remote, local))
        return self.pulled


def test_nothing_is_launched_without_confirm(tmp_path, capsys):
    fake = Fake()
    code = mc.launch(
        "vllm", "0.35.0", "default,deterministic", confirm=False, run=fake.run, pull=fake.pull, results=tmp_path
    )
    out = capsys.readouterr().out
    assert code == 0
    assert fake.calls == []
    assert "Nothing was launched" in out
    est = matrix.correctness_estimate(
        [c for g in mc.cells_by_mode("vllm", "0.35.0", "default,deterministic").values() for c in g]
    )
    assert f"${est['total_usd']:.2f}" in out
    assert "4 correctness cells of vllm 0.35.0" in out


def test_a_confirmed_run_calls_the_container_then_pulls_into_results_correctness(tmp_path):
    fake = Fake()
    code = mc.launch(
        "vllm", "0.35.0", "default", confirm=True, run=fake.run, pull=fake.pull, results=tmp_path, commit="abc1234"
    )
    assert code == 0
    (run, modes, commit, run_id), (pull, remote, local) = fake.calls
    assert (run, modes, commit, pull) == ("run", "default", "abc1234", "pull")
    assert run_id.endswith("-abc1234")
    assert remote == mc.remote_dir(run_id, "vllm", "0.35.0")
    assert local == tmp_path / "correctness"


def test_a_cell_already_in_the_repository_stops_the_run_before_the_container(tmp_path):
    (tmp_path / "correctness" / "vllm-0.35.0-default-greedy").mkdir(parents=True)
    fake = Fake()
    with pytest.raises(FileExistsError):
        mc.launch("vllm", "0.35.0", "default", confirm=True, run=fake.run, pull=fake.pull, results=tmp_path)
    assert fake.calls == []


@pytest.mark.parametrize(
    ("report", "pulled"),
    [
        ([{"mode": "default", "ok": False, "error": "engine process 1 exited with code 1"}], (["a"], [])),
        ([{"mode": "default", "ok": True}], (["a"], ["vllm-0.35.0-default-seeded"])),
    ],
)
def test_a_mode_that_stopped_or_an_incomplete_cell_exits_one(tmp_path, report, pulled):
    fake = Fake(report, pulled)
    assert mc.launch("vllm", "0.35.0", "default", confirm=True, run=fake.run, pull=fake.pull, results=tmp_path) == 1
