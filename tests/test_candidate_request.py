"""Slice 29: the `candidate` request kind, a performance pass on an engine release that is not the pin.

From the request file through the budget check and the driver command (bench/gpu_request.py,
bench/gpu_run.py) to the Modal entry point (bench/modal_app.py). Modal is never called: the driver
tests pass a fake runner, and the entry point gets stand-ins for its functions and the volume.

Every number in this file is a test fixture or comes from bench/matrix.py. None is a measurement.
"""

import ast
import inspect
import json
import subprocess
import sys
from decimal import ROUND_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gpu_request  # noqa: E402
import gpu_run  # noqa: E402
import matrix  # noqa: E402
import modal_app  # noqa: E402
import spend  # noqa: E402

TODAY = "2027-01-05"
GOOD_ENV = {"MODAL_TOKEN_ID": "ak-fixtureIdValue1234", "MODAL_TOKEN_SECRET": "as-fixtureSecretValue5678"}
NAME = "vllm-0.35.0"
TARGET = "bench/modal_app.py::candidate_vllm_0_35_0"


def body(**fields):
    b = {
        "kind": "candidate",
        "question": "How fast is vLLM 0.35.0 on the cells of the pin?",
        "limit_minutes": 45,
        "engine": "vllm",
        "version": "0.35.0",
    }
    b.update(fields)
    return b


def without(key):
    return {k: v for k, v in body().items() if k != key}


def write(directory: Path, name: str, content) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "results").mkdir()
    spend.create(tmp_path / "results" / "SPEND.md")
    return tmp_path


def request(repo, **fields):
    return write(repo / "runs" / "requests", f"{TODAY}-candidate-c01", body(**fields))


def smoked(repo, version="0.35.0"):
    record = {"kind": "image_smoke", "engine": "vllm", "version": version, "outcome": "success"}
    write(repo / "results" / "runs", f"2026-12-31-image-smoke-{version}", record)


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, *, cwd, timeout_s):
        self.calls.append((list(argv), timeout_s))
        return gpu_run.RunResult(returncode=0, seconds=900.0, timed_out=False, output="pulled 26 files\n")


# The cells


def test_a_candidate_runs_every_cell_the_pin_of_that_engine_has():
    """The gate compares cell by cell, so the two run sets must hold the same cells."""
    cells = matrix.candidate_cells("vllm", "0.35.0")
    assert cells == [c for c in matrix.matrix() if c.engine == "vllm"]
    assert any(not c.prefix_caching for c in cells)


@pytest.mark.parametrize("engine, version", [("vllm", "0.20.2"), ("vllm", "0.36.0"), ("sglang", "1.0.0")])
def test_a_version_with_no_candidate_app_has_no_cells(engine, version):
    with pytest.raises(ValueError, match=f"{engine} {version}"):
        matrix.candidate_cells(engine, version)


def test_every_candidate_has_an_image_and_is_not_the_pin():
    for engine, version in matrix.CANDIDATE_IMAGES:
        assert (engine, version) in matrix.ENGINE_IMAGES
        assert matrix.ENGINE_PINS[engine] != version


# The request file


def test_a_candidate_request_names_an_engine_version(repo):
    req = gpu_request.parse(request(repo))
    assert (req.kind, req.gpu, req.image, req.repeats) == ("candidate", "L4", ("vllm", "0.35.0"), 1)
    assert list(req.cells) == matrix.candidate_cells("vllm", "0.35.0")


def test_a_candidate_request_can_ask_for_more_passes(repo):
    assert gpu_request.parse(request(repo, repeats=2)).repeats == 2


@pytest.mark.parametrize(
    "content, message",
    [
        (without("engine"), "engine"),
        (without("version"), "version"),
        (body(selection={}), "selection"),
        (body(modes=["default"]), "modes"),
        (body(engine="tgi"), "engine"),
        (body(version="0.20.2"), "vllm 0.20.2"),
        (body(version="0.36.0"), "0.36.0"),
        (body(version=["0.35.0"]), "version"),
        (body(engine="sglang", version="1.0.0"), "sglang 1.0.0"),
        (body(repeats=0), "repeats"),
        (body(repeats=True), "repeats"),
    ],
)
def test_a_bad_candidate_request_is_refused_naming_the_field(repo, content, message):
    with pytest.raises(gpu_request.RequestError, match=message):
        gpu_request.parse(write(repo / "runs" / "requests", f"{TODAY}-x", content))


# The decision


def check(repo, path):
    return gpu_request.check(path, today=TODAY, ledger=repo / "results" / "SPEND.md")


@pytest.mark.parametrize("passes", [1, 2])
def test_the_budget_check_prices_every_pass_at_the_ledger_rate(repo, passes):
    smoked(repo)
    decision = check(repo, request(repo, repeats=passes))
    est = matrix.estimate(matrix.candidate_cells("vllm", "0.35.0"), repeats=passes)
    seconds = Decimal(str(est["total_seconds"]))
    assert decision.go, decision.reasons
    assert decision.estimate_usd == (seconds * spend.usd_per_second("L4")).quantize(spend.MONEY, rounding=ROUND_UP)


def test_a_candidate_waits_for_the_image_smoke_of_its_own_version(repo):
    smoked(repo, version="0.20.2")
    decision = check(repo, request(repo))
    assert not decision.go
    assert any("image_smoke" in r and "vllm 0.35.0" in r for r in decision.reasons)


# The driver


def test_the_driver_runs_the_candidate_entry_point_and_records_the_version(repo):
    smoked(repo)
    runner = FakeRunner()
    outcome = gpu_run.run_request(request(repo), root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert outcome.outcome == "success", outcome.reason
    assert runner.calls == [(["modal", "run", TARGET, "--confirm", "--passes", "1", "--first", "1"], 45 * 60)]
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-candidate-c01.json").read_text())
    assert (record["engine"], record["version"]) == ("vllm", "0.35.0")
    rows = spend.read(repo / "results" / "SPEND.md")
    assert [(r.entry.request, r.entry.gpu) for r in rows] == [(f"{TODAY}-candidate-c01", "L4")]


def test_candidate_passes_are_numbered_apart_from_the_baseline(repo):
    """r01 to r03 of the baseline must not push the first candidate pass to r04, and the other way."""
    smoked(repo)
    for name in ("r01", "r02", "r03"):
        (repo / "results" / "repeats" / name).mkdir(parents=True)
    path = request(repo)
    first = gpu_run.run_request(path, root=repo, today=TODAY, dry_run=True).argv
    assert first[-2:] == ["--first", "1"]
    (repo / "results" / "candidate" / NAME / "r01").mkdir(parents=True)
    (repo / "results" / "candidate" / "vllm-0.99.0" / "r07").mkdir(parents=True)
    second = gpu_run.run_request(path, root=repo, today=TODAY, dry_run=True).argv
    assert second[-2:] == ["--first", "2"]
    assert gpu_run.next_repeat(repo) == 4


def test_a_candidate_pass_above_r99_is_bad_input(repo):
    smoked(repo)
    (repo / "results" / "candidate" / NAME / "r99").mkdir(parents=True)
    outcome = gpu_run.run_request(request(repo), root=repo, today=TODAY, dry_run=True)
    assert outcome.exit_code == 2
    assert "r99" in outcome.reason


# The Modal entry point


@pytest.mark.parametrize("engine, version", matrix.CANDIDATE_IMAGES)
def test_each_candidate_has_its_own_app_so_the_baseline_never_builds_its_image(engine, version):
    name = gpu_run.candidate_entrypoint(engine, version)
    entry, gpu = getattr(modal_app, name), getattr(modal_app, f"run_{name}")
    assert entry.app is gpu.app
    assert entry.app is not modal_app.app
    options = inspect.signature(entry.info.raw_f).parameters
    assert {k: p.default for k, p in options.items()} == {"confirm": False, "passes": 1, "first": 1}


@pytest.mark.parametrize("engine, version", matrix.CANDIDATE_IMAGES)
def test_the_container_function_holds_and_checks_the_version_in_its_name(monkeypatch, engine, version):
    name = f"run_{gpu_run.candidate_entrypoint(engine, version)}"
    tree = ast.parse((ROOT / "bench" / "modal_app.py").read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    image = next(k.value for k in node.decorator_list[0].keywords if k.arg == "image")
    assert ast.unparse(image) == f"_engine_image({engine!r}, {version!r})"
    calls = []
    monkeypatch.setattr(modal_app, "_run_cells", lambda *args, **kw: calls.append((args, kw)))
    getattr(modal_app, name).info.raw_f([{"bucket": "short"}], False, "abc1234", "staging/r01")
    assert calls == [((engine, False, [{"bucket": "short"}], "abc1234", "staging/r01"), {"version": version})]


class Remote:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def remote(self, *args):
        self.log.append((self.name, *args))
        return []


@pytest.fixture
def passes(tmp_path, monkeypatch):
    """launch_passes with the container functions, the pull and the load generator replaced."""
    log = []
    monkeypatch.setattr(modal_app, "LOADGEN", __file__)
    monkeypatch.setattr(modal_app, "_pull_pass", lambda remote, local: log.append(("pull", remote, local)) or 2)

    def launch(**fields):
        options = {
            "set_dir": modal_app.candidate_set("vllm", "0.35.0"),
            "confirm": True,
            "passes": 2,
            "first": 1,
            "download": Remote(log, "download"),
            "functions": {"vllm": Remote(log, "gpu")},
            "results": tmp_path,
        }
        options.update(fields)
        modal_app.launch_passes(matrix.candidate_cells("vllm", "0.35.0"), **options)
        return log

    return launch


def test_candidate_passes_are_pulled_into_their_own_run_set(passes, tmp_path):
    log = passes()
    assert log[0] == ("download",)
    assert [entry[2] for entry in log if entry[0] == "pull"] == [
        tmp_path / "candidate" / NAME / "r01",
        tmp_path / "candidate" / NAME / "r02",
    ]
    runs = [entry for entry in log if entry[0] == "gpu"]
    assert [prefix_caching for _, _, prefix_caching, _, _ in runs] == [True, False, True, False]
    sent = [c for _, group, *_ in runs[:2] for c in group]
    assert len(sent) == len(matrix.candidate_cells("vllm", "0.35.0"))
    # Each pass is pulled from the directory its engines wrote to.
    assert [runs[0][-1], runs[2][-1]] == [entry[1] for entry in log if entry[0] == "pull"]


def test_nothing_is_launched_without_confirm(passes, capsys):
    assert passes(confirm=False) == []
    assert "Nothing was launched" in capsys.readouterr().out


def test_an_existing_candidate_pass_stops_the_run_before_any_container(passes, tmp_path):
    (tmp_path / "candidate" / NAME / "r02").mkdir(parents=True)
    with pytest.raises(SystemExit, match="candidate/vllm-0.35.0/r02"):
        passes()
    assert passes(confirm=False, first=3) == []  # the log is shared, so the refused call left nothing


def test_the_container_refuses_another_engine_version_before_it_starts_the_engine(tmp_path, monkeypatch):
    """A pass stored under 0.35.0 must come from 0.35.0."""
    monkeypatch.setattr(modal_app, "environment", lambda engine: {"engine_version": "0.20.2"})
    monkeypatch.setattr(modal_app.subprocess, "Popen", lambda *a, **k: pytest.fail("the engine was started"))
    with pytest.raises(RuntimeError, match="0.20.2.*0.35.0"):
        modal_app._run_cells("vllm", True, [], "abc1234", str(tmp_path), version="0.35.0")


def test_candidate_records_are_not_ignored_by_git():
    path = f"results/candidate/{NAME}/r01/vllm-short-c1.jsonl"
    if subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("not a git checkout")
    assert subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 1
