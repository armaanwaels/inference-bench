"""Slice 27b: the `cold_warm` request kind for vLLM issue 40896.

From the request file through the budget check and the driver command (bench/gpu_request.py,
bench/gpu_run.py) to the Modal entry point (bench/modal_correctness.py) and the loop over the arms
(bench/cold_warm.py). Modal is never called: the driver tests pass a fake runner and the arms run
against the mock server.

Every number in this file is a test fixture or comes from bench/matrix.py. None is a measurement.
"""

import inspect
import json
import subprocess
import sys
import types
from decimal import ROUND_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tests"))

import cold_warm  # noqa: E402
import correctness_run  # noqa: E402
import engine_server  # noqa: E402
import gpu_request  # noqa: E402
import gpu_run  # noqa: E402
import matrix  # noqa: E402
import mock_server  # noqa: E402
import spend  # noqa: E402
from test_cold_warm import MockStart  # noqa: E402

TODAY = "2027-01-01"
GOOD_ENV = {"MODAL_TOKEN_ID": "ak-fixtureIdValue1234", "MODAL_TOKEN_SECRET": "as-fixtureSecretValue5678"}
ARMS = ["cache-on", "cache-off", "batch-invariant"]
CELLS = [f"vllm-0.35.0-{arm}" for arm in ARMS]
RUN_ID = "20270101T2320Z-abc1234"


def body(**fields):
    b = {
        "kind": "cold_warm",
        "question": "Does a cold request differ from its warm repeat?",
        "limit_minutes": 40,
        "engine": "vllm",
        "version": "0.35.0",
        "arms": ARMS,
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
    (tmp_path / "runs" / "requests").mkdir(parents=True)
    return tmp_path


def request(repo, **fields):
    return write(repo / "runs" / "requests", f"{TODAY}-vllm-40896", body(**fields))


def smoked(repo):
    record = {"kind": "image_smoke", "engine": "vllm", "version": "0.35.0", "outcome": "success"}
    write(repo / "results" / "runs", "2026-12-30-image-smoke", record)


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, *, cwd, timeout_s):
        self.calls.append((list(argv), timeout_s))
        return gpu_run.RunResult(returncode=0, seconds=1200.0, timed_out=False, output="pulled 15 files\n")


# The arms and their estimate


def test_the_runner_and_the_request_share_one_list_of_arms():
    assert cold_warm.ARMS is matrix.COLD_WARM_ARMS
    assert [arm.name for arm in matrix.COLD_WARM_ARMS] == ARMS


def test_a_cell_is_named_like_the_directory_the_runner_writes():
    cells = matrix.cold_warm_cells("vllm", "0.35.0", ARMS)
    assert [c.name for c in cells] == CELLS
    assert [cold_warm.cell_name(c.arm, c.version) for c in cells] == CELLS


def test_the_estimate_is_one_engine_start_an_arm_and_two_passes_over_the_prompts():
    est = matrix.cold_warm_estimate(matrix.cold_warm_cells("vllm", "0.35.0", ARMS))
    one_arm = 2 * matrix.CORRECTNESS_PROMPTS * matrix.CORRECTNESS_MAX_TOKENS / matrix.SINGLE_STREAM_TOKENS_PER_S
    assert est["startup_seconds"] == 3 * matrix.ENGINE_START_SECONDS
    assert est["bench_seconds"] == pytest.approx(one_arm * (1 + 1 + matrix.DETERMINISTIC_SLOWDOWN))


def test_an_estimate_of_nothing_is_refused():
    with pytest.raises(ValueError, match="no cells"):
        matrix.cold_warm_estimate([])


# The request file


def test_a_cold_warm_request_names_an_engine_version_and_its_arms(repo):
    req = gpu_request.parse(request(repo))
    assert (req.kind, req.gpu, req.image, req.repeats) == ("cold_warm", "L4", ("vllm", "0.35.0"), 1)
    assert [c.name for c in req.cells] == CELLS


def test_one_arm_can_be_asked_for_alone_so_a_stopped_arm_can_run_again(repo):
    req = gpu_request.parse(request(repo, arms=["cache-off"]))
    assert [c.name for c in req.cells] == ["vllm-0.35.0-cache-off"]


@pytest.mark.parametrize(
    "content, message",
    [
        (without("engine"), "engine"),
        (without("version"), "version"),
        (without("arms"), "arms"),
        (body(modes=["default"]), "modes"),
        (body(repeats=2), "repeats"),
        (body(engine="tgi"), "engine"),
        (body(engine="sglang", version="1.0.0"), "sglang 1.0.0"),
        (body(version="0.20.2"), "vllm 0.20.2"),
        (body(version="0.36.0"), "0.36.0"),
        (body(arms=[]), "arms"),
        (body(arms="cache-on"), "arms"),
        (body(arms=["cache-on", "cache-on"]), "twice"),
        (body(arms=["warm"]), "warm"),
        (body(arms=[True]), "arm"),
        (body(arms=[["cache-on"]]), "arm"),
    ],
)
def test_a_bad_cold_warm_request_is_refused_naming_the_field(repo, content, message):
    with pytest.raises(gpu_request.RequestError, match=message):
        gpu_request.parse(write(repo / "runs" / "requests", f"{TODAY}-x", content))


# The decision


def check(repo, path):
    return gpu_request.check(path, today=TODAY, ledger=repo / "results" / "SPEND.md")


def test_the_budget_check_uses_the_estimate_of_the_arms_at_the_ledger_rate(repo):
    smoked(repo)
    decision = check(repo, request(repo))
    est = matrix.cold_warm_estimate(matrix.cold_warm_cells("vllm", "0.35.0", ARMS))
    seconds = Decimal(str(est["total_seconds"]))
    assert decision.go, decision.reasons
    assert decision.estimate_minutes == (seconds / 60).quantize(spend.MINUTES, rounding=ROUND_UP)
    assert decision.estimate_usd == (seconds * spend.usd_per_second("L4")).quantize(spend.MONEY, rounding=ROUND_UP)


def test_a_cold_warm_request_waits_for_the_image_smoke_of_its_engine_version(repo):
    decision = check(repo, request(repo))
    assert not decision.go
    assert any("image_smoke" in r and "vllm 0.35.0" in r for r in decision.reasons)


def test_a_limit_below_the_estimate_aborts(repo):
    smoked(repo)
    decision = check(repo, request(repo, limit_minutes=10))
    assert any("does not fit" in r for r in decision.reasons)


# The driver


def test_the_driver_runs_the_entry_point_with_confirm_and_the_arms_and_writes_a_row(repo):
    smoked(repo)
    runner = FakeRunner()
    outcome = gpu_run.run_request(request(repo), root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert outcome.outcome == "success", outcome.reason
    target = "bench/modal_correctness.py::cold_warm_vllm_0_35_0"
    assert runner.calls == [(["modal", "run", target, "--confirm", "--arms", ",".join(ARMS)], 40 * 60)]
    rows = spend.read(repo / "results" / "SPEND.md")
    assert [(r.entry.request, r.entry.gpu) for r in rows] == [(f"{TODAY}-vllm-40896", "L4")]


def test_an_arm_already_in_the_results_is_bad_input_and_never_launched(repo):
    smoked(repo)
    (repo / "results" / "cold_warm" / CELLS[2]).mkdir(parents=True)
    runner = FakeRunner()
    outcome = gpu_run.run_request(request(repo), root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert outcome.exit_code == 2
    assert CELLS[2] in outcome.reason
    assert runner.calls == []
    assert spend.read(repo / "results" / "SPEND.md") == []


def test_an_arm_in_the_results_does_not_stop_a_request_for_another_arm(repo):
    smoked(repo)
    (repo / "results" / "cold_warm" / CELLS[0]).mkdir(parents=True)
    path = request(repo, arms=["cache-off"])
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, runner=FakeRunner(), env=GOOD_ENV)
    assert outcome.outcome == "success", outcome.reason


# The Modal entry point


@pytest.fixture
def mc():
    return pytest.importorskip("modal_correctness")


@pytest.mark.parametrize("engine, version", matrix.COLD_WARM_IMAGES)
def test_the_entry_point_named_by_the_driver_is_on_the_app_of_its_engine_version(mc, engine, version):
    name = gpu_run.cold_warm_entrypoint(engine, version)
    assert getattr(mc, name).app is mc.APPS[(engine, version)]
    assert getattr(mc, f"run_{name}").app is mc.APPS[(engine, version)]
    default = inspect.signature(getattr(mc, name).info.raw_f).parameters
    assert default["confirm"].default is False
    assert default["arms"].default == ",".join(ARMS)


def test_the_runner_is_in_the_image_and_its_import_is_part_of_the_smoke_check(mc):
    assert "bench/cold_warm.py" in mc.IMAGE_FILES
    assert "cold_warm" in mc.BENCH_MODULES


class Fake:
    def __init__(self, report=None, pulled=(["a"], [])):
        self.report = report if report is not None else [{"arm": arm, "ok": True} for arm in ARMS]
        self.pulled = pulled
        self.calls = []

    def run(self, arms, commit, run_id):
        self.calls.append(("run", arms, commit, run_id))
        return self.report

    def pull(self, remote, local):
        self.calls.append(("pull", remote, local))
        return self.pulled


def launch(mc, fake, tmp_path, arms="cache-on,cache-off,batch-invariant", confirm=True):
    return mc.cold_warm_launch(
        "vllm", "0.35.0", arms, confirm=confirm, run=fake.run, pull=fake.pull, results=tmp_path, commit="abc1234"
    )


def test_without_confirm_only_the_estimate_is_printed(mc, tmp_path, capsys):
    fake = Fake()
    assert launch(mc, fake, tmp_path, confirm=False) == 0
    out = capsys.readouterr().out
    est = matrix.cold_warm_estimate(matrix.cold_warm_cells("vllm", "0.35.0", ARMS))
    assert f"${est['total_usd']:.2f}" in out
    assert "Nothing was launched" in out
    assert fake.calls == []


def test_a_confirmed_run_pulls_into_results_cold_warm(mc, tmp_path):
    fake = Fake()
    assert launch(mc, fake, tmp_path, arms="cache-off, cache-on") == 0
    (_, arms, commit, run_id), (_, remote, local) = fake.calls
    assert (arms, commit) == ("cache-off,cache-on", "abc1234")
    assert remote == mc.remote_dir(run_id, "vllm", "0.35.0")
    assert local == tmp_path / "cold_warm"


def test_an_arm_in_the_repository_stops_the_run_before_the_container(mc, tmp_path):
    (tmp_path / "cold_warm" / CELLS[1]).mkdir(parents=True)
    fake = Fake()
    with pytest.raises(FileExistsError, match=CELLS[1]):
        launch(mc, fake, tmp_path)
    assert fake.calls == []


@pytest.mark.parametrize(
    "report, pulled",
    [
        ([{"arm": "cache-on", "ok": False, "error": "engine process 1 exited with code 1"}], (["a"], [])),
        (None, (["a"], [CELLS[0]])),
    ],
)
def test_an_arm_that_stopped_or_is_incomplete_exits_one_after_the_pull(mc, tmp_path, report, pulled):
    fake = Fake(report, pulled)
    assert launch(mc, fake, tmp_path) == 1
    assert fake.calls[-1][0] == "pull"


def test_the_pull_takes_the_files_of_a_finished_arm(mc, tmp_path):
    remote = mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    files = ["first.json", "second.json", "server.json", "cache.json", "comparison.json"]
    entries = [(f"{remote}/{CELLS[0]}/{name}", True) for name in files]
    entries += [(f"{remote}/{CELLS[1]}", False), (f"{remote}/{CELLS[1]}/first.json", True)]
    targets, incomplete = mc.pull_targets(entries, remote, tmp_path)
    assert sorted(local.name for _, local in targets) == sorted(files)
    assert incomplete == [CELLS[1]]


def test_the_container_gives_each_arm_its_own_command_and_mode(mc, tmp_path, monkeypatch):
    """The part that runs on the GPU, with the download, the volume and the engine replaced."""
    calls = {"commits": 0, "starts": []}

    class Volume:
        def commit(self):
            calls["commits"] += 1

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda model, **options: calls.update(model=model)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(mc, "vol", Volume())
    monkeypatch.setattr(engine_server, "environment", lambda engine: {"engine_version": "0.35.0"})
    monkeypatch.setattr(correctness_run, "engine_starts", lambda *args: calls["starts"].append(args))

    def run_arm(arm, version, *, start, out_dir, environment, commit):
        calls.update(out_dir=out_dir, commit=commit, environment=environment)
        return {"cold_equals_warm": "exact", "cache_as_intended": True}

    monkeypatch.setattr(cold_warm, "run_arm", run_arm)
    report = mc._run_cold_warm("vllm", "0.35.0", ",".join(ARMS), "abc1234", RUN_ID)
    assert [r["arm"] for r in report if r["ok"]] == ARMS
    assert calls["model"] == matrix.MODEL
    assert calls["starts"] == [
        ("vllm", arm.mode, cold_warm.arm_command(arm), engine_server.PORT) for arm in matrix.COLD_WARM_ARMS
    ]
    assert calls["out_dir"] == Path("/vol") / mc.remote_dir(RUN_ID, "vllm", "0.35.0")
    assert (calls["commit"], calls["environment"]) == ("abc1234", {"engine_version": "0.35.0"})
    assert calls["commits"] == 4  # after the weights and after every arm


# The loop over the arms


def run_arms(tmp_path, starts):
    """Every arm on the mock. starts maps an arm to its engine start, a healthy one by default."""
    asked = []
    saved = []

    def start_for(arm):
        asked.append(arm.name)
        start = starts.get(arm.name) or MockStart()
        if isinstance(start, Exception):
            raise start
        return start

    report = cold_warm.run_arms(
        matrix.COLD_WARM_ARMS,
        "0.35.0",
        start_for=start_for,
        out_dir=tmp_path,
        after_arm=lambda: saved.append(len(asked)),
        model=mock_server.DEFAULT_MODEL,
        settle_s=0,
    )
    return report, asked, saved


def test_every_arm_runs_on_its_own_start_and_is_saved_before_the_next(tmp_path):
    report, asked, saved = run_arms(tmp_path, {})
    assert asked == ARMS
    assert saved == [1, 2, 3]
    assert [(r["arm"], r["ok"], r["cold_equals_warm"]) for r in report] == [(arm, True, "exact") for arm in ARMS]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(CELLS)


@pytest.mark.parametrize(
    "broken", [MockStart(dies_after=1), correctness_run.EngineError("not ready"), OSError("disk full")]
)
def test_an_arm_that_stops_does_not_stop_the_next(tmp_path, broken):
    """Any error counts: the GPU is paid for, and an error that left the loop would lose every arm."""
    report, asked, saved = run_arms(tmp_path, {"cache-on": broken})
    assert asked == ARMS
    assert saved == [1, 2, 3]
    assert [r["ok"] for r in report] == [False, True, True]
    assert report[0]["error"]
    assert not (tmp_path / CELLS[0] / "comparison.json").exists()
    assert (tmp_path / CELLS[1] / "comparison.json").exists()


def test_the_driver_modules_still_import_without_modal():
    """The budget check runs in the cloud run too, and must not define Modal apps."""
    code = f"import sys; sys.path.insert(0, {str(ROOT / 'bench')!r}); import gpu_run; assert 'modal' not in sys.modules"
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
