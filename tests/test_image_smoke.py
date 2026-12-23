"""The smoke check of the correctness images (slice 22d).

An `image_smoke` request builds the correctness image of one engine version
(bench/modal_correctness.py) and checks it on CPU, with no GPU. A `correctness` request for an
engine version is refused by the budget check until an image smoke check of that version has a run
record in results/runs/ with outcome "success".

Modal is never called: the driver tests pass a fake runner, and the container check is called with
fakes in place of the installed package and the engine import.

Every number in this file is a test fixture or comes from bench/matrix.py. None is a measurement.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import engine_server  # noqa: E402
import gpu_request  # noqa: E402
import gpu_run  # noqa: E402
import matrix  # noqa: E402
import spend  # noqa: E402

TODAY = "2026-12-23"
TOMORROW = "2026-12-24"
GOOD_ENV = {"MODAL_TOKEN_ID": "ak-fixtureIdValue1234", "MODAL_TOKEN_SECRET": "as-fixtureSecretValue5678"}


def smoke_body(**fields):
    b = {
        "kind": "image_smoke",
        "question": "Does the vLLM 0.35.0 correctness image build and import on CPU?",
        "limit_minutes": 30,
        "engine": "vllm",
        "version": "0.35.0",
    }
    b.update(fields)
    return b


def correctness_body(**fields):
    b = {
        "kind": "correctness",
        "question": "Does output change with batch size on vLLM 0.35.0?",
        "limit_minutes": 45,
        "engine": "vllm",
        "version": "0.35.0",
        "modes": ["default", "deterministic"],
    }
    b.update(fields)
    return b


def without(key):
    return {k: v for k, v in smoke_body().items() if k != key}


def write(directory: Path, name: str, content) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def record(repo: Path, name: str, **fields) -> Path:
    body = {"request": name, "kind": "image_smoke", "engine": "vllm", "version": "0.35.0", "outcome": "success"}
    body.update(fields)
    return write(repo / "results" / "runs", name, body)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "runs" / "requests").mkdir(parents=True)
    spend.create(tmp_path / "results" / "SPEND.md")
    return tmp_path


class FakeRunner:
    def __init__(self, returncode=0):
        self.calls = []
        self.returncode = returncode

    def __call__(self, argv, *, cwd, timeout_s):
        self.calls.append({"argv": list(argv), "timeout_s": timeout_s})
        return gpu_run.RunResult(returncode=self.returncode, seconds=120.0, timed_out=False, output="ok\n")


def check(repo: Path, path: Path, today: str = TODAY):
    return gpu_request.check(
        path, today=today, ledger=repo / "results" / "SPEND.md", records_dir=repo / "results" / "runs"
    )


# The request file


def test_an_image_smoke_request_is_a_known_kind_with_no_gpu():
    assert "image_smoke" in gpu_request.KINDS
    assert gpu_request.GPU_BY_KIND["image_smoke"] == "none"


def test_an_image_smoke_request_names_one_engine_version_and_no_cells(repo):
    req = gpu_request.parse(write(repo / "runs" / "requests", f"{TODAY}-image-smoke-vllm", smoke_body()))
    assert req.kind == "image_smoke"
    assert req.gpu == "none"
    assert req.cells == ()
    assert req.image == ("vllm", "0.35.0")


def test_a_correctness_request_also_names_its_engine_version(repo):
    req = gpu_request.parse(write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body()))
    assert req.image == ("vllm", "0.35.0")


def test_other_kinds_name_no_engine_version(repo):
    req = gpu_request.parse(
        write(repo / "runs" / "requests", f"{TODAY}-s", {"kind": "smoke", "question": "q", "limit_minutes": 30})
    )
    assert req.image is None


@pytest.mark.parametrize(
    "content, message",
    [
        (without("engine"), "engine"),
        (without("version"), "version"),
        (smoke_body(modes=["default"]), "modes"),
        (smoke_body(selection={}), "selection"),
        (smoke_body(repeats=1), "repeats"),
        (smoke_body(engine="tgi"), "engine"),
        (smoke_body(version="0.21.0"), "0.21.0"),
        (smoke_body(version=1), "version"),
    ],
)
def test_a_bad_image_smoke_request_is_refused_naming_the_field(repo, content, message):
    with pytest.raises(gpu_request.RequestError, match=message):
        gpu_request.parse(write(repo / "runs" / "requests", f"{TODAY}-x", content))


@pytest.mark.parametrize("engine, version", sorted(matrix.ENGINE_IMAGES))
def test_every_engine_version_with_an_image_can_be_smoke_checked(repo, engine, version):
    path = write(repo / "runs" / "requests", f"{TODAY}-x", smoke_body(engine=engine, version=version))
    assert gpu_request.parse(path).image == (engine, version)


def test_the_estimate_of_an_image_smoke_is_its_time_limit_at_the_cpu_rate(repo):
    decision = check(repo, write(repo / "runs" / "requests", f"{TODAY}-x", smoke_body()))
    assert decision.go, decision.reasons
    assert decision.estimate_minutes == 30
    assert decision.estimate_usd == decision.worst_usd


# The wait rule


def test_a_correctness_request_waits_for_an_image_smoke_of_its_engine_version(repo):
    decision = check(repo, write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body()))
    assert not decision.go
    assert any("image_smoke" in r and "vllm 0.35.0" in r for r in decision.reasons)


def test_a_successful_image_smoke_record_lets_the_correctness_request_go(repo):
    record(repo, "2026-12-22-image-smoke-vllm")
    decision = check(repo, write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body()))
    assert decision.go, decision.reasons


@pytest.mark.parametrize(
    "fields",
    [
        {"outcome": "failed"},
        {"outcome": "refused"},
        {"outcome": "timeout"},
        {"version": "0.20.2"},
        {"engine": "sglang", "version": "1.0.0"},
        {"kind": "smoke"},
        {"kind": "correctness"},
    ],
)
def test_only_a_successful_image_smoke_of_the_same_version_counts(repo, fields):
    record(repo, "2026-12-22-other", **fields)
    decision = check(repo, write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body()))
    assert not decision.go


def test_a_damaged_record_never_counts_and_does_not_stop_the_check(repo):
    write(repo / "results" / "runs", "2026-12-22-damaged", "{not json")
    write(repo / "results" / "runs", "2026-12-22-list", "[1, 2]")
    decision = check(repo, write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body()))
    assert not decision.go
    assert any("image_smoke" in r for r in decision.reasons)


def test_an_image_smoke_request_does_not_wait_for_anything(repo):
    decision = check(repo, write(repo / "runs" / "requests", f"{TODAY}-x", smoke_body()))
    assert decision.go, decision.reasons


def test_the_records_directory_defaults_to_runs_next_to_the_ledger(repo):
    record(repo, "2026-12-22-image-smoke-vllm")
    path = write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body())
    decision = gpu_request.check(path, today=TODAY, ledger=repo / "results" / "SPEND.md")
    assert decision.go, decision.reasons


# The driver


def test_the_command_runs_the_smoke_entry_point_of_the_engine_version(repo):
    req = gpu_request.parse(
        write(repo / "runs" / "requests", f"{TODAY}-x", smoke_body(engine="sglang", version="1.0.0"))
    )
    assert gpu_run.command(req) == ["modal", "run", "bench/modal_correctness.py::smoke_sglang_1_0_0"]


@pytest.mark.parametrize("engine, version", sorted(matrix.ENGINE_IMAGES))
def test_the_smoke_entry_point_named_by_the_driver_exists_in_the_correctness_app(engine, version):
    mc = pytest.importorskip("modal_correctness")
    name = gpu_run.image_smoke_entrypoint(engine, version)
    assert name == "smoke_" + mc.entrypoint_name(engine, version)
    assert getattr(mc, name).app is mc.APPS[(engine, version)]


def test_the_driver_refuses_a_correctness_request_before_the_smoke_and_launches_nothing(repo):
    path = write(repo / "runs" / "requests", f"{TODAY}-c", correctness_body())
    runner = FakeRunner()
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert outcome.exit_code == 1
    assert "image_smoke" in outcome.reason
    assert runner.calls == []
    assert spend.read(repo / "results" / "SPEND.md") == []


def test_an_image_smoke_then_a_correctness_request_on_the_next_day(repo):
    requests = repo / "runs" / "requests"
    smoke = write(requests, f"{TODAY}-image-smoke-vllm-0.35.0", smoke_body())
    runner = FakeRunner()
    first = gpu_run.run_request(smoke, root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert first.outcome == "success", first.reason
    assert runner.calls == [
        {"argv": ["modal", "run", "bench/modal_correctness.py::smoke_vllm_0_35_0"], "timeout_s": 1800}
    ]
    saved = json.loads((repo / "results" / "runs" / f"{TODAY}-image-smoke-vllm-0.35.0.json").read_text())
    assert (saved["kind"], saved["engine"], saved["version"], saved["outcome"]) == (
        "image_smoke",
        "vllm",
        "0.35.0",
        "success",
    )
    rows = spend.read(repo / "results" / "SPEND.md")
    assert [(r.entry.request, r.entry.gpu) for r in rows] == [(f"{TODAY}-image-smoke-vllm-0.35.0", "none")]

    later = write(requests, f"{TOMORROW}-correctness-vllm-0.35.0", correctness_body())
    second = gpu_run.run_request(later, root=repo, today=TOMORROW, runner=runner, env=GOOD_ENV)
    assert second.outcome == "success", second.reason
    assert runner.calls[-1]["argv"][2] == "bench/modal_correctness.py::vllm_0_35_0"


def test_a_failed_image_smoke_keeps_the_correctness_request_waiting(repo):
    requests = repo / "runs" / "requests"
    smoke = write(requests, f"{TODAY}-image-smoke-vllm-0.35.0", smoke_body())
    first = gpu_run.run_request(smoke, root=repo, today=TODAY, runner=FakeRunner(returncode=1), env=GOOD_ENV)
    assert first.outcome == "failed"
    later = write(requests, f"{TOMORROW}-c", correctness_body())
    runner = FakeRunner()
    second = gpu_run.run_request(later, root=repo, today=TOMORROW, runner=runner, env=GOOD_ENV)
    assert second.exit_code == 1
    assert runner.calls == []


# The check that runs in the container


def test_the_engine_import_rule_accepts_success_and_errors_that_only_need_a_gpu():
    assert engine_server.import_result(0, "") == (True, "")
    ok, error = engine_server.import_result(1, "Traceback\nRuntimeError: Found no NVIDIA driver; CUDA unavailable\n")
    assert ok and "CUDA" in error
    assert engine_server.import_result(1, "Traceback\nModuleNotFoundError: No module named 'vllm'\n") == (
        False,
        "ModuleNotFoundError: No module named 'vllm'",
    )


@pytest.fixture
def image_copy(tmp_path):
    mc = pytest.importorskip("modal_correctness")
    copy = tmp_path / "inference-bench"
    for name in mc.IMAGE_FILES:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, copy / name)
    return copy


def _check(copy, engine="vllm", version="0.35.0", installed=None, import_code=(0, "")):
    mc = pytest.importorskip("modal_correctness")
    return mc.image_check(
        engine,
        version,
        root=copy,
        installed=lambda name: version if installed is None else installed,
        try_import=lambda name: import_code,
    )


def test_a_sound_image_passes_the_check(image_copy):
    report = _check(image_copy)
    assert report["ok"], report
    assert report["version_matches"] and report["engine_import"] and report["files_present"]
    assert report["bench_import"] and report["server_commands"]
    assert report["prompt_set"] == "bench/prompts/correctness_v1.jsonl"


def test_the_sglang_pin_checks_its_default_mode_only(image_copy):
    report = _check(image_copy, engine="sglang", version="0.5.2")
    assert report["ok"], report
    assert report["modes"] == ["default"]


def test_a_different_installed_version_fails_the_check(image_copy):
    report = _check(image_copy, installed="0.34.1")
    assert not report["ok"]
    assert not report["version_matches"]
    assert report["installed_version"] == "0.34.1"


def test_an_engine_that_does_not_import_fails_the_check(image_copy):
    report = _check(image_copy, import_code=(1, "ImportError: libfoo.so: cannot open shared object file"))
    assert not report["ok"]
    assert report["engine_import_error"].startswith("ImportError")


def test_a_missing_file_fails_the_check(image_copy):
    (image_copy / "bench" / "correctness_compare.py").unlink()
    report = _check(image_copy)
    assert not report["ok"]
    assert report["missing_files"] == ["bench/correctness_compare.py"]
    assert not report["bench_import"]


def test_a_changed_prompt_set_fails_the_check(image_copy):
    path = image_copy / "bench" / "prompts" / "correctness_v1.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    report = _check(image_copy)
    assert not report["ok"]
    assert not report["bench_import"]


def test_each_app_has_a_cpu_smoke_function_and_a_smoke_entry_point():
    mc = pytest.importorskip("modal_correctness")
    for (engine, version), app in mc.APPS.items():
        entry = mc.entrypoint_name(engine, version)
        assert getattr(mc, f"run_smoke_{entry}").app is app
        assert getattr(mc, f"smoke_{entry}").app is app


@pytest.mark.parametrize("engine, version", sorted(matrix.ENGINE_IMAGES))
def test_the_smoke_function_has_no_gpu_a_fixed_timeout_and_the_image_of_the_gpu_function(engine, version):
    mc = pytest.importorskip("modal_correctness")
    smoke = mc.smoke_function_options(engine, version)
    gpu = mc.gpu_function_options(engine, version)
    assert "gpu" not in smoke
    assert smoke["timeout"] == matrix.SMOKE_TIMEOUT_S
    assert gpu["gpu"] == matrix.GPU
    assert gpu["timeout"] == matrix.FUNCTION_TIMEOUT_S
    assert smoke["image"] is gpu["image"] is mc.IMAGES[(engine, version)]
