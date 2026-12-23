"""The `correctness` request kind (slice 22c): the request file, its cells and estimate in the
budget check (bench/gpu_request.py), and the Modal command the run driver builds for it
(bench/gpu_run.py). Modal is never called: the driver tests pass a fake runner.

A correctness request names one engine version and the modes to run, because bench/modal_correctness.py
has one app per engine version and one request is one `modal run` command.

Every number in this file is a test fixture or comes from bench/matrix.py. None is a measurement.
"""

import json
import sys
from decimal import ROUND_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gpu_request  # noqa: E402
import gpu_run  # noqa: E402
import matrix  # noqa: E402
import spend  # noqa: E402

TODAY = "2026-12-21"
GOOD_ENV = {"MODAL_TOKEN_ID": "ak-fixtureIdValue1234", "MODAL_TOKEN_SECRET": "as-fixtureSecretValue5678"}


def body(**fields):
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
    return {k: v for k, v in body().items() if k != key}


def write(directory: Path, name: str, content) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def smoked(records_dir: Path, engine="vllm", version="0.35.0") -> None:
    """A successful image smoke record, which a correctness request waits for (slice 22d)."""
    record = {"request": "2026-12-20-image-smoke", "kind": "image_smoke", "outcome": "success"}
    write(records_dir, f"2026-12-20-image-smoke-{engine}-{version}", {**record, "engine": engine, "version": version})


def cells_of(engine, version, modes):
    return [
        c
        for mode in modes
        for c in matrix.correctness_cells()
        if (c.engine, c.version, c.mode) == (engine, version, mode)
    ]


@pytest.fixture
def requests_dir(tmp_path):
    return tmp_path / "runs" / "requests"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "runs" / "requests").mkdir(parents=True)
    spend.create(tmp_path / "results" / "SPEND.md")
    smoked(tmp_path / "results" / "runs")
    return tmp_path


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, *, cwd, timeout_s):
        self.calls.append({"argv": list(argv), "timeout_s": timeout_s})
        return gpu_run.RunResult(returncode=0, seconds=1800.0, timed_out=False, output="pulled 8 files\n")


# The request file


def test_a_correctness_request_is_a_known_kind_on_one_l4():
    assert "correctness" in gpu_request.KINDS
    assert gpu_request.GPU_BY_KIND["correctness"] == "L4"


def test_a_correctness_request_selects_the_cells_of_its_engine_version_and_modes(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-correctness-vllm-0.35.0", body()))
    assert req.kind == "correctness"
    assert req.gpu == "L4"
    assert req.repeats == 1
    assert list(req.cells) == cells_of("vllm", "0.35.0", ["default", "deterministic"])
    assert len(req.cells) == 4


def test_the_order_of_the_modes_is_kept(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-c", body(modes=["deterministic", "default"])))
    assert [c.mode for c in req.cells] == ["deterministic", "deterministic", "default", "default"]


def test_sglang_on_the_pin_takes_default_mode_only(requests_dir):
    req = gpu_request.parse(
        write(requests_dir, f"{TODAY}-c", body(engine="sglang", version="0.5.2", modes=["default"]))
    )
    assert list(req.cells) == cells_of("sglang", "0.5.2", ["default"])


@pytest.mark.parametrize(
    "content, message",
    [
        (without("engine"), "engine"),
        (without("version"), "version"),
        (without("modes"), "modes"),
        (body(selection={"engines": ["vllm"]}), "selection"),
        (body(repeats=2), "repeats"),
        (body(engine="tgi"), "engine"),
        (body(engine=True), "engine"),
        (body(version="0.21.0"), "0.21.0"),
        (body(version=0.35), "version"),
        (body(version="1.0.0"), "1.0.0"),
        (body(modes=[]), "modes"),
        (body(modes="default"), "modes"),
        (body(modes=["default", "default"]), "twice"),
        (body(modes=["fast"]), "fast"),
        (body(modes=[True]), "mode"),
        (body(engine="sglang", version="0.5.2", modes=["default", "deterministic"]), "deterministic"),
    ],
)
def test_a_bad_correctness_request_is_refused_naming_the_field(requests_dir, content, message):
    with pytest.raises(gpu_request.RequestError, match=message):
        gpu_request.parse(write(requests_dir, f"{TODAY}-c", content))


# The estimate and the decision


def test_the_estimate_is_the_correctness_estimate_of_its_cells_at_the_ledger_rate(requests_dir, tmp_path):
    ledger = tmp_path / "SPEND.md"
    spend.create(ledger)
    smoked(tmp_path / "runs")
    decision = gpu_request.check(write(requests_dir, f"{TODAY}-c", body()), today=TODAY, ledger=ledger)
    seconds = Decimal(str(matrix.correctness_estimate(cells_of("vllm", "0.35.0", matrix.MODES))["total_seconds"]))
    assert decision.estimate_minutes == (seconds / 60).quantize(spend.MINUTES, rounding=ROUND_UP)
    assert decision.estimate_usd == (seconds * spend.usd_per_second("L4")).quantize(spend.MONEY, rounding=ROUND_UP)
    assert decision.go, decision.reasons


def test_a_time_limit_below_the_estimate_aborts(requests_dir, tmp_path):
    ledger = tmp_path / "SPEND.md"
    spend.create(ledger)
    decision = gpu_request.check(write(requests_dir, f"{TODAY}-c", body(limit_minutes=10)), today=TODAY, ledger=ledger)
    assert not decision.go
    assert any("does not fit" in r for r in decision.reasons)


@pytest.mark.parametrize("engine_version", sorted(matrix.ENGINE_IMAGES))
def test_every_engine_version_with_all_its_modes_fits_in_one_request(engine_version):
    cells = [c for c in matrix.correctness_cells() if (c.engine, c.version) == engine_version]
    minutes = matrix.correctness_estimate(cells)["total_seconds"] / 60
    assert minutes < gpu_request.MAX_LIMIT_MINUTES


# The driver command


def test_the_command_runs_the_entry_point_of_the_engine_version_with_confirm_and_the_modes(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-c", body(modes=["deterministic", "default"])))
    assert gpu_run.command(req) == [
        "modal",
        "run",
        "bench/modal_correctness.py::vllm_0_35_0",
        "--confirm",
        "--modes",
        "deterministic,default",
    ]


@pytest.mark.parametrize("engine, version", sorted(matrix.ENGINE_IMAGES))
def test_the_entry_point_named_by_the_driver_exists_in_the_correctness_app(engine, version):
    modal_correctness = pytest.importorskip("modal_correctness")
    name = gpu_run.correctness_entrypoint(engine, version)
    assert name == modal_correctness.entrypoint_name(engine, version)
    assert hasattr(modal_correctness, name)


def test_the_correctness_command_never_detaches_the_app(requests_dir):
    req = gpu_request.parse(write(requests_dir, f"{TODAY}-c", body()))
    assert not any(arg.startswith("--detach") or arg == "-d" for arg in gpu_run.command(req))


def test_a_correctness_request_runs_with_its_time_limit_and_gets_an_l4_ledger_row(repo):
    path = write(repo / "runs" / "requests", f"{TODAY}-correctness-vllm-0.35.0", body())
    runner = FakeRunner()
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert outcome.outcome == "success", outcome.reason
    assert runner.calls == [
        {
            "argv": [
                "modal",
                "run",
                "bench/modal_correctness.py::vllm_0_35_0",
                "--confirm",
                "--modes",
                "default,deterministic",
            ],
            "timeout_s": 45 * 60,
        }
    ]
    rows = spend.read(repo / "results" / "SPEND.md")
    assert [(r.entry.request, r.entry.gpu) for r in rows] == [(f"{TODAY}-correctness-vllm-0.35.0", "L4")]
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-correctness-vllm-0.35.0.json").read_text())
    assert record["kind"] == "correctness"


def test_a_cell_already_in_the_results_is_bad_input_and_never_launched(repo):
    (repo / "results" / "correctness" / "vllm-0.35.0-deterministic-seeded").mkdir(parents=True)
    path = write(repo / "runs" / "requests", f"{TODAY}-c", body())
    runner = FakeRunner()
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, runner=runner, env=GOOD_ENV)
    assert outcome.exit_code == 2
    assert "vllm-0.35.0-deterministic-seeded" in outcome.reason
    assert runner.calls == []
    assert spend.read(repo / "results" / "SPEND.md") == []


def test_a_cell_of_another_version_in_the_results_does_not_stop_the_request(repo):
    (repo / "results" / "correctness" / "vllm-0.20.2-default-greedy").mkdir(parents=True)
    path = write(repo / "runs" / "requests", f"{TODAY}-c", body())
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, runner=FakeRunner(), env=GOOD_ENV)
    assert outcome.outcome == "success", outcome.reason
