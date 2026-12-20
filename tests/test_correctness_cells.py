"""Engine modes, engine versions and the correctness cells (plan slice 20). Pure functions only.

Nothing here reaches Modal, an engine or the network.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness  # noqa: E402
import correctness_client  # noqa: E402
import engine_server  # noqa: E402
import matrix  # noqa: E402

VLLM_PIN, VLLM_NOW = "0.20.2", "0.35.0"
SGLANG_PIN, SGLANG_NOW = "0.5.2", "1.0.0"


# Versions and images


def test_the_pins_are_unchanged_and_the_current_releases_are_dated():
    assert matrix.ENGINE_PINS == {"vllm": VLLM_PIN, "sglang": SGLANG_PIN}
    assert matrix.CURRENT_RELEASES == {"vllm": VLLM_NOW, "sglang": SGLANG_NOW}
    assert matrix.CURRENT_RELEASES_READ == "2026-12-17"


def test_the_pin_images_install_what_they_installed_before():
    """The 21 old cells came from these packages. Repeats are only comparable if they stay."""
    hub = "huggingface_hub[hf_transfer]==0.36.0"
    assert matrix.engine_image("vllm", VLLM_PIN) == matrix.EngineImage(("vllm==0.20.2", hub), None)
    assert matrix.engine_image("sglang", SGLANG_PIN) == matrix.EngineImage(
        ("sglang[all]==0.5.2", hub), "nvidia/cuda:12.8.1-devel-ubuntu22.04"
    )


def test_the_current_images_name_the_release_and_leave_its_hub_client_alone():
    """Both releases need huggingface_hub 1.31 or newer, so the old 0.36.0 pin cannot be used."""
    vllm = matrix.engine_image("vllm", VLLM_NOW)
    sglang = matrix.engine_image("sglang", SGLANG_NOW)
    assert vllm == matrix.EngineImage(("vllm==0.35.0",), None)
    assert sglang.packages == ("sglang==1.0.0",)
    assert sglang.cuda_base.startswith("nvidia/cuda:13.")  # torch 2.14.1 is built for CUDA 13
    assert "-devel-" in sglang.cuda_base


@pytest.mark.parametrize(("engine", "version"), [("vllm", "0.34.0"), ("sglang", "0.5.23"), ("tgi", "1.0.0")])
def test_a_version_nobody_checked_has_no_image(engine, version):
    with pytest.raises(ValueError, match=version):
        matrix.engine_image(engine, version)


# Modes


def test_default_mode_adds_nothing():
    for engine in ("vllm", "sglang"):
        assert matrix.mode_flags(engine, "default") == []
        assert matrix.mode_env(engine, "default") == {}


def test_vllm_deterministic_mode_is_an_environment_variable():
    assert matrix.mode_env("vllm", "deterministic") == {"VLLM_BATCH_INVARIANT": "1"}
    assert matrix.mode_flags("vllm", "deterministic") == []


def test_sglang_deterministic_mode_is_a_flag_with_a_named_attention_backend():
    assert matrix.mode_env("sglang", "deterministic") == {}
    assert matrix.mode_flags("sglang", "deterministic") == [
        "--enable-deterministic-inference",
        "--attention-backend",
        "fa3",
    ]


@pytest.mark.parametrize(("engine", "mode"), [("vllm", "exact"), ("tgi", "default"), ("sglang", "")])
def test_unknown_engines_and_modes_are_refused(engine, mode):
    with pytest.raises(ValueError):
        matrix.mode_flags(engine, mode)
    with pytest.raises(ValueError):
        matrix.mode_env(engine, mode)


def test_the_server_command_of_the_performance_cells_did_not_change():
    for engine, off in (("vllm", "--no-enable-prefix-caching"), ("sglang", "--disable-radix-cache")):
        on = engine_server.server_command(engine, prefix_caching=True)
        assert engine_server.server_command(engine, prefix_caching=True, mode="default") == on
        assert engine_server.server_command(engine, prefix_caching=False) == [*on, off]
        assert "--enable-deterministic-inference" not in on


def test_the_server_command_adds_the_mode_flags():
    plain = engine_server.server_command("sglang", prefix_caching=False)
    command = engine_server.server_command("sglang", prefix_caching=False, mode="deterministic")
    assert command == plain + matrix.mode_flags("sglang", "deterministic")
    assert engine_server.server_command("vllm", False, "deterministic") == engine_server.server_command("vllm", False)
    with pytest.raises(ValueError):
        engine_server.server_command("vllm", False, "exact")


# Cells


def test_the_cells_cover_each_mode_on_the_versions_that_have_it():
    cells = matrix.correctness_cells()
    servers = {(c.engine, c.version, c.mode) for c in cells}
    assert servers == {
        ("vllm", VLLM_PIN, "default"),
        ("vllm", VLLM_PIN, "deterministic"),
        ("vllm", VLLM_NOW, "default"),
        ("vllm", VLLM_NOW, "deterministic"),
        ("sglang", SGLANG_PIN, "default"),
        ("sglang", SGLANG_NOW, "default"),
        ("sglang", SGLANG_NOW, "deterministic"),
    }
    assert len(cells) == len(set(cells)) == 14
    for server in servers:
        assert {c.profile for c in cells if (c.engine, c.version, c.mode) == server} == {"greedy", "seeded"}


def test_the_sglang_pin_has_no_deterministic_cell():
    with pytest.raises(ValueError, match="0.5.2"):
        matrix.CorrectnessCell("sglang", SGLANG_PIN, "deterministic", "greedy")


@pytest.mark.parametrize(
    "bad",
    [
        ("tgi", "1.0.0", "default", "greedy"),
        ("vllm", "0.34.0", "default", "greedy"),
        ("vllm", VLLM_PIN, "exact", "greedy"),
        ("vllm", VLLM_PIN, "default", "custom"),
    ],
)
def test_bad_cells_are_refused(bad):
    with pytest.raises(ValueError):
        matrix.CorrectnessCell(*bad)


def test_cell_names_are_unique_and_safe_as_file_names():
    names = [c.name for c in matrix.correctness_cells()]
    assert "vllm-0.35.0-deterministic-seeded" in names
    assert len(set(names)) == len(names)
    assert all(set(n) <= set("abcdefghijklmnopqrstuvwxyz0123456789.-") for n in names)


def test_only_the_seeded_cell_on_the_sglang_pin_is_report_only():
    """The cells use the engine record the client judges: SGLang before 1.0.0 drops the seed."""
    report_only = []
    for cell in matrix.correctness_cells():
        settings = correctness_client.Settings.for_profile(cell.profile, "m", matrix.CORRECTNESS_MAX_TOKENS)
        if correctness_client.expectation(settings, cell.engine_record())["mismatch"] == "report":
            report_only.append(cell.name)
    assert report_only == ["sglang-0.5.2-default-seeded"]


# The estimate. matrix.py is copied into the Modal images alone, so it repeats what it needs to
# know about the client. These tests hold the two together.


def test_the_matrix_profiles_are_the_client_profiles():
    assert set(matrix.CORRECTNESS_PROFILES) == set(correctness_client.PROFILES)


def test_the_estimated_passes_are_the_passes_the_client_sends():
    prompts = correctness.load_prompt_set("correctness_v1")
    assert len(prompts) == matrix.CORRECTNESS_PROMPTS
    planned = correctness_client.CONDITIONS + correctness_client.NEIGHBOUR_CONDITIONS
    sent = tuple(
        (c.batch_size * c.in_flight, len(correctness_client.condition_items(prompts, c)), c.background) for c in planned
    )
    assert matrix.CORRECTNESS_CONDITIONS == sent


def test_both_profiles_share_the_engine_starts():
    cells = matrix.correctness_cells()
    one = [c for c in cells if c.name == "vllm-0.35.0-default-greedy"]
    both = [c for c in cells if c.name.startswith("vllm-0.35.0-default-")]
    a, b = matrix.correctness_estimate(one), matrix.correctness_estimate(both)
    assert a["startup_seconds"] == b["startup_seconds"] == 2 * matrix.ENGINE_START_SECONDS
    assert b["bench_seconds"] == pytest.approx(2 * a["bench_seconds"])


def test_deterministic_cells_are_assumed_slower():
    slow, fast = (
        matrix.correctness_estimate([matrix.CorrectnessCell("vllm", VLLM_NOW, mode, "greedy")])
        for mode in ("deterministic", "default")
    )
    assert slow["bench_seconds"] == pytest.approx(matrix.DETERMINISTIC_SLOWDOWN * fast["bench_seconds"])
    assert slow["startup_seconds"] == fast["startup_seconds"]


def test_the_estimate_is_priced_like_the_performance_matrix():
    est = matrix.correctness_estimate(matrix.correctness_cells())
    old = matrix.estimate(matrix.matrix())
    assert set(est) == set(old)
    assert est["total_usd"] / est["total_seconds"] == pytest.approx(old["total_usd"] / old["total_seconds"])
    assert est["total_usd"] < 5


def test_the_three_planned_requests_each_fit_under_the_cap():
    """vLLM needs one request per version: both versions together do not fit in 60 minutes."""
    cells = matrix.correctness_cells()
    vllm = [c for c in cells if c.engine == "vllm"]
    sglang = [c for c in cells if c.engine == "sglang"]
    cap = matrix.MAX_RUN_MINUTES * 60
    assert matrix.correctness_estimate(vllm)["total_seconds"] > cap
    for version in (VLLM_PIN, VLLM_NOW):
        assert matrix.correctness_estimate([c for c in vllm if c.version == version])["total_seconds"] < cap
    assert matrix.correctness_estimate(sglang)["total_seconds"] < cap


def test_an_empty_selection_has_no_estimate():
    with pytest.raises(ValueError):
        matrix.correctness_estimate([])


def test_cli_lists_the_correctness_cells_and_spends_nothing():
    script = [sys.executable, str(ROOT / "bench" / "matrix.py"), "--correctness"]
    text = subprocess.run(script, capture_output=True, text=True, check=True).stdout
    assert "vllm-0.20.2-deterministic-greedy" in text
    assert "Times are estimates" in text
    data = json.loads(subprocess.run([*script, "--json"], capture_output=True, text=True, check=True).stdout)
    assert len(data["cells"]) == 14
    assert data["estimate"]["total_usd"] == pytest.approx(
        matrix.correctness_estimate(matrix.correctness_cells())["total_usd"]
    )
