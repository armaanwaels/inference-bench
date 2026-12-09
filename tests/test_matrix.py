import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import matrix  # noqa: E402


def test_matrix_shape():
    cells = matrix.matrix()
    assert len(cells) == 21  # 2 engines x 3 concurrencies x 3 buckets, plus 3 prefix-cache-off cells
    assert {c.engine for c in cells} == {"vllm", "sglang"}
    off = [c for c in cells if not c.prefix_caching]
    assert len(off) == 3
    assert all(c.engine == "vllm" and c.concurrency == 32 for c in off)


def test_engine_starts_counts_distinct_configurations():
    assert matrix.engine_starts(matrix.matrix()) == 3


def test_estimate_stays_inside_the_budget():
    est = matrix.estimate(matrix.matrix())
    assert est["total_seconds"] / 60 < 30
    assert est["total_usd"] < 20
    assert est["total_usd"] == est["gpu_usd"] + est["cpu_and_memory_usd"]


def test_loadgen_argv_uses_the_equals_form_for_booleans():
    # "-prefix-caching false" would leave the flag true and overwrite the cached run's files.
    import modal_app

    argv = modal_app._loadgen_argv(
        "vllm", {"bucket": "short", "concurrency": 32, "requests": 64}, False, "abc1234", "/tmp", 4
    )
    assert "-prefix-caching=false" in argv
    assert "false" not in [a for a in argv if not a.startswith("-prefix-caching")]


# Repeats (plan slice 13b)


def test_one_pass_is_the_default_estimate():
    cells = matrix.matrix()
    assert matrix.estimate(cells, repeats=1) == matrix.estimate(cells)


def test_the_estimate_scales_with_the_number_of_passes():
    """Each pass starts its engines again, so every field, startup included, scales with passes."""
    cells = matrix.matrix()
    one = matrix.estimate(cells)
    three = matrix.estimate(cells, repeats=3)
    for key, value in one.items():
        assert three[key] == pytest.approx(3 * value), key


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_the_number_of_passes_must_be_a_whole_number_above_zero(bad):
    with pytest.raises(ValueError):
        matrix.estimate(matrix.matrix(), repeats=bad)


@pytest.mark.parametrize(("index", "name"), [(1, "r01"), (9, "r09"), (10, "r10"), (99, "r99")])
def test_repeat_names_have_two_digits(index, name):
    assert matrix.repeat_name(index) == name


@pytest.mark.parametrize("bad", [0, -1, 100, True])
def test_repeat_names_outside_r01_to_r99_are_refused(bad):
    with pytest.raises(ValueError):
        matrix.repeat_name(bad)


def test_select_with_everything_is_the_whole_matrix():
    assert matrix.select({"vllm", "sglang"}, {"on", "off"}, set()) == matrix.matrix()


def test_select_filters_by_engine_cache_and_concurrency():
    cells = matrix.select({"vllm"}, {"off"}, {32})
    assert len(cells) == 3
    assert all(c.engine == "vllm" and not c.prefix_caching and c.concurrency == 32 for c in cells)
    assert matrix.select({"sglang"}, {"off"}, set()) == []


def test_cli_prints_the_number_of_passes():
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "bench" / "matrix.py"), "--repeats", "2"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "2 passes" in done.stdout
