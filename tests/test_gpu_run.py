"""The GPU run driver (bench/gpu_run.py): which request a push added, the budget check before
launch, the Modal command per kind, the time limit, the ledger row whatever the outcome, and the
run record. Modal is never called here: every test passes a fake runner, or runs a short local
Python command through the real runner.

Every number in this file is a test fixture. None of them is a measurement.
"""

import ast
import json
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import gpu_request  # noqa: E402
import gpu_run  # noqa: E402
import matrix  # noqa: E402
import spend  # noqa: E402

TODAY = "2026-12-05"
SMOKE = {"kind": "smoke", "question": "Does the workflow reach Modal and write the ledger?", "limit_minutes": 20}
REPEATS = {
    "kind": "repeats",
    "question": "Does a repeated pass work end to end?",
    "limit_minutes": 45,
    "selection": {"engines": ["vllm"], "cache": ["on"], "concurrency": [1]},
    "repeats": 1,
}


class FakeRunner:
    """Stands in for Modal. Records each call and returns a scripted result."""

    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result or gpu_run.RunResult(returncode=0, seconds=300.0, timed_out=False, output="ok\n")
        self.error = error

    def __call__(self, argv, *, cwd, timeout_s):
        self.calls.append({"argv": list(argv), "cwd": Path(cwd), "timeout_s": timeout_s})
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def repo(tmp_path):
    """A scratch repository root with an empty ledger and a requests directory."""
    (tmp_path / "results").mkdir()
    (tmp_path / "runs" / "requests").mkdir(parents=True)
    spend.create(tmp_path / "results" / "SPEND.md")
    return tmp_path


def add_request(root: Path, name: str, body) -> Path:
    path = root / "runs" / "requests" / f"{name}.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


# Fixture values with the shape Modal uses (ids start with "ak-", secrets with "as-"). Not tokens.
GOOD_ENV = {"MODAL_TOKEN_ID": "ak-fixtureIdValue1234", "MODAL_TOKEN_SECRET": "as-fixtureSecretValue5678"}


def run(root, path, runner, today=TODAY, env=None):
    return gpu_run.run_request(path, root=root, today=today, runner=runner, env=GOOD_ENV if env is None else env)


# Which request the push added


def test_pick_request_returns_the_one_added_request_file():
    lines = "M\tbench/gpu_run.py\nA\truns/requests/2026-12-05-smoke.json\n"
    assert gpu_run.pick_request(lines) == "runs/requests/2026-12-05-smoke.json"


def test_pick_request_refuses_a_push_with_no_request_file():
    with pytest.raises(gpu_run.DriverError, match="no request file"):
        gpu_run.pick_request("M\tbench/gpu_run.py\n")


def test_pick_request_refuses_two_request_files_in_one_push():
    lines = "A\truns/requests/2026-12-05-a.json\nA\truns/requests/2026-12-05-b.json\n"
    with pytest.raises(gpu_run.DriverError, match="2 request files"):
        gpu_run.pick_request(lines)


@pytest.mark.parametrize("status", ["M", "D", "T"])
def test_pick_request_refuses_an_edited_or_deleted_request_file(status):
    with pytest.raises(gpu_run.DriverError, match="never edited or deleted"):
        gpu_run.pick_request(f"{status}\truns/requests/2026-12-04-smoke.json\n")


def test_pick_request_refuses_a_file_that_is_not_json_under_runs_requests():
    with pytest.raises(gpu_run.DriverError, match=r"\.json"):
        gpu_run.pick_request("A\truns/requests/notes.txt\n")


def test_pick_request_ignores_paths_that_only_look_alike():
    lines = "A\tother/runs/requests/2026-12-05-x.json\nA\truns/requests/2026-12-05-smoke.json\n"
    assert gpu_run.pick_request(lines) == "runs/requests/2026-12-05-smoke.json"


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def test_changed_files_reads_the_push_from_git(repo):
    git(repo, "init", "-q")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    before = git(repo, "rev-parse", "HEAD")
    add_request(repo, f"{TODAY}-smoke", SMOKE)
    git(repo, "add", "runs")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "request")
    after = git(repo, "rev-parse", "HEAD")
    lines = gpu_run.changed_files(repo, before, after)
    assert gpu_run.pick_request(lines) == f"runs/requests/{TODAY}-smoke.json"


def test_changed_files_refuses_a_push_with_no_base_commit(repo):
    with pytest.raises(gpu_run.DriverError, match="base commit"):
        gpu_run.changed_files(repo, "0" * 40, "abc123")


# The command per kind


def test_smoke_command_runs_the_smoke_entry_point():
    req = gpu_request.Request("2026-12-05-smoke", TODAY, "smoke", "q", 20, "none", (), 1)
    assert gpu_run.command(req) == ["modal", "run", "bench/modal_app.py::smoke"]


def test_no_command_ever_detaches_the_app():
    """A detached app keeps running after the client is stopped, past the time limit."""
    req = gpu_request.Request("2026-12-05-smoke", TODAY, "smoke", "q", 20, "none", (), 1)
    argv = gpu_run.command(req)
    assert "--detach" not in argv and "-d" not in argv


def repeats_request(selection, repeats=1):
    cells = gpu_request._selection(selection)
    return gpu_request.Request(f"{TODAY}-r01", TODAY, "repeats", "q", 45, "L4", cells, repeats)


def test_repeats_command_runs_the_repeats_entry_point_with_the_selection():
    req = repeats_request({"engines": ["vllm"], "cache": ["on"], "concurrency": [1]}, repeats=2)
    assert gpu_run.command(req, first_repeat=3) == [
        "modal",
        "run",
        "bench/modal_app.py::repeats",
        "--confirm",
        "--engines",
        "vllm",
        "--cache",
        "on",
        "--concurrency",
        "1",
        "--passes",
        "2",
        "--first",
        "3",
    ]


@pytest.mark.parametrize(
    "selection",
    [
        {},
        {"engines": ["vllm"]},
        {"engines": ["vllm", "sglang"], "cache": ["off"]},
        {"engines": ["sglang"], "concurrency": [8, 32]},
        {"cache": ["on"], "concurrency": [1]},
    ],
)
def test_the_repeats_command_selects_exactly_the_cells_of_the_request(selection):
    """The Modal app filters with matrix.select; the options must give back the request's cells."""
    req = repeats_request(selection)
    argv = gpu_run.command(req, first_repeat=1)
    opts = dict(zip(argv[4::2], argv[5::2], strict=False))
    cells = matrix.select(
        set(opts["--engines"].split(",")),
        set(opts["--cache"].split(",")),
        {int(c) for c in opts["--concurrency"].split(",")},
    )
    assert tuple(cells) == req.cells


def test_the_repeats_command_never_detaches_the_app():
    argv = gpu_run.command(repeats_request({}), first_repeat=1)
    assert "--detach" not in argv and "-d" not in argv


@pytest.mark.parametrize(
    ("dirs", "expected"),
    [([], 1), (["r01"], 2), (["r01", "r02"], 3), (["r01", "r03"], 4), (["r01", "notes", "r1", "x02"], 2)],
)
def test_next_repeat_is_one_above_the_highest_pass_on_disk(tmp_path, dirs, expected):
    for name in dirs:
        (tmp_path / "results" / "repeats" / name).mkdir(parents=True)
    assert gpu_run.next_repeat(tmp_path) == expected


def test_a_repeats_request_runs_with_the_next_free_pass_number(repo):
    (repo / "results" / "repeats" / "r01").mkdir(parents=True)
    path = add_request(repo, f"{TODAY}-r02", REPEATS)
    runner = FakeRunner()
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 0, outcome.reason
    argv = runner.calls[0]["argv"]
    assert argv[:3] == ["modal", "run", "bench/modal_app.py::repeats"]
    assert argv[argv.index("--first") + 1] == "2"
    assert runner.calls[0]["timeout_s"] == REPEATS["limit_minutes"] * 60
    rows = spend.read(repo / "results" / "SPEND.md")
    assert [r.entry.request for r in rows] == [f"{TODAY}-r02"]
    assert rows[0].entry.gpu == "L4"


def test_a_repeats_request_past_r99_is_bad_input_and_never_launched(repo):
    (repo / "results" / "repeats" / "r99").mkdir(parents=True)
    path = add_request(repo, f"{TODAY}-r100", REPEATS)
    runner = FakeRunner()
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 2
    assert runner.calls == []
    assert spend.read(repo / "results" / "SPEND.md") == []


# The Modal token check before the budget check (slice 13a, after the Dec 7 smoke run)

# Fixture values only. Each one is wrong in the way its id says.
BAD_TOKENS = {
    "id-missing": ({"MODAL_TOKEN_SECRET": GOOD_ENV["MODAL_TOKEN_SECRET"]}, "MODAL_TOKEN_ID is not set"),
    "secret-missing": ({"MODAL_TOKEN_ID": GOOD_ENV["MODAL_TOKEN_ID"]}, "MODAL_TOKEN_SECRET is not set"),
    "id-empty": ({**GOOD_ENV, "MODAL_TOKEN_ID": ""}, "MODAL_TOKEN_ID is empty"),
    "id-trailing-newline": ({**GOOD_ENV, "MODAL_TOKEN_ID": "ak-fixtureIdValue1234\n"}, "space or line break"),
    "secret-leading-space": ({**GOOD_ENV, "MODAL_TOKEN_SECRET": " as-fixtureSecret5678"}, "space or line break"),
    "id-space-inside": ({**GOOD_ENV, "MODAL_TOKEN_ID": "ak-fixture Id1234"}, "space or line break"),
    "id-wrong-prefix": ({**GOOD_ENV, "MODAL_TOKEN_ID": "fixture-id-value-1234"}, "does not start with ak-"),
    "id-prefix-only": ({**GOOD_ENV, "MODAL_TOKEN_ID": "ak-"}, "nothing after ak-"),
    "swapped": (
        {"MODAL_TOKEN_ID": GOOD_ENV["MODAL_TOKEN_SECRET"], "MODAL_TOKEN_SECRET": GOOD_ENV["MODAL_TOKEN_ID"]},
        "swapped",
    ),
}


def test_well_shaped_tokens_have_no_problems():
    assert gpu_run.token_problems(GOOD_ENV) == []


@pytest.mark.parametrize("case", sorted(BAD_TOKENS), ids=str)
def test_each_bad_token_shape_is_named(case):
    env, words = BAD_TOKENS[case]
    problems = gpu_run.token_problems(env)
    assert problems and any(words in p for p in problems), problems


@pytest.mark.parametrize("case", sorted(BAD_TOKENS), ids=str)
def test_a_problem_never_holds_the_token_value(case):
    env, _ = BAD_TOKENS[case]
    text = " ".join(gpu_run.token_problems(env))
    for value in env.values():
        body = value.strip()
        if len(body) > 3:
            assert body not in text
            assert body[3:] not in text


@pytest.mark.parametrize("case", ["id-missing", "id-trailing-newline", "swapped"])
def test_a_request_with_bad_tokens_is_refused_with_no_launch_and_no_ledger_row(repo, case):
    env, words = BAD_TOKENS[case]
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner()
    outcome = run(repo, path, runner, env=env)
    assert outcome.exit_code == 1
    assert outcome.outcome == "refused"
    assert words in outcome.reason
    assert runner.calls == []
    assert spend.read(repo / "results" / "SPEND.md") == []
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-smoke.json").read_text(encoding="utf-8"))
    assert record["outcome"] == "refused"
    assert record["argv"] is None
    assert any(words in r for r in record["reasons"])
    text = json.dumps(record)
    for value in env.values():
        assert value.strip()[3:] not in text


def test_the_token_check_comes_before_the_budget_check(repo):
    """A bad token and an over-cap limit: the token problem is what the record names."""
    path = add_request(repo, f"{TODAY}-smoke", {**SMOKE, "limit_minutes": 61})
    outcome = run(repo, path, FakeRunner(), env={})
    assert outcome.exit_code == 1
    assert "MODAL_TOKEN_ID is not set" in outcome.reason
    assert "above the cap" not in outcome.reason


def test_a_dry_run_skips_the_token_check_and_says_so(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, dry_run=True, env={})
    assert outcome.exit_code == 0, outcome.reason
    assert "token check skipped" in outcome.reason


def test_the_token_check_reads_the_process_environment_by_default(repo, monkeypatch):
    for name in gpu_run.SECRET_ENV:
        monkeypatch.delenv(name, raising=False)
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner()
    outcome = gpu_run.run_request(path, root=repo, today=TODAY, runner=runner)
    assert outcome.exit_code == 1
    assert runner.calls == []


# Budget check before launch


def test_a_request_the_budget_check_aborts_is_never_launched(repo):
    path = add_request(repo, f"{TODAY}-smoke", {**SMOKE, "limit_minutes": 61})
    runner = FakeRunner()
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 1
    assert runner.calls == []
    assert "above the cap" in outcome.reason
    assert spend.read(repo / "results" / "SPEND.md") == []


def test_a_request_dated_another_day_is_never_launched(repo):
    path = add_request(repo, "2026-12-04-smoke", SMOKE)
    runner = FakeRunner()
    assert run(repo, path, runner).exit_code == 1
    assert runner.calls == []


def test_a_damaged_ledger_stops_the_run_before_launch(repo):
    (repo / "results" / "SPEND.md").write_text("not a ledger\n", encoding="utf-8")
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner()
    assert run(repo, path, runner).exit_code == 1
    assert runner.calls == []


def test_a_request_file_that_does_not_parse_is_bad_input(repo):
    path = add_request(repo, f"{TODAY}-smoke", {**SMOKE, "kind": "train"})
    runner = FakeRunner()
    assert run(repo, path, runner).exit_code == 2
    assert runner.calls == []


# Running under the time limit, and the ledger row whatever the outcome


def test_success_is_charged_at_the_measured_time(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner(gpu_run.RunResult(returncode=0, seconds=300.0, timed_out=False, output="done\n"))
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 0
    assert runner.calls == [{"argv": ["modal", "run", "bench/modal_app.py::smoke"], "cwd": repo, "timeout_s": 1200}]
    rows = spend.read(repo / "results" / "SPEND.md")
    assert len(rows) == 1
    assert rows[0].entry.request == f"{TODAY}-smoke"
    assert rows[0].entry.outcome == "success"
    assert rows[0].entry.gpu == "none"
    assert rows[0].entry.measured_minutes == Decimal("5.00")
    assert rows[0].charged_minutes == Decimal("5.00")


def test_a_failed_run_is_charged_at_its_full_time_limit(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner(gpu_run.RunResult(returncode=1, seconds=90.0, timed_out=False, output="boom\n"))
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 3
    row = spend.read(repo / "results" / "SPEND.md")[0]
    assert row.entry.outcome == "failed"
    assert row.charged_minutes == Decimal("20.00")


def test_a_timed_out_run_is_charged_at_least_its_full_time_limit(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner(gpu_run.RunResult(returncode=None, seconds=1230.0, timed_out=True, output=""))
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 3
    row = spend.read(repo / "results" / "SPEND.md")[0]
    assert row.entry.outcome == "timeout"
    assert row.charged_minutes == Decimal("20.50")


def test_a_runner_that_raises_still_leaves_a_ledger_row_at_the_full_limit(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    runner = FakeRunner(error=OSError("modal: command not found"))
    outcome = run(repo, path, runner)
    assert outcome.exit_code == 3
    row = spend.read(repo / "results" / "SPEND.md")[0]
    assert row.entry.outcome == "unknown"
    assert row.entry.measured_minutes is None
    assert row.charged_minutes == Decimal("20.00")


def test_the_same_request_cannot_run_twice(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    run(repo, path, FakeRunner())
    runner = FakeRunner()
    assert run(repo, path, runner).exit_code == 1
    assert runner.calls == []
    assert len(spend.read(repo / "results" / "SPEND.md")) == 1
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-smoke.json").read_text(encoding="utf-8"))
    assert record["outcome"] == "success"


# The run record the next day's cloud run reads


def test_every_outcome_writes_a_run_record(repo):
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    run(repo, path, FakeRunner(gpu_run.RunResult(returncode=1, seconds=90.0, timed_out=False, output="boom\n")))
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-smoke.json").read_text(encoding="utf-8"))
    assert record["request"] == f"{TODAY}-smoke"
    assert record["outcome"] == "failed"
    assert record["argv"] == ["modal", "run", "bench/modal_app.py::smoke"]
    assert record["returncode"] == 1
    assert record["charged_usd"] == str(spend.read(repo / "results" / "SPEND.md")[0].cost)
    assert record["output_tail"] == ["boom"]


def test_a_refused_request_writes_a_record_and_no_ledger_row(repo):
    path = add_request(repo, f"{TODAY}-smoke", {**SMOKE, "limit_minutes": 61})
    run(repo, path, FakeRunner())
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-smoke.json").read_text(encoding="utf-8"))
    assert record["outcome"] == "refused"
    assert record["argv"] is None
    assert any("above the cap" in r for r in record["reasons"])


def test_the_output_tail_never_holds_a_modal_token(repo, monkeypatch):
    monkeypatch.setenv("MODAL_TOKEN_ID", GOOD_ENV["MODAL_TOKEN_ID"])
    monkeypatch.setenv("MODAL_TOKEN_SECRET", GOOD_ENV["MODAL_TOKEN_SECRET"])
    noisy = (
        f"id {GOOD_ENV['MODAL_TOKEN_ID']}\nsecret {GOOD_ENV['MODAL_TOKEN_SECRET']}\n"
        "shape ak-abcdefgh12345678 as-zyxwvuts98765432\n"
    )
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    run(repo, path, FakeRunner(gpu_run.RunResult(returncode=0, seconds=60.0, timed_out=False, output=noisy)))
    text = (repo / "results" / "runs" / f"{TODAY}-smoke.json").read_text(encoding="utf-8")
    for secret in ("fixtureIdValue1234", "fixtureSecretValue5678", "ak-abcdefgh", "as-zyxwvuts"):
        assert secret not in text


def test_the_output_tail_keeps_only_the_last_lines(repo):
    output = "".join(f"line {i}\n" for i in range(500))
    path = add_request(repo, f"{TODAY}-smoke", SMOKE)
    run(repo, path, FakeRunner(gpu_run.RunResult(returncode=0, seconds=60.0, timed_out=False, output=output)))
    record = json.loads((repo / "results" / "runs" / f"{TODAY}-smoke.json").read_text(encoding="utf-8"))
    assert len(record["output_tail"]) == gpu_run.TAIL_LINES
    assert record["output_tail"][-1] == "line 499"


# The real runner, on a short local command only


def test_real_runner_returns_the_exit_code_and_the_output(tmp_path):
    result = gpu_run.real_runner([sys.executable, "-c", "print('hello')"], cwd=tmp_path, timeout_s=30)
    assert result.returncode == 0
    assert not result.timed_out
    assert result.output.strip() == "hello"


def test_real_runner_stops_a_command_at_its_time_limit(tmp_path):
    started = time.monotonic()
    result = gpu_run.real_runner([sys.executable, "-c", "import time; time.sleep(60)"], cwd=tmp_path, timeout_s=1)
    assert result.timed_out
    assert time.monotonic() - started < 30


# Fixed Modal timeouts that match the request cap


def _function_timeouts():
    tree = ast.parse((ROOT / "bench" / "modal_app.py").read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and ast.unparse(dec.func).endswith(".function"):
                    kw = {k.arg: k.value for k in dec.keywords}
                    found[node.name] = ast.unparse(kw["timeout"]) if "timeout" in kw else None
    return found


def test_every_modal_function_has_a_named_timeout_from_matrix():
    timeouts = _function_timeouts()
    assert timeouts, "no Modal functions found"
    for name, value in timeouts.items():
        assert value in {"FUNCTION_TIMEOUT_S", "SMOKE_TIMEOUT_S"}, f"{name} has timeout {value}"


def test_modal_timeouts_do_not_exceed_the_request_cap():
    assert gpu_request.MAX_LIMIT_MINUTES == matrix.MAX_RUN_MINUTES
    assert matrix.FUNCTION_TIMEOUT_S <= matrix.MAX_RUN_MINUTES * 60
    assert matrix.SMOKE_TIMEOUT_S <= matrix.MAX_RUN_MINUTES * 60


# The command line, in dry-run mode only


def test_cli_dry_run_prints_the_decision_and_launches_nothing(repo):
    git(repo, "init", "-q")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    before = git(repo, "rev-parse", "HEAD")
    today = gpu_request.utc_today()
    add_request(repo, f"{today}-smoke", SMOKE)
    git(repo, "add", "runs")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "request")
    after = git(repo, "rev-parse", "HEAD")
    done = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "gpu_run.py"), "--root", str(repo)]
        + ["--before", before, "--after", after, "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "decision: go" in done.stdout
    assert "modal run bench/modal_app.py::smoke" in done.stdout
    assert spend.read(repo / "results" / "SPEND.md") == []
    assert not (repo / "results" / "runs").exists()
