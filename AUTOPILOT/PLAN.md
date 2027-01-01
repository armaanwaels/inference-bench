# Inference gate: plan

Written Nov 26, 2026 by the first autopilot run, from commit 82ce8d4 on `main`.
Revised once, later on Nov 26, 2026, after Armaan added automated GPU runs to the task. The
revision is described in "What changed in the Nov 26 revision" at the end of this file.
Smaller edits made by later slices are listed in "Edits after the Nov 26 revision", also at the
end.

One slice per daily run. Slice 1 was done on Nov 26, 2026. Slice 13 was split in two on Dec 8
(13a and 13b), slice 18 on Dec 14 (18a and 18b), slice 22 on Dec 19 (22a and 22b), and slice 22b
on Dec 20 (22b and 22c), and slice 22c on Dec 21 (22c and 22d). No run happened on Dec 22, so slice
22d was done on Dec 23. Slice 23 was split on Dec 24 (23a and 23b). Slice 27 was split on Dec 29 (27a and
27b), and slice 28 on Dec 31 (28a and 28b, where 28b waits for result files and shares a day with
slice 33). From slice 28 on, slice N lands on Nov 26 plus N + 7 days, so slice 37 lands on Jan 9,
2027. Slice 38 was added on Dec 28 and waits for the last GPU request: Jan 16, 2027, inside the allowed window (not before Dec 16, 2026, not after
Jan 25, 2027). Every lost day moves the end date by one day.

## Where the repository stood on Nov 26, 2026

- A Go load generator (`cmd/loadgen`, `internal/`) drives one cell: one engine, one concurrency,
  one prompt bucket. It records TTFT, latency and token counts per request. It does not keep the
  generated text.
- `bench/matrix.py` defines 21 cells. `bench/modal_app.py` runs them on one L4 on Modal.
  `bench/report.py` writes `results/summary.md` and one chart.
- `results/` holds one summary file per cell, so one run per cell. The per-request `.jsonl`
  files were never committed (`.gitignore` excludes `results/*.jsonl`).
- Pinned engines: vllm 0.20.2 and sglang 0.5.2.
- Tests: 18 Go tests and 9 Python tests. CI runs `go vet`, `gofmt`, `go test`, `ruff` and `pytest`
  on every push to any branch.

## Goal

Turn the benchmark into a correctness and performance gate:

1. Repeated runs per cell with bootstrap confidence intervals.
2. A correctness suite: same prompts and sampling settings across batch sizes and concurrency
   levels, output token streams hashed and compared, including each engine's deterministic or
   batch-invariant mode.
3. A release-gate command that exits non-zero on a correctness failure or on a latency or
   throughput regression beyond a stated threshold.
4. A scripted mock inference server, so every test runs on CPU with no GPU and no network.
5. A shortlist of open upstream issues in vLLM and SGLang that this work could help with.

## Design choices made in this plan

- **All new code is Python in `bench/`, standard library only.** The gate is analysis and
  orchestration, which is where `report.py` and `matrix.py` already live. No new dependency means
  `uv.lock` does not change.
- **The Go load generator is not changed.** It stays the timing client. Repeated runs are done by
  calling it several times with a different `-out` directory, which needs no Go change.
  There is also a practical reason, see "Go in the cloud run" below.
- **The correctness client is separate from the timing client.** Hashing output in the timing path
  would add client work to the thing being timed. The correctness client is a small Python program
  that runs next to the engine, the same way the load generator does.
- **The mock server is the test double for both clients.** It speaks the same `/v1/completions`
  wire format the Go client parses, and it can be scripted to be slow, to fail, or to give
  batch-dependent output, so each gate verdict can be produced on CPU.
- **GPU steps run through one GitHub Actions workflow, started by a request file.** See "GPU runs"
  below. The autopilot never holds a token. It writes a request file, the workflow runs it on
  Modal and commits the result files, and the next day's run reads the outcome.
- **Order: mock, GPU workflow, first repeated run, correctness, intervals, gate.** The workflow
  comes right after the mock so that real result files arrive while the analysis code is being
  written. The first repeated run comes before the correctness suite because it needs almost no
  new code. The correctness suite still comes before the interval code, because upstream
  reproduction steps (due by Dec 17) are written as commands of the correctness suite.
- **New result files go in new directories** (`results/repeats/`, `results/correctness/`,
  `results/candidate/`). The existing 21 single-run files and their table stay as they are,
  labelled "one run per cell".

## GPU runs

This section is the contract for every slice that touches the workflow. The cloud run itself has
no GPU and no tokens, and that does not change.

**How a run starts.** The autopilot commits one new file `runs/requests/<date>-<name>.json` to
`autopilot`. The workflow `.github/workflows/gpu-run.yml` has exactly one trigger: a push to the
branch `autopilot` that changes a file under `runs/requests/`. It has no schedule, no manual
trigger, no `pull_request` and no `pull_request_target` trigger. One request file is one run. A
request file is never edited after it is pushed; a second try is a new file on a later day.

**What the workflow may use.** Only `actions/checkout`, `actions/setup-python` and
`actions/setup-go`. Python packages are installed with `pip`. The Modal token reaches the one step
that calls Modal through the repository secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, as
environment variables of that step only. No step prints the environment, turns on shell tracing,
or echoes a secret. The autopilot never sees, types or asks for a token.

**Hard limits on time.** Every Modal function the workflow calls has a fixed `timeout`. The
workflow job has `timeout-minutes`. A request names its own limit, and the run driver refuses a
request whose limit is above 60 GPU minutes.

**Budget.** Total spend for this project stays under 100 US dollars. Before anything is launched
the run driver:

1. Estimates the cost of the request from the price Modal lists. The prices live in
   `bench/matrix.py` with the date they were read. On Nov 26, 2026 the page
   https://modal.com/pricing listed L4 at 0.000222 dollars per second, CPU at 0.0000131 dollars
   per core per second and memory at 0.00000222 dollars per GiB per second. These match the
   constants in `matrix.py`, which were read on Sep 22, 2026.
2. Works out the worst case: the request's time limit priced at the same rates. One L4 container
   as configured (4 cores, 32 GiB) is about 1.24 dollars an hour at those prices, so a request at
   the 60 minute cap cannot cost more than about 1.24 dollars.
3. Reads the running total from `results/SPEND.md`.
4. Aborts if the estimate plus the running total would pass 100 dollars. This plan is stricter
   than the task asks: it also aborts if the worst case plus the running total would pass 100.

After the run the workflow appends one row to `results/SPEND.md`: the request, the measured GPU
minutes, and the cost at the listed prices. The cost counts the GPU and the CPU and memory of the
same container. A run that failed, or whose time could not be measured, is charged at its full
time limit. If a workflow run ends without a row (for example the job was cancelled), the next
day's cloud run adds the row at the full time limit. The ledger is measured time multiplied by
listed prices. The real invoice is on Modal's side, and Armaan can compare the two at any time.

**One request per day.** At most one request file per calendar day (UTC). The run driver refuses
a request when another request has the same date, and when the date in the file name is not the
day of the push.

**Smallest run first.** The first request is a smoke check with no GPU. The first GPU request is
one pass of the existing matrix. Larger requests come only after a smaller one was read and found
sound.

**A request is pushed only when things are green.** The Python tests passed in the cloud run for
that commit, and the Actions result of the previous push was green.

**Planned requests.** Estimates come from `bench/matrix.py` (`estimate`), not from measurements.
The 21 cells of one pass are estimated at 26.3 GPU minutes and 0.55 dollars.

| Request | Pushed with slice | What it answers | Estimate |
|---|---|---|---|
| smoke | 12 | Does the workflow build, reach Modal, commit files and write the ledger | no GPU, about a cent of CPU |
| repeats r01 | 13b | Does a repeated pass work end to end, and how far does a second pass move | 0.55 dollars |
| repeats r02, r03, r04, r05 | 14, 16, 17, 18b | More passes for the intervals, one pass per request | 0.55 dollars each |
| image smoke, vLLM 0.35.0 | 22d or later | Does the vLLM 0.35.0 correctness image build, hold that version and import on CPU | no GPU, 30 minute limit, at most 0.22 dollars |
| correctness, vLLM 0.35.0 | day after its image smoke succeeds | Does output change with batch size, in default and batch-invariant mode, on the current release | 36 GPU minutes, 0.75 dollars |
| image smoke, vLLM 0.20.2 | day after | The same check for the pin's correctness image | no GPU, at most 0.22 dollars |
| correctness, vLLM 0.20.2 | day after its image smoke succeeds | The same on the pin (both versions in one request would pass the 60 minute cap) | 36 GPU minutes, 0.75 dollars |
| image smoke, SGLang 1.0.0 | 23 or later | The same check for SGLang 1.0.0 | no GPU, at most 0.22 dollars |
| correctness, SGLang 1.0.0 | day after its image smoke succeeds | The same for SGLang in default and deterministic mode on the current release | 36 GPU minutes, 0.75 dollars |
| image smoke, SGLang 0.5.2 | day after | The same check for the SGLang pin's correctness image | no GPU, at most 0.22 dollars |
| correctness, SGLang 0.5.2 | day after its image smoke succeeds | Default mode on the pin (one request is one engine version, see the Dec 21 edit) | 12 GPU minutes, 0.25 dollars |
| vLLM 40896, cold and warm | 27b | Does a cold request differ from its warm repeat on an L4, with the cache on, off, and on in batch invariant mode | 19 GPU minutes, 0.39 dollars |
| candidate c01 to c03 | Jan 5, 6, 7 | The 12 vLLM cells on vLLM 0.35.0, one pass per request, for the gate (kind `candidate`, slice 29) | 15.2 GPU minutes, 0.32 dollars a pass |

**Order of the 17 requests, set on Dec 28, 2026, when the first smoke request succeeded.** One a
day. This order replaces the "pushed with slice" column above and the request named in a slice
title. A request that fails or is not sound is fixed first, and everything after it moves. Every date
from Dec 31 on moved one day later on Dec 31, because the Dec 30 image smoke was refused (it started
after midnight UTC) and was pushed again.

| Date | Request |
|---|---|
| Dec 29 | repeats r01 |
| Dec 30 | image smoke, vLLM 0.35.0 (refused, nothing launched) |
| Dec 31 | image smoke, vLLM 0.35.0, again (succeeded) |
| Jan 1 | correctness, vLLM 0.35.0 |
| Jan 2 | vLLM 40896, cold and warm (kind `cold_warm`, written in slice 27b) |
| Jan 3, 4 | repeats r02, r03 |
| Jan 5, 6, 7 | candidate c01, c02, c03: vLLM 0.35.0 (kind `candidate`, written in slice 29) |
| Jan 8, 9 | repeats r04, r05 |
| Jan 10, 11 | image smoke, then correctness, vLLM 0.20.2 |
| Jan 12, 13 | image smoke, then correctness, SGLang 1.0.0 |
| Jan 14, 15 | image smoke, then correctness, SGLang 0.5.2 |

Three baseline passes, three candidate passes and one correctness result are in by slice 36 (Jan 8),
which is the least the gate needs. Slice 38 repeats the reports with everything.

One pass per request keeps every request well under the 60 minute cap. If a correctness request
cannot hold two engine versions under the cap, it is split in two, on two days, and the current
release goes first. Planned total: under 10 dollars. A reproduction of an upstream issue may add one or two small
requests. Nothing in this plan needs more than 25 dollars, so the 100 dollar limit is far away,
and the checks above hold it even if a plan is wrong.

## Facts checked on Nov 26, 2026 (to be confirmed against the pinned versions in slice 2)

- vLLM documents a batch-invariant mode enabled with the environment variable
  `VLLM_BATCH_INVARIANT=1`. The page marks it beta, lists Qwen/Qwen2.5-7B-Instruct among tested
  models, requires NVIDIA compute capability 8.0 or higher, and points to tracking issue 27433.
  Source: https://docs.vllm.ai/en/stable/features/batch_invariance/ (the "stable" page, which may
  be newer than the pinned 0.20.2).
- SGLang documents deterministic inference enabled with the server flag
  `--enable-deterministic-inference`, supported with the flashinfer, fa3 and triton attention
  backends. The page says radix cache is not supported with flashinfer in this mode, and points to
  roadmap issue 10278 and a test module `sglang.test.test_deterministic`.
  Source: https://docs.sglang.io/docs/advanced_features/deterministic_inference.md
- Not yet checked on Nov 26: whether sglang 0.5.2 (the pin) already has that flag, and what the
  vLLM 0.20.2 page says. Slice 2 checked both, see the next section.

## Facts confirmed on Nov 27, 2026 (slice 2)

Checked against the release files on PyPI. The details and the sources are in `UPSTREAM.md`,
section "Engine versions and their deterministic modes".

- **sglang 0.5.2 has no deterministic mode.** The flag `--enable-deterministic-inference` first
  appears in the final release 0.5.3 (Oct 6, 2025). The pin was released Sep 11, 2025. The newest
  release on Nov 27, 2026 is 0.5.23.
- **vllm 0.20.2 has `VLLM_BATCH_INVARIANT`.** Its own docs page asks for compute capability 9.0 or
  higher. The L4 is 8.9. The 0.20.2 code has a path for 8.x cards, and the current docs (0.34.0)
  say 8.0 or higher. Whether the mode holds on an L4 at the pin is a question for the correctness
  run, not something to assume.
- **The pins are eight months apart.** vllm 0.20.2 is from May 10, 2026 and sglang 0.5.2 from
  Sep 11, 2025. The old one-run-per-cell numbers compare those two releases.
- **What the plan does about it (slice 20).** The performance cells stay on the pins, so repeats
  stay comparable with the old numbers. The correctness cells name their engine version: both
  engines are also run on one current release, and SGLang's deterministic mode is run only there.
  An upstream report needs a current release in any case. Changing the pins themselves is
  Armaan's decision and is not part of this plan.

## Go in the cloud run

**Update, Dec 28, 2026:** Go 1.27.5 was in the cloud run that day, and `go vet`, `gofmt` and
`go test ./...` ran there and passed. Each run now tries them, and falls back to the CI result when
Go is too old. The rest of this section is how it stood on Nov 26.

`go.mod` asks for Go 1.27.1. The cloud run has Go 1.24.7, and the download of 1.27.1 is refused by
the session's network policy (host `proxy.golang.org`). So `go test ./...` cannot run in the cloud
run. This plan does not work around that. Instead:

- No slice changes Go code, so the Go test result cannot change from slice to slice.
- GitHub Actions runs the Go job (with Go 1.27.1) on every push to `autopilot`. Each run reads the
  Actions result of the previous push first and records it in LOG.md.
- Slices 6 and 35 add tests that need a built load generator. Those tests skip where Go cannot
  build and run in CI. Their real result is the CI result, read by the next run.
- The GPU workflow builds the load generator itself with `actions/setup-go`, so GPU runs do not
  depend on Go in the cloud run either.

If Armaan wants the cloud run to run Go tests itself, the fix is on his side (allow the Go
toolchain download for this environment). Nothing in the plan depends on it.

## Standing rules for every run

1. Read the GitHub Actions results for the last push to `autopilot`: the test workflow, and the
   GPU workflow if a request was pushed. Record both in LOG.md. If the test workflow is red,
   fixing it is today's slice, and the planned slice moves one day. If a GPU run failed, record
   why, make sure `results/SPEND.md` has its row, and fix the cause before any new request.
2. Test first. See the new test fail, then make it pass.
3. Before the commit run `uv run pytest -q`, `uv run ruff check .` and
   `uv run ruff format --check .`. Record the counts in LOG.md. Record that Go tests are covered by
   CI only.
4. Tests use `127.0.0.1` and an ephemeral port only. No test may need a GPU, a key or the network.
5. No result number is written anywhere unless it comes from a result file committed in this
   repository. Test fixtures with made-up numbers live under `tests/` and are named as fixtures.
   They never go in `results/`.
6. Old numbers in the README keep the "one run per cell" caveat.
7. GPU steps go through the workflow, under the rules in "GPU runs". Anything that cannot be done
   through the workflow becomes an entry in `AUTOPILOT/RUN_THESE.md` with exact commands and the
   expected output files.
8. From Dec 17, 2026: if `UPSTREAM.md` has no issue with a reproduction, say so at the top of
   LOG.md.
9. If a slice turns out too big for a 15 minute review, do the first half, split the slice in this
   file, and log the change. The plan may be edited, and every edit is logged.
10. Push only to `autopilot`. No em dashes.
11. A slice that waits for result files which have not arrived does its code part, logs
    "waiting for result files" in one line, and the report part moves to the next run.

## Slices

Status key: `[ ]` not started, `[x]` done (with date). "Scout" slices only read and write notes.
"Request" means the slice also commits one request file, under the rules in "GPU runs".

### Part A: scripted mock server (goal 4)

- [x] **1. Mock server: models and plain completions.** Done Nov 26, 2026.
  `bench/mock_server.py` on the standard library HTTP server. `GET /v1/models`, `POST /v1/completions` without streaming. Output tokens
  are a pure function of (prompt, seed, position), so the same request always gets the same
  tokens. Returns `usage` with prompt and completion token counts. Honours `max_tokens`.
  Test: start on an ephemeral port, same request twice gives identical text, different prompts
  differ, usage adds up, unknown path gives 404.
- [x] **2. Scout 1.** Done Nov 27, 2026. Read both contribution guides (rules on tests, sign-off, AI-written
  changes). Read vLLM issue 27433 and SGLang issue 10278. Confirm which engine versions have the
  deterministic modes and whether the pins (vllm 0.20.2, sglang 0.5.2) do. Record the first
  candidates in `UPSTREAM.md`.
- [x] **3. Mock server: streaming.** Done Nov 28, 2026. Server-sent events in the shape `internal/openai/stream.go`
  parses: `data:` frames with `choices[0].text`, a final usage frame when
  `stream_options.include_usage` is set, then `data: [DONE]`. A setting for several tokens per
  chunk (`MockServer(tokens_per_chunk=N)` and `--tokens-per-chunk N`; the script file of slice 4
  may set it as well). Test: a Python reader that follows the same rules as `ParseLine` gets the same text as the
  non-streaming call, and the usage frame matches.
- [x] **4. Mock server: script file for timing and faults.** Done Nov 29, 2026. A JSON script sets time to first
  token, time per token, a slowdown factor, and faults: HTTP 500 on chosen requests, a missing
  usage frame, a stream with no text, a stream cut off early. Test: each fault appears exactly
  where the script says, and delays are at least what the script says.
- [x] **5. Mock server: batches, token lists, seeds, and a batch-dependent fault.** Done Nov 30, 2026.
  `prompt` as a list (one choice per prompt, with `index`), `logprobs` returning the token list, `seed`. One
  scripted fault makes the output change from a chosen token position when the batch size or the
  number of requests in flight passes a limit. This is the defect the correctness suite exists to
  catch. Test: clean mode is identical across batch sizes, fault mode differs from the stated
  position on.
- [x] **6. Go load generator against the mock, in CI.** Done Dec 1, 2026. The CI job is its own
  workflow, `.github/workflows/loadgen-mock.yml`, so `test.yml` stays as Armaan wrote it. A pytest that builds `cmd/loadgen`, runs
  it against the mock and checks the summary (request count, token count, zero errors). It skips
  when Go cannot build. A new CI job with both Go and Python runs it, using only
  `actions/checkout`, `actions/setup-go` and `actions/setup-python`. `make mock` starts the mock
  by hand. Result confirmed from the CI run by the next slice.

### Part B: GPU run workflow (added in the Nov 26 revision)

- [x] **7. Spend ledger.** Done Dec 2, 2026. `bench/spend.py`: the format of `results/SPEND.md` (one table row per
  run: date, request, outcome, GPU minutes, cost, running total), a parser, the running total, and
  an append that never rewrites old rows. A run with an unknown or failed outcome is charged at
  its full time limit. Creates `results/SPEND.md` with a zero total. Test: round trip, total,
  a damaged file is an error and never read as zero, the worst case rule.
- [x] **8. Request file and budget check.** Done Dec 3, 2026. `bench/gpu_request.py`: the request format
  (`runs/requests/<date>-<name>.json`: kind, selection, repeats, time limit, the question it
  answers), validation, the cost estimate from `matrix.estimate` and the listed prices, the worst
  case from the time limit, and the decision: go, or abort with a reason. Aborts when the estimate
  or the worst case plus the ledger total would pass 100 dollars, when the limit is above
  60 minutes, when the date is not today (UTC), and when another request has the same date.
  Test: each abort reason, the boundary at exactly 100, and a request that passes.
- [x] **9. Scout 2.** Done Dec 4, 2026. Search both trackers for open issues about batch-dependent output,
  determinism at temperature 0, seeds, prefix cache and output differences, and usage or token
  accounting in streaming. For each candidate write reproduction steps.
- [x] **10. Run driver.** Done Dec 5, 2026. `bench/gpu_run.py`: the one command the workflow calls. It finds the
  request file changed by the push (exactly one, or it stops), runs the budget check, builds the
  Modal command for the request kind, runs it under the time limit, moves result files to their
  directory, and appends the ledger row whatever the outcome. `modal_app.py` gets fixed timeouts
  that match the request limit. Test: with a fake runner in place of Modal, so nothing is
  launched: the command per kind, the ledger row on success, on failure and on timeout, and a
  refusal when two request files change in one push.
- [x] **11. Workflow file.** Done Dec 6, 2026. `.github/workflows/gpu-run.yml` as described in "GPU runs". The job
  has `timeout-minutes`, write permission for repository contents only, and a concurrency group
  so two runs never overlap. It commits only files under `results/` and pushes to `autopilot`.
  It calls `python bench/gpu_run.py --before <push before> --after <push sha>`. The job time
  limit must cover the request cap (60 minutes), the driver's 1 minute grace after SIGINT, and
  setup, and the commit step must run even when the driver exits non-zero, so the ledger row and
  `results/runs/<request>.json` always reach the branch. The `smoke` entry point needs
  `build/loadgen-linux-amd64`, so the job builds it with `actions/setup-go` and `make loadgen`
  before the driver runs.
  No request file is pushed in this slice, so the workflow does not start. Test: a pytest reads
  the workflow text and fails on a schedule, manual, `pull_request` or `pull_request_target`
  trigger, on any action outside the three allowed, on a missing time limit, on shell tracing or
  an environment dump, and on a secret used outside the Modal step. The next run confirms from
  the Actions list that this push did not start the workflow.
- [x] **12. Request: smoke check, no GPU.** Done Dec 7, 2026. The workflow ran, wrote the ledger row
  and the run record, and pushed them to `autopilot`. Modal refused the token ("Token ID is
  malformed"), so nothing ran on Modal. GPU requests wait until Armaan fixes the secret. The first request runs the existing `smoke` entry
  point (image checks on CPU). It proves the build, the secrets, the commit back to `autopilot`
  and the ledger row before any GPU time is bought. The next run reads the result. If the
  workflow cannot reach Modal or cannot push, that goes to LOG.md as a step for Armaan.
  The test `test_no_request_is_committed_yet` in `tests/test_gpu_request.py` guards against an
  early request and is removed in this slice.
  The request file is dated with the UTC day, and the workflow's budget check compares it with
  the UTC day when the workflow runs. The cloud runs have pushed around 23:20 UTC, so a queued
  workflow could start after midnight and refuse the request (nothing is spent, and the refusal
  record says so). If that happens, the next request is a new file on a later day, as the rules
  already say.

### Part C: first repeated run (goal 1)

- [x] **13a. Token shape check, flaky test fix, smoke request.** Done Dec 8, 2026 (split from
  slice 13 under rule 9). The driver checks, before the budget check, that `MODAL_TOKEN_ID` and
  `MODAL_TOKEN_SECRET` are set and have the shape Modal uses (`ak-` and `as-`, no spaces or line
  breaks), without printing them. A request that fails this is refused with no ledger row and a
  run record that names the problem by variable only, because nothing can launch (Dec 7 smoke
  run). A dry run skips the check and says so. The race in
  `test_requests_one_at_a_time_are_never_in_flight_together` is fixed by waiting for the mock's
  in-flight count between requests. A new smoke request is pushed after the code push is green.
- [x] **13b. Repeats in the matrix and the Modal app. Request: repeats r01.** Code done Dec 9,
  2026. Request r01 not pushed: the Dec 9 smoke request was refused at the token check again, so
  r01 waits (see the Dec 9 edit). `--repeats N` in
  `matrix.py` with the cost estimate scaled, and a loop in `modal_app.py` that writes each repeat
  to `results/repeats/rNN/` and pulls nested directories back. The run driver learns the
  `repeats` command (it refuses that kind until then, see the Dec 5 edit). The request r01 is
  pushed only after a smoke request has succeeded; until then slice 13b does its code part, and
  that day's request is a new smoke request if the last one did not succeed. Per-request records
  of repeats are kept (the ignore rule only covers the top level of `results/`). Test: estimate,
  directory names, argument lists. The request is one pass of the 21 cells.

### Part D: correctness suite (goal 2)

- [x] **14. Prompt set and stream hashing. Request: repeats r02, if r01 was sound.** Code done
  Dec 10, 2026. The day's request was a smoke request, refused at the token check (see the Dec 10
  edit), so r01 and r02 still wait. A
  committed prompt file (`bench/prompts/correctness_v1.jsonl`) with short, medium and long
  prompts, and its SHA-256 recorded in every result. `bench/correctness.py`: hash of a token
  list, hash of text, and the first position where two streams differ. Test: known vectors, order
  matters, empty stream is handled.
- [x] **15. Scout 3.** Done Dec 11, 2026, in part: the two source checks are done and the two
  best candidates are marked; the thread follow-up could not be done (the issue pages could not
  be fetched in the scheduled run) and moved to slice 21. Follow up on candidates: check whether each still reproduces on current
  releases according to the thread, whether someone is assigned, and what a maintainer asked for.
  Drop stale ones. Mark the two best. Also two checks left by slice 9: whether vLLM `main` has a
  tuned batch invariant matmul table for sm_89 (`_get_tuned_matmul_arch_family`), and whether
  SGLang honours a per-request sampling seed only with `--enable-deterministic-inference`
  (SGLang 48474), read in the source of the current release.
- [x] **16. Correctness client: reference pass. Request: repeats r03.** Code done Dec 12, 2026.
  The day's request was a smoke request, refused at the token check (see the Dec 12 edit), so
  r01 to r03 still wait. Send every prompt
  alone (batch size 1, one request in flight), record tokens, hashes and the request settings.
  Also record the logprob of each chosen token as the engine returns it, because in vLLM 40896
  and 54487 the tokens matched while the logprobs did not (slice 9). Token hashes stay the
  pass or fail test; the largest logprob gap is reported next to them.
  Define the result file format. Test against the mock: every prompt has a record, and a failed
  request is recorded as a failure, never as a match. The mock counts a request out of "in
  flight" only after its last byte is sent (Dec 8 edit), so a test that sends one request at a
  time to a mock with an in-flight fault waits for `in_flight == 0` between requests.
- [x] **17. Conditions and comparison. Request: repeats r04.** Code done Dec 13, 2026. The day's
  request was a smoke request, refused at the token check (see the Dec 13 edit), so r01 to r04
  still wait. Run the same prompts at batch sizes
  1, 4 and 16 and at 1, 8 and 32 requests in flight. Compare every output with the reference.
  Report mismatches per condition with the first differing position. Test: the clean mock gives
  zero mismatches, the mock with the batch fault is caught, and the report names the right
  condition and position.
- [x] **18a. Two reference passes and cold requests.** Code done Dec 14, 2026 (split from slice
  18 under rule 9). The day's request was a smoke request, refused at the token check (see the
  Dec 14 edit), so r01 to r04 still wait. Run the reference pass twice, to tell "differs from run
  to run even alone" apart from "differs with batching". The two reference passes run in two
  fresh server processes, so a change across restarts shows (vLLM 58899), and the first request
  of each process is recorded as cold, so a cold request that differs from its warm repeats shows
  (vLLM 40896). Test: these cases are told apart on scripted mock faults.
- [x] **18b. Order and background traffic. Request: repeats r05.** Code done Dec 15, 2026. The
  day's request was a smoke request, refused at the token check (see the Dec 15 edit), so r01 to
  r05 still wait. Shuffle prompt order with a
  recorded seed and add background requests of other lengths, so the batch around a prompt
  changes. Test: a scripted mock fault that depends on the neighbours of a request is caught
  with background traffic and not without, and the seed reproduces the order.
- [x] **19. Sampling settings.** Done Dec 16, 2026 (code; the day's request was a smoke request,
  refused at the token check, see the Dec 16 edit). Two profiles: greedy (temperature 0) and seeded sampling
  (temperature above 0 with a fixed seed). The exact request fields per engine come from the docs
  read in the scout slices. Slice 15 found that SGLang 0.5.23 drops the seed outside its
  deterministic mode and SGLang 1.0.0 keeps it (without speculative decoding). So the seeded
  profile on SGLang default mode is reported, not failed, on 0.5.2 and 0.5.23, and is a real
  check on 1.0.0 and later. The profile is part of every record and of the hash input description.
  Test: the mock honours the seed, same seed matches, different seeds differ.
- [x] **20. Engine modes and engine versions.** Done Dec 17, 2026 (code; the day's request was a
  smoke request, refused at the token check, see the Dec 17 edit). Server commands and environment for each engine in
  default mode and in deterministic mode (`VLLM_BATCH_INVARIANT=1`;
  `--enable-deterministic-inference` with a supported attention backend). The pinned sglang 0.5.2
  has no deterministic mode (slice 2), so every correctness cell names its engine version, and the
  Modal app can build an image for a version other than the pin. The version is recorded in every
  result. Unless Armaan says otherwise: vLLM cells run on the pin 0.20.2 and on one current
  release, SGLang default cells run on the pin 0.5.2 and on one current release, and SGLang
  deterministic cells run on that current release only. The current releases are chosen in this
  slice, after reading their docs pages for the mode, and written into `matrix.py` with the date.
  The pins used by the performance cells do not change. Correctness cells are added to
  `matrix.py` with their own time and cost estimate. Each correctness cell names its sampling
  profile (slice 19: `greedy` and `seeded`), and the estimate counts both. Test: pure functions only (commands,
  environment, package list per version, cell list, estimate). If this is too much for one
  review, the version part is split off as its own slice (rule 9).
- [x] **21. Scout 4.** Done Dec 18, 2026, in part: the issue pages could not be fetched again, so the
  thread status is still the one of Dec 4 (see the Dec 18 edit). First, the thread follow-up left by slice 15: read every candidate page
  again (status, assignee, what a maintainer asked for, whether 60074 merged, whether 48474 was
  closed), drop stale ones, and confirm or change the two best. If the pages still cannot be
  fetched, say so in LOG.md and work from the Dec 4 status. Then rewrite the reproduction steps
  of the best candidates as commands of this
  repository's correctness suite, so the workflow can run them, on the releases chosen in
  slice 20. Check the Dec 17 rule early.
- [x] **22a. Correctness runner.** Done Dec 19, 2026 (split from slice 22 under rule 9; the day's
  request was a smoke request, refused at the token check, see the Dec 19 edit).
  `bench/correctness_run.py` runs every pass of one engine mode next to its server: two fresh
  processes, the reference passes of both profiles in each, the conditions in the first. It writes
  `results/correctness/<cell>/` with one file per pass, `server.json`, and `comparison.json` last.
  Each process gets its own empty `VLLM_CACHE_ROOT` and `TRITON_CACHE_DIR`, because vLLM saves
  autotuning results on disk and the second process could read the first one's (slice 21). Test:
  against the mock, in process for the passes and as a real child process for start and stop.
- [x] **22b. Modal app for correctness.** Code done Dec 20, 2026 (split from slice 22b under rule 9;
  the day's request was a smoke request, refused at the token check, see the Dec 20 edit).
  `bench/engine_server.py` holds the server command and the environment record, moved out of
  `modal_app.py` with no change to the commands, and `modal_app.py` copies it into each of its
  images. `bench/modal_correctness.py` has one Modal app per engine version (four), each with one
  GPU function that calls `correctness_run.run_mode` for every mode asked for, and one entry point
  (`modal run bench/modal_correctness.py::vllm_0_35_0 --confirm`). Nothing launches without
  `--confirm`. Only cells with a `comparison.json` are pulled into `results/correctness/<cell>/`, and
  a cell already there is refused before anything starts. Prefix caching is off. The weights are
  read from the same volume as `modal_app.py`. Test: argument building, file naming, the file list
  copied alone to an empty directory and imported there, and which files are pulled.
- [x] **22c. Correctness request kind.** Code done Dec 21, 2026 (split from slice 22c under rule 9;
  the day's request was a smoke request, see the Dec 21 edit). The budget check and the run driver
  learn a `correctness` request (engine, version, modes, one engine version per request) that runs
  `bench/modal_correctness.py::<entry point> --confirm --modes <modes>`, with its estimate from
  `matrix.correctness_estimate`. A cell already in `results/correctness/` is bad input before launch.
  Test: the request format and its refusals, the estimate, the command, and the driver with a fake
  runner.
- [x] **22d. Smoke check of the current images. Request: smoke of the current images, then
  correctness, vLLM 0.35.0.** Code done Dec 23, 2026 (no run on Dec 22; the day's request was a
  smoke request, refused at the token check, see the Dec 23 edit). A CPU smoke check of the images of the two current releases (vLLM
  0.35.0, SGLang 1.0.0), as its own request kind, because `modal_app.py`'s smoke check only builds
  the pins. The budget check refuses a correctness request for an engine version until a smoke
  check of its image has succeeded (a run record in `results/runs/` with outcome `success`). The
  first correctness request covers vLLM 0.35.0 in default and batch-invariant mode; the pin 0.20.2
  is a second request on a later day (slice 20). Test: the command, the refusal, the smoke function
  list against `matrix.CURRENT_RELEASES`.
- [x] **23a. Correctness section of the report, and the SGLang warm-up check.** Done Dec 24, 2026
  (split from slice 23 under rule 9; the day's request was a smoke request, refused at the token
  check, see the Dec 24 edit). `report.py` adds a correctness section from the
  `comparison.json` files in `results/correctness/`: mismatches per engine, mode and
  condition. With no files the output is unchanged. Test: fixtures. The real section is generated
  from the vLLM files if they have arrived, and again when the SGLang files arrive. The SGLang 1.0.0
  source was read: it does send itself a warm-up request (see the Dec 24 edit).
- [x] **23b. The runner waits for SGLang's warm-up. Request: correctness, SGLang.** Code done Dec 25,
  2026 (the day's request was a smoke request, refused at the token check, see the Dec 25 edit;
  the SGLang request still waits for its image smoke check). SGLang 1.0.0
  answers `/v1/models` before its own warm-up request has run, so the runner's first request (the
  cold record) can run next to it and is not the first request of the process. Read the same code in
  the pin 0.5.2, then either start SGLang correctness servers with `--skip-server-warmup` or wait
  until the warm-up is over without sending a request of our own (`/health` sends one by default in
  1.0.0). The choice is recorded in `server.json`. Test: a mock that sends itself a warm-up request
  after it answers `/v1/models`, with the cold record taken only after it. The SGLang request waits
  for this slice and for its image smoke check.

### Part E: confidence intervals (goal 1)

- [x] **24. Bootstrap core.** Done Dec 26, 2026 (the day's request was a smoke request, refused at
  the token check, see the Dec 26 edit). `bench/bootstrap.py`: percentile bootstrap interval for a statistic,
  with a seed so the same input gives the same interval. Test: constant sample gives zero width,
  same seed repeats, interval contains the sample statistic, a wider sample gives a wider
  interval, too few values is an error and not an interval.
- [x] **25. Run sets.** Done Dec 27, 2026 (the day's request was a smoke request, refused at the
  token check, see the Dec 27 edit). `bench/runs.py` reads `results/repeats/rNN/` (summary plus per-request
  records), groups by cell, and refuses to mix runs that differ in model, dtype, GPU, engine
  version, flags or `max_tokens`. Missing cells are listed. Test: synthetic fixture run sets under
  `tests/`, then one check that the committed repeats load.
- [x] **26. Intervals for request metrics.** Done Dec 28, 2026 (the day's request was a smoke
  request, the first one to succeed, see the Dec 28 edit). `bench/metrics.py`. Throughput: interval over runs. TTFT and latency
  percentiles: resample runs, then requests inside each run. The percentile is nearest rank, the
  same rule as `internal/stats`. Test: a shared table of inputs and expected percentiles copied
  from the Go tests, and interval properties on fixtures.
- [x] **27a. Cold and warm runner.** Done Dec 29, 2026 (request: repeats r01). Split from slice 27
  under rule 9. The issue pages could not be fetched again, so slice 27 became the entry point of the
  40896 request, as this plan said it would. `bench/cold_warm.py`: three arms (`cache-on`,
  `cache-off`, `batch-invariant`), each one fresh server that gets the prompt set twice, with the
  vLLM cache counters read before, between and after. Test: the mock's cold fault, a logprob-only
  difference, failed requests, the counters, an engine that dies. The part of Scout 5 that needs no
  issue page was done from the released source of vLLM 0.36.0 (`UPSTREAM.md`, Dec 29).
- [x] **27b. The 40896 request kind.** Done Dec 30, 2026 (request: image smoke, vLLM 0.35.0). The
  kind `cold_warm` in `gpu_request.py` and `gpu_run.py`, its arms and estimate in `matrix.py`, the
  loop over the arms in `cold_warm.py`, and the entry point `cold_warm_vllm_0_35_0` in
  `modal_correctness.py`. Finished arms are pulled to `results/cold_warm/<engine>-<version>-<arm>/`.
  It waits for an image smoke check like a correctness request. The choices are in the Dec 30 edit.
- [x] **28a. Report with intervals.** Code done Dec 31, 2026 (request: image smoke, vLLM 0.35.0,
  again). Split from slice 28 under rule 11. `report.py` adds a section "Repeated runs" with a table of
  intervals when `results/repeats/` exists, and a second chart with error bars,
  `results/tokens_per_sec_repeats.png`. The single-run table and chart stay as they are, and the new
  section calls that table one run per cell. With no run set the output is unchanged. The choices are
  in the Dec 31 edit.
- [ ] **28b. The regenerated report.** Waits for result files: 3 passes, so r03 (Jan 4). Done by the run
  that reads r03 (Jan 5, next to slice 33). Regenerate `results/summary.md` and the new chart from the
  committed repeats. The README gains a table whose every number comes from those files, and each
  sentence under "What the numbers say" is checked against the intervals and changed where they do
  not support it. No new code.

### Part F: release gate (goal 3)

- [x] **29. Candidate engine versions.** Done Jan 1, 2027 (request: correctness, vLLM 0.35.0). The kind
  `candidate` in `gpu_request.py` and `gpu_run.py`, its cells in `matrix.py`, and the entry point
  `candidate_vllm_0_35_0` in `modal_app.py`, which shares its code with `repeats`. One pass is every cell
  the pin of that engine has, on the candidate release, pulled to
  `results/candidate/vllm-0.35.0/rNN/`. The choices are in the Jan 1 edit. Requests c01 to c03 go out on
  Jan 5 to 7. Slices 31 and 34 must say in their report that vLLM 0.35.0 serves this model through the
  Transformers backend and the pin does not (slice 21).
- [ ] **30. Gate policy file.** `gate.toml`: threshold per metric (throughput drop, TTFT and
  latency rise), confidence level, minimum repeats, and which engine modes must match exactly.
  Parser with clear errors. Test: good file, unknown key, missing threshold, bad value.
- [ ] **31. Performance verdicts.** Compare a baseline run set with a candidate run set, cell by
  cell. Bootstrap interval of the ratio. Verdict per metric: pass, fail (the whole interval is
  beyond the threshold), or inconclusive (the estimate is beyond it but the interval is not).
  Test: fixtures for each verdict, and identical run sets always pass.
- [ ] **32. Correctness verdicts.** Read correctness results. Fail on any mismatch in a mode the
  policy says must be exact. Fail when a required result file is missing or has failed requests.
  Mismatches in default mode are reported as a rate. Test: each case on fixtures.
- [ ] **33. Scout 6.** Final shortlist in `UPSTREAM.md`: ranked, each with link, status and date
  seen, why it fits, reproduction steps, what the workflow runs showed (with the result file
  paths), and what a patch would need. Recommend one to Armaan.
- [ ] **34. Gate command.** `python bench/gate.py --baseline DIR --candidate DIR --correctness DIR
  --policy gate.toml`. Exit 0 pass, 1 performance regression, 2 correctness failure, 3 bad input.
  A flag makes inconclusive count as failure. Writes a markdown and a JSON report. `make gate`.
  Test: exit codes through a subprocess.
- [ ] **35. Gate demo on the mock.** Three scripted mocks: healthy, slow, batch-dependent. The
  gate exits 0, 1 and 2. The correctness path runs everywhere; the performance path needs the Go
  load generator, so it runs in CI and skips in the cloud run. `make gate-demo`.
- [ ] **36. Gate on the real run sets.** Run the gate with the committed repeats as baseline, the
  committed candidate run set and the committed correctness results. Commit its report under
  `results/gate/` and describe the verdict, with the exit code, in LOG.md.
- [ ] **37. Documentation and handoff.** README and ARCHITECTURE describe the mock, the GPU
  workflow and its budget rules, the correctness suite, repeats and the gate. Numbers only from
  committed result files. Old numbers keep the caveat. `RUN_THESE.md` and `results/SPEND.md`
  reviewed top to bottom. LOG.md gets a closing summary with the total spend.
- [ ] **38. Final numbers.** Added Dec 28, 2026. After the last GPU request: regenerate the report,
  the chart, the gate report and the README tables from every committed result file, and update the
  closing summary. No new code. Between slice 37 and this one a run only pushes the day's request,
  reads the last one and logs both.

## What Armaan must do

1. Nothing while he is away, as long as the workflow can reach Modal and push. If it cannot (a
   secret is missing or expired, or Actions is not allowed to push to `autopilot`), LOG.md says so
   at the top and GPU slices wait.
2. Review `autopilot` and merge it by hand when a batch looks right.
3. Choose the upstream issue from `UPSTREAM.md`, then write and submit the patch himself.
4. Optional: compare `results/SPEND.md` with the Modal billing page now and then.
5. Pause or delete the scheduled task when the plan is done, at the latest Jan 25, 2027.
6. Optional, before slice 20 (due Dec 17, 2026 with no lost days): decide whether the engine pins
   should move. The plan as written keeps them and runs the correctness suite on a current
   release as well. See "Facts confirmed on Nov 27, 2026".

## What changed in the Nov 26 revision

The first plan had 30 slices and assumed no GPU result could arrive before Jan 5, 2027: GPU steps
were commands for Armaan in `RUN_THESE.md`, and four slices (W1 to W4) waited for his result
files. The task now allows GPU runs through a GitHub Actions workflow, so:

- A new Part B (slices 7, 8, 10, 11 and 12) builds the workflow, the budget check and the spend
  ledger. The section "GPU runs" holds the rules.
- The old slice 20 (repeats in the matrix and the Modal app) moved forward to slice 13, so the
  first repeated pass runs early.
- The old waiting slices are folded into numbered slices: W1 into slice 28, W2 into slice 23, W3
  into slice 36, W4 into slice 33.
- The old slices 15, 20 and 29, which added `RUN_THESE.md` entries, now push request files
  instead (slices 22, 13 and 29).
- Renumbering, old to new: 1 to 6 unchanged, 7 to 9, 8 to 14, 9 to 16, 10 to 17, 11 to 18,
  12 to 15, 13 to 19, 14 to 20, 15 to 22, 16 to 24, 17 to 21, 18 to 25, 19 to 26, 20 to 13,
  21 to 28, 22 to 27, 23 to 30, 24 to 31, 25 to 32, 26 to 34, 27 to 33, 28 to 35, 29 to 29,
  30 to 37.
- The plan grew from 30 to 37 slices and the end date moved from Dec 26, 2026 to Jan 1, 2027,
  still inside the window.

## Edits after the Nov 26 revision

- **Nov 27, 2026 (slice 2).** The pinned sglang 0.5.2 turned out to have no deterministic mode,
  and the vLLM 0.20.2 docs do not list the L4 for batch invariance. Added the section "Facts
  confirmed on Nov 27, 2026". Slice 20 now also covers engine versions for correctness cells
  (both engines on the pin and on one current release, SGLang's deterministic mode on the current
  release only). The version override moved from slice 29 to slice 20, and slice 29 reuses it. The
  two correctness rows of the planned requests table say which versions they cover, and a
  correctness request that cannot hold two versions under the time cap is split over two days.
  No slice was added or removed, and the end date did not move.
- **Dec 3, 2026 (slice 8).** The budget check does a little more than slice 8 listed, all of it
  stricter: a request also aborts when its estimated time does not fit in its own time limit,
  when the ledger already has a row for it or a row from today, and when the ledger cannot be
  read. Reaching exactly 100 dollars aborts, because spend must stay under 100. Only the kinds
  `smoke` and `repeats` exist so far; slices 22 and 29 add `correctness` and `candidate`. For
  `smoke` there is no time model in `matrix.py`, so its estimate is its time limit. Slice 12 now
  also removes the guard test that no request file is committed yet. No slice was added or
  removed, and the end date did not move.
- **Dec 4, 2026 (slice 9).** What the scouting found changes three slices. Slice 16 also records
  the returned logprob of each chosen token, since upstream reports show tokens matching while
  logprobs differ. Slice 18 runs its two reference passes in two fresh server processes and marks
  the first request of each as cold (vLLM 58899 and 40896). Slice 19 handles SGLang seeds per
  slice 15's check. Slice 15 gets two checks to make. No slice was added or removed, and the end
  date did not move.
- **Dec 5, 2026 (slice 10).** The driver runs the `smoke` kind only. A `repeats` request is
  refused before launch with "not wired", because the Modal app still writes its files to the top
  of `results/` and would overwrite the one-run-per-cell files. Slice 13 adds the `repeats`
  command together with the `results/repeats/rNN/` layout. The driver also writes a run record,
  `results/runs/<request>.json` (decision, command, outcome, cost, last 60 lines of output with
  Modal token values removed), which the next day's run reads; a record is written once and never
  overwritten. The time limits moved into `matrix.py` (`MAX_RUN_MINUTES`, `FUNCTION_TIMEOUT_S`,
  `SMOKE_TIMEOUT_S`) with the same values as before (60 minutes, 60 minutes, 10 minutes).
  Slice 11 gains the notes above on how the workflow calls the driver. No slice was added or
  removed, and the end date did not move.
- **Dec 6, 2026 (slice 11).** The workflow follows slice 11 with these details: the driver step
  stops at 65 minutes and the job at 80; every step that runs a command has its own limit; the
  Modal client is installed at the version in `uv.lock` (1.5.5); values from the push event reach
  the driver only as environment variables; the commit step refuses to commit if anything outside
  `results/` is staged, and when its push is refused because the branch moved, it rebases on the
  branch and tries again, at most three pushes, never with force. Slice 12 gained a note on the
  UTC date check. No slice was added or removed, and the end date did not move.
- **Dec 7, 2026 (slice 12).** The smoke request ran on Dec 7 at 23:20 UTC. The workflow built,
  ran the driver, wrote the ledger row and the run record, and pushed them to `autopilot`, and that
  push started no other workflow. `modal run` stopped after about one second with "Token ID is
  malformed", so the Modal secret has to be fixed before any GPU request. Slice 13 gains a
  token shape check in the driver, and its request r01 waits for a smoke request that succeeds.
  Once the shape check is in (slice 13), each daily run pushes one new smoke request until one
  succeeds; a request the shape check refuses launches nothing and adds no ledger row. Repeats
  requests (r01 onward) start only after that. No slice was added or removed. Code slices go on
  as planned; only the requests wait, so the end date moves only if the fix takes long enough
  that the planned requests no longer fit before slice 36.
- **Dec 8, 2026 (slice 13a).** Slice 13 was too big for one review, so it was split (rule 9).
  Slice 13a: the token shape check in the driver, the fix of the racy mock test, and one new
  smoke request. Slice 13b keeps the repeats work and request r01. On a day when 13b's request
  cannot be r01 (no smoke request has succeeded yet), it pushes a new smoke request instead. The
  flaky test showed that the mock counts a request out of "in flight" after its last byte is sent,
  so a client can get its answer a moment before the count drops; slice 16 gained a note on that.
  One slice was added, and the end date moved from Jan 1 to Jan 2, 2027.
- **Dec 9, 2026 (slice 13b).** Slice 13b's code is in: `matrix.estimate(cells, repeats=N)` scales
  every field, because each pass starts its engines again (the same number the budget check used
  before); `matrix.select` is the one cell filter that the Modal entry points and the driver both
  use; a new `repeats` entry point in `modal_app.py` (not a change to `main`, which keeps writing
  the one-run-per-cell files) stages each pass on the volume under `repeats-staging/<run id>/rNN`
  and pulls it to `results/repeats/rNN/`, refusing to overwrite a pass that exists. The driver
  numbers passes from one above the highest `results/repeats/rNN/` on disk and never fills a gap.
  The Dec 9 smoke request was refused at the token check, for the same reasons as Dec 8, so r01
  was not pushed. From now on, each slice's own request waits behind the smoke check: the daily
  request is a new smoke request until one succeeds, then r01 on the next day, then the slice's
  own requests in order (r02, r03, and so on), one a day. Code slices go on as planned. No slice
  was added or removed, and the end date did not move. If the requests fall far enough behind
  that r05 cannot arrive before slice 28 reads the repeats, slice 28 works on the passes that
  exist and says how many.

- **Dec 10, 2026 (slice 14).** Slice 14's code is in. The prompt set has 6 short, 4 medium and 4
  long prompts; medium and long are four kinds of document (weather log, stock list, timetable,
  small Python module) at 20 and 110 rows, each with a question. They are made by
  `bench/prompts/make_correctness_v1.py` with no randomness, and a test checks the script
  reproduces the committed file byte for byte. The file's SHA-256 is pinned in
  `bench/correctness.py`, and a file that does not match is refused. Lengths are checked in words
  and characters only, since no tokenizer is available offline; slice 16 records the prompt token
  counts the engine returns, and if a long prompt turns out too close to the 4096 token context,
  that is a new set (`correctness_v2`), never an edit of v1. The token hash keeps token boundaries
  and keeps ids apart from strings (compact JSON in UTF-8, then SHA-256). The Dec 10 smoke request
  was refused at the token check, for the fourth day. No slice was added or removed, and the end
  date did not move.
- **Dec 11, 2026 (slice 15).** Scout 3 was done in part. The issue and pull request pages could
  not be fetched in the scheduled run (each fetch needed an approval nobody could give), so the
  thread follow-up moved to the start of slice 21. The two source checks were done in released
  source on PyPI: vLLM 0.35.0 has a tuned batch invariant matmul table for sm_89 (`"ada"`) with 5
  shapes, which appear not to cover this repository's model; SGLang 1.0.0 honours a per-request
  seed outside deterministic mode, and 0.5.23 does not. Slice 19 now says which SGLang versions
  report and which check the seeded profile. Newest releases on Dec 11: vllm 0.35.0, sglang
  1.0.0; slice 20 picks the current releases from these or newer. The Dec 11 smoke request was
  refused at the token check, for the fifth day. No slice was added or removed, and the end date
  did not move.
- **Dec 12, 2026 (slice 16).** Slice 16's code is in: `bench/correctness_client.py` with the
  command `reference`. Requests are plain (not streamed) `/v1/completions` calls with one prompt,
  temperature 0 by default, a seed, `logprobs: 1`, so the whole token list and one logprob per
  token arrive in one body. The result file format is named `correctness-result-v1` and is
  described in the module docstring. Each record also keeps `usage.prompt_tokens` as the engine
  reports it (null when missing), as the Dec 10 edit asked, so slice 22's first real run shows
  whether a long prompt is too close to the context. The comparison and the largest logprob gap
  are left to slice 17, which reads these files. The Dec 12 smoke request was refused at the
  token check, for the sixth day. No slice was added or removed, and the end date did not move.
- **Dec 13, 2026 (slice 17).** Slice 17's code is in. `bench/correctness_client.py` has the
  command `condition` (`--batch-size`, `--in-flight`) and the planned conditions `b4-f1`,
  `b16-f1`, `b1-f8` and `b1-f32`. The prompt set has 14 prompts, fewer than some conditions need,
  so a condition pass sends the prompts in order and then again from the start until every batch
  is full and the window can be filled (16 outputs at batch 16, 32 at 32 in flight); each record
  says which copy it is and which request carried it. A batch response is matched to prompts by
  choice index. `bench/correctness_compare.py` compares condition files with the reference file
  and refuses files that differ in prompt set, settings or engine. Comparison format
  `correctness-comparison-v1`. The mock now listens with a backlog of 256: with the socketserver
  default of 5, a burst of 32 requests got connection resets. The Dec 13 smoke request was refused
  at the token check, for the seventh day. No slice was added or removed, and the end date did not
  move.
- **Dec 14, 2026 (slice 18a).** Slice 18 held four parts (shuffled order, background traffic, two
  fresh-server reference passes, cold requests), more than a 15 minute review, so under rule 9 it
  was split: 18a (two reference passes and cold requests) was done today, and 18b (order and
  background traffic) is next and carries request r05. One slice was added, and the end date moved
  from Jan 2 to Jan 3, 2027. What 18a added: `correctness_client.py reference --fresh-server`
  sends the first prompt once more before the pass and keeps that record in a new `cold` field of
  the reference file (null otherwise; the format name stays `correctness-result-v1`, since the
  field is new and optional). `correctness_compare.py --second-reference FILE` compares a second
  reference pass with the first (restart line) and each cold record with its warm repeat (cold
  lines); a condition mismatch on a prompt that also differs between the reference passes is
  listed under `unstable_prompts`, the rest under `batching_prompts`. Both still fail the
  condition: the gate stays strict, the split is the diagnosis. The mock has two new faults,
  `restart_fault` (output from a position on depends on the server's `instance` number) and
  `cold_fault` (the first request a process serves differs from a position on). Slice 22's
  Modal entry point must start each engine twice, once per reference pass, and pass
  `--fresh-server` to both. The Dec 14 smoke request was refused at the token check, for the
  eighth day.
- **Dec 15, 2026 (slice 18b).** Slice 18b's code is in. `Condition` has two optional fields,
  `order_seed` (the outputs are shuffled with `random.Random(order_seed)` after the copies are
  numbered) and `background` (that many background streams keep requests running for the whole
  pass). Both are left out of the record and the name when not set, so slice 17 files read the
  same; when set the name gains `-sN` and `-gN` (for example `b1-f8-s1-g4`). Background requests
  use prompts of 40, 160 and 640 words (none of the prompt set's lengths) and twice the pass's
  `max_tokens`, with no logprobs; their outputs are never compared, and `observed.background`
  counts what was sent and what failed. `NEIGHBOUR_CONDITIONS` are `b1-f8-s1` and `b1-f8-s1-g4`:
  a prompt that matches in the first and not in the second depends on its neighbours. The command
  takes `--order-seed` and `--background`. The mock has a new `neighbour_fault`: a request accepted
  while another request with a different `max_tokens` is in flight differs from a position on.
  Slice 20 adds `NEIGHBOUR_CONDITIONS` to the correctness cells and their cost estimate, and
  slice 22's entry point runs them after `CONDITIONS`. The Dec 15 smoke request was refused at the
  token check, for the ninth day. No slice was added or removed, and the end date did not move.
- **Dec 16, 2026 (slice 19).** Slice 19's code is in. `correctness_client.PROFILES`: `greedy`
  (temperature 0, top_p 1) and `seeded` (temperature 0.8, top_p 0.95; top_p below 1 puts it on the
  top-p path that vLLM 71701 found batch-dependent once). These values are a choice made in this
  slice, not taken from either engine. Requests send `temperature`, `top_p` and `seed`, the
  OpenAI completions fields; for vLLM they were read today in the 0.35.0 source
  (`CompletionRequest` has all three, and `v1/worker/gpu/sample/states.py` keeps a per-request
  seed in default mode); for SGLang, slice 15 read that the completions route passes `seed` on.
  The vLLM pin 0.20.2 was not read. Every result file's `settings` now has `profile` and `top_p`,
  so files of different profiles are never compared, and a new `expectation` field says what a
  mismatch means: `report` only for the seeded profile on SGLang default mode before 1.0.0
  (SGLang 48474), `fail` everywhere else, including any engine or version not understood. The
  comparison carries `expectation` in its reference block and prints a line when it is
  `report`; its verdict does not read it yet, slice 32 does. The command takes `--profile` in
  place of `--temperature`. The mock honours `temperature` and `top_p` (a missing temperature is
  greedy, so older requests keep their output) and has a script key `drop_seed`. Slice 20 names
  the profile in every correctness cell and counts both in the estimate; slice 22 runs each cell
  with its profile. The Dec 16 smoke request was refused at the token check, for the tenth day.
  No slice was added or removed, and the end date did not move.
- **Dec 17, 2026 (slice 20).** Slice 20's code is in. Current releases, read on PyPI on Dec 17:
  vllm 0.35.0 (uploaded Dec 8) and sglang 1.0.0 (uploaded Dec 1). `matrix.py` holds the pins, the
  current releases with the date, one image description per version, the flags and environment of
  each mode, and 14 correctness cells (7 engine, version and mode combinations, each with both
  profiles). `modal_app.py` builds its images from those descriptions; the packages, base image and
  server commands of the performance cells did not change. Choices made in this slice: 64 output
  tokens; prefix caching off in every correctness cell, because with it on the reference pass
  fills the cache the condition passes read, and a mismatch could come from the cache and not from
  batching (slice 21 decides whether vLLM 40896 needs a cell with the cache on); SGLang
  deterministic mode names the attention backend `fa3`, the one SGLang 1.0.0 picks itself for
  Hopper and older cards. The estimate assumes deterministic mode is 3 times slower. That is an
  assumption, not a measurement. All 14 cells: 120 GPU minutes, 2.49 dollars, in three requests.
  vLLM needs two requests, one per version, so the planned requests table has one more row. Not
  verified: whether the tag `nvidia/cuda:13.2.1-devel-ubuntu24.04` exists (Docker Hub is not
  reachable from the cloud run) and whether `fa3` runs on an L4; slice 22's smoke check answers the
  first at no GPU cost. The Dec 17 smoke request was refused at the token check, for the eleventh
  day. No slice was added or removed, and the end date did not move.
- **Dec 18, 2026 (slice 21).** Scout 4 was done in part. The issue pages could not be fetched, as on
  Dec 11, so the thread follow-up is still open and the status in `UPSTREAM.md` is from Dec 4. The
  reproduction commands for vLLM 40896 and 58899 are now written for this repository's
  correctness suite on vLLM 0.35.0, and `tests/test_upstream_commands.py` runs them against the
  mock. Reading the released source changed four things. (1) Slice 22 gives each server process
  empty cache directories. (2) The `--fresh-server` cold request uses a prompt too short to fill a
  64 token cache block, so it cannot show 40896; the 40896 commands send the whole set twice to
  one server. That is the cell with the cache on that slice 20 left open: it is its own request,
  sent with slice 27, and not part of the 14 correctness cells, which keep the cache off. (3) vLLM
  0.35.0 serves Qwen2.5 through the Transformers backend while the pin uses vLLM's own model, so
  every comparison of the two (slices 22, 29, 36) has to say so. (4) 58899 stays a command list for
  Armaan, and may already be fixed in 0.35.0. The day also fixed a race in three tests that read
  the mock's in-flight count too early, the same race as on Dec 8. The Dec 18 smoke request was
  refused at the token check, for the twelfth day. No slice was added or removed, and the end date
  did not move.
- **Dec 19, 2026 (slice 22a).** Slice 22 held the runner, the Modal app, the request kind and the
  smoke check of two new images, more than a 15 minute review, so under rule 9 it was split: 22a (the
  runner) was done today and 22b (the rest) is next. One slice was added, and the end date moved from
  Jan 3 to Jan 4, 2027. Choices made in 22a: (1) The conditions run in the first process and not in
  the second, so a second start that fails costs only the restart check. The estimate does not
  change. (2) In each process the reference passes of both profiles come first, so both processes
  have the same history when their reference passes are compared. (3) Only the first request of a
  process is cold, so the `seeded` cells have no cold record ("not_recorded", which is not a
  failure). The plan said `--fresh-server` for both passes of every cell; that holds for `greedy`.
  (4) One directory per cell, not one file per mode, because a cell has a profile and the single
  passes are kept. Slices 23 and 32 read `comparison.json`. (5) A mismatch or a failed request is a
  result and does not stop the run; an engine that exits, or a reference pass with no answer at all,
  stops it. Slice 22b gained the notes above on the separate app and the file layout, and slice 23 a
  check of SGLang's warm-up request. The Dec 19 smoke request was refused at the token check, for the
  thirteenth day.
- **Dec 20, 2026 (slice 22b).** Slice 22b still held the Modal app, the request kinds in the budget
  check and the run driver, and the smoke check of the current images, more than a 15 minute review,
  so under rule 9 it was split: 22b (the shared server module and the Modal app) was done today and
  22c (the request kinds and the smoke check) is next. One slice was added, and the end date moved
  from Jan 4 to Jan 5, 2027. Choices made in 22b: (1) One app per engine version, not per engine as
  the plan said, so a vLLM 0.35.0 run does not build the 0.20.2 image either. Modal needs its
  functions at module level, so the four apps are written out, and a test checks there is one per
  entry of `matrix.ENGINE_IMAGES`. (2) The weights are downloaded inside the GPU container when the
  volume does not have them, which costs GPU time once; `modal_app.py`'s CPU download function
  belongs to another app and cannot be called from this one without a deployment. (3) A mode whose
  engine fails is recorded and the next mode still runs; the entry point then exits 1. (4) The pull
  accepts listing paths from the volume root or from the run directory, because the form a recursive
  listing returns was not checked against a real volume. (5) `modal_app.py`'s images gain one file
  layer, `engine_server.py`; the next smoke request that gets past the token check builds them.
  The Dec 20 smoke request was refused at the token check, for the fourteenth day.
- **Dec 21, 2026 (slice 22c).** Slice 22c held two request kinds, the CPU smoke functions of the
  current images and the rule that a correctness request waits for that smoke check, more than a 15
  minute review, so under rule 9 it was split: 22c (the `correctness` request kind) was done today
  and 22d (the smoke check of the current images and the wait rule) is next. One slice was added, and
  the end date moved from Jan 5 to Jan 6, 2027. Choices made in 22c: (1) One request is one engine
  version, because `modal_correctness.py` has one app per version and the driver runs one command.
  So the planned SGLang correctness request becomes two (1.0.0 first, 36 GPU minutes; then the pin
  0.5.2, 12 GPU minutes), one more request day, and the table above says so. Every engine version
  with all its modes is estimated under the 60 minute cap, and a test checks that. (2) `modes` is
  required in a correctness request, so a request never falls back to a default. (3) The driver
  names the entry point itself instead of importing `modal_correctness.py`, which imports Modal; a
  test checks that both name the same entry point and that it exists. (4) The driver refuses a
  request whose cell is already in `results/correctness/`, before launch and with no ledger row,
  because the entry point would refuse it only after the app and its image were created. The Dec 21
  smoke request was pushed at 23:20 UTC; its result is read on Dec 22.
- **Dec 23, 2026 (slice 22d).** No run happened on Dec 22, so slice 22d was done on Dec 23 and the end
  date moved from Jan 6 to Jan 7, 2027. Slice 22d's code is in. Choices made in 22d: (1) The request
  kind is `image_smoke` and names one engine version (`engine`, `version`), like a correctness
  request, because each version has its own app and the driver runs one command. So there is one
  image smoke request per engine version, not one for both current releases as the plan said. (2) The
  wait rule covers every engine version, the pins too, because the correctness images of the pins
  are not the images `modal_app.py`'s smoke check builds (no load generator, other files). The
  planned requests table now has four image smoke rows, so three more request days than on Dec 21:
  17 requests are planned after the first general smoke check that succeeds. If days run short, the
  two pin rows (image smoke and correctness of vLLM 0.20.2 and SGLang 0.5.2) go last and are the
  first to drop. (3) The smoke function is a CPU function in each correctness app with the same image
  object as that app's GPU function, a fixed timeout of `SMOKE_TIMEOUT_S` (10 minutes) and no volume.
  It checks that the installed engine version is the one asked for, that the engine imports (an
  error that only says there is no GPU counts as working, the same rule as `modal_app.py`, now shared
  in `engine_server.import_result`), that every file of `IMAGE_FILES` is there, that the bench
  modules import from the image's copy, that the prompt set matches its pinned SHA-256, and that a
  server command builds for every mode of the version. (4) The budget check reads the run records in
  `results/runs/`; only a record with kind `image_smoke`, outcome `success` and the same engine and
  version counts, and a record that cannot be read is skipped, so it can only hold a request back.
  Correctness and image smoke records now name their engine and version. The Dec 23 smoke request
  was refused at the token check, for the sixteenth time. No slice was added or removed.
- **Dec 24, 2026 (slice 23a).** Slice 23 held the report section, the SGLang warm-up check and, as
  the check showed, a change to the runner, more than a 15 minute review, so under rule 9 it was
  split: 23a (the report section and the source check) was done today and 23b (the runner change) is
  next and carries the SGLang request. One slice was added, and the end date moved from Jan 7 to Jan
  8, 2027. What the source check found, in the sglang 1.0.0 wheel from PyPI (cp313 manylinux, SHA-256
  6afbf379f167779d3f7275970f78f085854b14cbe0af1dcb9e1d91d52f7d8a76),
  `sglang/srt/entrypoints/http_server.py`: the server starts a thread (`_wait_and_warmup`) that polls
  `/model_info`, then posts one request to `/generate` (the text "The capital city of France is",
  temperature 0, `max_new_tokens` 8), and only after it answers sets the server status to `Up`. The
  route `/v1/models` has no status check, so it answers while the status is still `Starting`, and the
  runner's readiness check (`/v1/models` answers 200) can pass before the warm-up has run. `/health`
  returns 503 while the status is `Starting`; once `Up` it generates one token itself unless
  `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` is turned off (default on). The warm-up is skipped with
  `--skip-server-warmup`. vLLM was not read for this today. Choices made in 23a: (1) The section has
  one row per cell (engine, version, mode, profile, sorted with versions as numbers) and one column
  per condition, in the order the runs list them; a cell that lacks a condition says "not run". (2)
  Each condition cell says how many outputs differ, from which token, and any failed requests or
  missing references; restart uses the same words, cold gives the verdict of each reference pass. (3)
  A comparison that cannot be read, has another format, or names a cell other than its directory is
  an error and the report stops, so a damaged result is never a silent gap. A cell directory with no
  `comparison.json` is listed as incomplete. (4) When both vLLM 0.20.2 and 0.35.0 are in the table,
  the section carries the Transformers backend note of the Dec 18 edit. (5) "On mismatch" shows the
  file's `expectation` ("report only" for the seeded profile on SGLang default mode before 1.0.0), with
  its reason under the table; the verdict column is the file's own verdict. The Dec 24 smoke request
  was refused at the token check, for the seventeenth time.
- **Dec 25, 2026 (slice 23b).** The pin was read: sglang 0.5.2 from PyPI (py3-none-any wheel,
  SHA-256 83aae146f3913ed0802bb1ea356facff47efe0e7d18041a3f143de9ef6e44b2c),
  `sglang/srt/entrypoints/http_server.py`. It has the same warm-up as 1.0.0: `_wait_and_warmup`
  polls `/get_model_info`, posts one request to `/generate` ("The capital city of France is",
  temperature 0, `max_new_tokens` 8) and only then sets the status to `Up`; `/v1/models` has no
  status check; `/health` returns 503 while `Starting` and, once `Up`, always generates one token
  (0.5.2 has no switch to turn that off); there is no `/ready` (1.0.0 has one). The flag
  `--skip-server-warmup` is in both: an argparse flag in 0.5.2 `server_args.py`, and in 1.0.0 the
  field `skip_server_warmup` of `arg_groups/fields/serving.py`, turned into the same flag name by
  `arg_groups/arg_utils.py`. With the flag, both versions set the status to `Up` at once and send
  nothing. Choices made in 23b: (1) SGLang correctness servers start with `--skip-server-warmup`,
  in both versions and every mode, instead of waiting for the warm-up, because 0.5.2 has no
  endpoint that says the warm-up is over without generating a token of its own, and one rule for
  the pin and the current release keeps them comparable. The cold record is then the first request
  of the process on SGLang too. (2) The flag is added by `engine_server.correctness_command`;
  `server_command`, used by the performance app, is unchanged, so the performance cells keep the
  warm-up. (3) `correctness_run.engine_starts` refuses an SGLang command without the flag before
  anything starts, and each process in `server.json` has `server_warmup` ("skipped with
  --skip-server-warmup" for SGLang, "engine default" for vLLM). (4) The image smoke check builds
  the correctness commands from the image's copy and has a new check, `correctness_flags`, so an
  image whose copy lacks the flag fails before any GPU is paid for. (5) The mock has
  `--self-warmup` (it sends itself one request at start and answers `/v1/models` once that request
  has its number) and `--skip-server-warmup`. Not checked: whether vLLM 0.20.2 or 0.35.0 sends
  itself an HTTP request after `/v1/models` answers; vLLM was not read for this. Not tested: that
  the installed SGLang accepts the flag on a GPU container; a wrong flag would stop the engine
  before any request, and the runner reports that as an engine error. No slice was added or removed,
  so the end date stays Jan 8, 2027. The Dec 25 smoke request was refused at the token check, for
  the eighteenth time.
- **Dec 26, 2026 (slice 24).** Slice 24's code is in: `bench/bootstrap.py`, standard library only.
  Choices made in 24: (1) The interval ends are taken by nearest rank on the sorted resample
  statistics (the q quantile of B values is the ceil(q * B)th), the same family of rule as
  `internal/stats`, with the quantiles worked out as exact fractions of the decimal form of the
  level, so 0.95 gives ranks 50 and 1950 of 2000 and float rounding never moves a rank. (2) The input
  is sorted before resampling, so the interval does not depend on the order the runs were read in.
  (3) Defaults: level 0.95, 2000 resamples, seed 0; at least 3 values and at least 100 resamples, and
  anything less is an error, never an interval. 3 is the floor because the repeats plan has 5 passes
  per cell and slice 28 may have to work with the passes that exist. (4) The statistic is any function
  of a list (mean by default); slice 26 passes the nearest rank percentile. (5) A test pins one
  interval to its exact values, checked by a separate script, so a change of method is seen. The Dec
  26 smoke request was refused at the token check, for the nineteenth time. No slice was added or
  removed, so the end date stays Jan 8, 2027.
- **Dec 27, 2026 (slice 25).** Slice 25's code is in: `bench/runs.py`, standard library only.
  Choices made in 25, all of them strict: (1) The setup fields compared are the plan's six (model,
  dtype, GPU, engine version, server flags, max_tokens) plus the model revision from `environment`,
  since the same model name with other weights is not the same run. Within a cell every field must
  agree across passes; across the whole set model, model revision, dtype, GPU and max_tokens must
  agree, and each engine has one engine version. Commit and timestamp may differ. (2) Per-request
  records are required: a summary without its `.jsonl` is an error, because slice 26 resamples
  requests. The record count and the failed count must equal the summary's `requests` and `errors`.
  (3) Under the root only `r01` to `r99` directories are allowed, and in a pass only cell files and
  `coldstart-*.json`; anything else is an error, so a half-pulled or mixed directory is never read
  as a run set. A pass with no cell files is an error. (4) Cells a pass lacks are not an error: they
  are listed per pass, and `complete_cells()` gives the cells every pass has, so slice 28 can work
  with the passes that exist. (5) `python bench/runs.py [root]` prints the run set and exits 2 on bad
  input. The check that the committed repeats load skips while `results/repeats/` does not exist;
  it runs as soon as a repeats request has committed files. The Dec 27 smoke request was refused at
  the token check, for the twentieth time. No slice was added or removed, so the end date stays Jan
  8, 2027.
- **Dec 28, 2026 (slice 26).** Slice 26's code is in: `bench/metrics.py`, and `nested_intervals` in
  `bench/bootstrap.py`, standard library only. Choices made in 26: (1) The TTFT and latency estimate
  is the percentile of the requests of all runs together, not the mean of the per-run percentiles.
  With 8 requests in a concurrency 1 cell, the p95 and p99 of one run are simply its slowest request.
  (2) The interval draws runs, then requests inside each drawn run. The three percentiles of a metric
  share the same draws, so p50 is never above p95 or p95 above p99. (3) `percentile` uses the same
  float product as the Go code. For p50, p95 and p99 it equals the exact rule for every count up to
  20000. (4) A summary whose p50, p95 or p99 is not what its own records give is an error. (5) Failed
  requests are left out and counted. (6) With 3 runs, the throughput interval at level 0.95 always
  goes from the slowest to the fastest run, because one resample in 27 draws only the slowest. Slice
  28 must say how many runs an interval came from. (7) An interval end is always a request that
  happened, so the upper end of p99 cannot show how much slower a rare request could be.
  The Modal secrets work: the Dec 28 smoke request succeeded. The 17 planned GPU requests now have an
  order and dates (section "GPU runs"), and slice 38 was added for the ones that arrive after slice
  37, so the end date moves from Jan 8 to Jan 15, 2027.
- **Dec 29, 2026 (slice 27a).** Slice 27 held the runner, the Modal entry point, the request kind and
  the budget check, so it was split. Choices made in 27a: (1) The runner sends nothing before the
  first pass, not even the cold record of the correctness suite, because that request would warm the
  cache. (2) The answer has four values: exact, logprobs differ, tokens differ, unknown. The thread
  of 40896 reports equal tokens with other logprobs, and the comparison's own verdict looks at tokens
  only. (3) An arm answers nothing unless the hit counter shows the cache did what the arm says. A
  counter that cannot be read gives null, never zero. (4) vLLM answers a request before it updates
  its counters (read in 0.35.0), so each reading waits 2 seconds. (5) The cache flag is always named
  in the command, also when it is the default. (6) Results go to `results/cold_warm/`, not
  `results/correctness/`, so the correctness report never reads them as cells.
  Slices 28 to 37 move one day, to Dec 31 to Jan 9. The dates of the requests and of slice 38
  (Jan 15) do not move. vllm 0.36.0 (Dec 25) and sglang 1.0.1 (Dec 19) are out. The correctness cells
  stay on 0.35.0 and 1.0.0, whose images this plan already describes; no engine has run yet, and
  every report names the version that ran.
- **Dec 30, 2026 (slice 27b).** Choices made in 27b: (1) A `cold_warm` request names its engine,
  version and arms. The arms are a required list, so an arm that stopped can run again alone while the
  finished ones stay as they are. (2) Only vLLM 0.35.0 has it (`COLD_WARM_IMAGES` in `matrix.py`).
  Another version needs its own Modal entry point, because Modal wants its functions at module level.
  (3) The table of arms moved from `cold_warm.py` to `matrix.py`, so the budget check and the
  container read the same one. (4) Any error stops only its own arm, not just an engine error as in
  the correctness run. The GPU is paid for by then, and an error that left the loop would lose the
  arms that had finished. The run still exits 1. (5) The steps after `--confirm` are now one function
  that the correctness run and this one share. (6) The estimate did not change: 19 GPU minutes and
  0.39 dollars for the three arms. No slice was added or removed and no date moved. If the Dec 30
  image smoke does not succeed, it is pushed again on Dec 31 and every later request moves one day.
- **Dec 31, 2026 (slice 28a).** Choices made in 28a: (1) The error bars are in a second chart, not in the
  existing one. The old chart belongs to the one-run-per-cell table, and the old and new numbers in one
  picture would mix two sets of runs. (2) The repeats table is a section of its own after the
  environment block and before the correctness section. It has the columns of the old table without the
  cost column, plus runs, requests and failed requests. (3) A cell with fewer than 3 runs gets no row
  and is named under the table with its number of runs. When no cell has 3 runs the section says how
  many passes exist and shows no number. (4) A damaged run set stops the report before anything is
  written, like a damaged correctness file. (5) The committed `results/summary.md` was not regenerated:
  with one pass it would only say that there is no interval yet. That and the README table are slice
  28b. (6) The Dec 30 image smoke started at 00:00 UTC on Dec 31 and was refused for its date, so it was
  pushed again today and every later request moves one day. The last request is due Jan 15 and slice 38
  moves from Jan 15 to Jan 16, 2027. Slices 29 to 37 keep their dates.
- **Jan 1, 2027 (slice 29).** Choices made in 29: (1) One candidate is one engine on one release, like a
  correctness request, and not both engines at once. The gate answers "may this engine move to this
  release", and the other engine is not part of that question. (2) The only candidate is vLLM 0.35.0,
  because the correctness run is on the same version and the gate needs both halves. vllm 0.36.0 would
  need its own image check and correctness run. (3) There is no SGLang candidate, so the gate on real
  results (slice 36) covers vLLM only. SGLang 1.0.0 would need 3 more request days after its image check
  (Jan 12), past slice 38. Armaan can ask for it: the window closes Jan 25. (4) A candidate pass takes no
  selection, so it always has the same 12 cells as the pin, the nocache cells included. (5) Each
  candidate has its own Modal app, so a baseline pass never builds its image. (6) The request waits for
  the image smoke check of its version. That check ran on the correctness image: the same engine
  packages, without `curl` and the load generator, which r01 showed to work in the image of the pin.
  (7) The container compares the installed engine version with the one asked for before it starts the
  engine, so a pass is never stored under the wrong version. (8) Passes are numbered per run set, so the
  first candidate pass is r01 whatever the baseline has. (9) `repeats` and the candidate share one
  function, `launch_passes`. The command of a repeats request did not change. No slice was added or
  removed and no date moved.
