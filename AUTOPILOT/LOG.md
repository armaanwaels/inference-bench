# Inference gate: run log

One entry per run, oldest first. Notices that Armaan must see go in the section right below.

## Notices

- **Jan 1, 2027. The first correctness request is out** (vLLM 0.35.0, default and batch invariant mode,
  estimate 36 GPU minutes and 0.75 dollars). It was still running when this entry was written. The Jan
  2 run reads it.
- **Jan 1, 2027. The gate on real results will cover vLLM only** (0.20.2 to 0.35.0). An SGLang
  candidate would need 3 more GPU request days after Jan 12. Nothing to do if that is fine. See the
  Jan 1 edit in `PLAN.md`.
- **Jan 1, 2027. Still true: no upstream reproduction has been run.** The first (vLLM 40896) is planned
  for Jan 2. The Dec 17 decision is still Armaan's.
- **Dec 31, 2026. The first correctness run is ready to go.** The vLLM 0.35.0 image check succeeded
  (4.51 minutes, no GPU, 0.0335 dollars, ledger total 0.8491 dollars). The correctness request goes out
  Jan 1. The Dec 30 try was refused because GitHub had no runner until after midnight UTC, so nothing
  was spent then and every later request moves one day. Repeats r02 to r05 are now due Jan 3, 4, 8 and
  9, and the plan ends Jan 16, 2027.
- **Dec 31, 2026. The README's comparison of the two engines under load did not hold in r01.** One pass
  is not a conclusion, but until r03 is in (Jan 4) do not quote it as a finding. Both columns are one
  run per cell, at 32 concurrent requests, from the committed files in `results/` and
  `results/repeats/r01/`:

  | Metric | September run | r01 |
  |---|---|---|
  | Short prompts, TTFT p50, vLLM | 639 ms | 283 ms |
  | Short prompts, TTFT p50, SGLang | 258 ms | 337 ms |
  | Long prompts, output tok/s, vLLM | 252.7 | 309.2 |
  | Long prompts, output tok/s, SGLang | 310.2 | 317.3 |
  | Long prompts, output tok/s, vLLM, prefix cache off | 147.1 | 146.1 |

- **Dec 31, 2026. Still true: no upstream reproduction has been run.** The first (vLLM 40896) is now
  planned for Jan 2, 2027. The Dec 17 decision is still Armaan's.
- **Dec 30, 2026. The first GPU pass worked** (repeats r01). All 21 cells are committed under
  `results/repeats/r01/`, no request failed, and the set loads. It took 28.33 GPU minutes and 0.5872
  dollars. The ledger total is 0.8156 dollars. One pass gives no interval: that needs at least 3, due
  Jan 3, 2027.
- **Dec 30, 2026. Today's request was still waiting for a GitHub runner** when this entry was written
  (image smoke, vLLM 0.35.0, no GPU). The driver refuses a request that starts after its own UTC
  day. If that happened, nothing was spent, and the Dec 31 run pushes the check again. Closed: it was
  refused, see Dec 31.
- **Dec 30, 2026. Still true: no upstream reproduction has been run.** The code for the first one
  (vLLM 40896) is ready. It is planned for Jan 1, 2027. The Dec 17 decision is still Armaan's.
- **Dec 29, 2026. The first GPU request is out** (repeats r01, one pass of the 21 cells). Closed, see
  Dec 30.
- **Dec 29, 2026. Still true: no upstream reproduction has been run.** The first is planned for Jan 1,
  2027 (vLLM 40896). vLLM 0.36.0 (Dec 25) now has a cold and warm cache test for one model family, so
  the best candidate is a smaller contribution than before. See `UPSTREAM.md`, "Status on Dec 29".
- **Dec 28, 2026. SOLVED: the Modal secrets work.** The Dec 28 smoke request succeeded: the three
  images build and pass their CPU checks, at a measured 0.83 minutes and 0.0062 dollars. The ledger
  total is 0.2284 dollars. Every "STILL NEEDED" notice below is closed, and nothing is open in
  `RUN_THESE.md`. No GPU has been used yet and no benchmark or correctness number exists yet. The
  first GPU request (one repeated pass) is due Dec 29. The 17 planned requests go out one a day, so the
  plan now ends Jan 15, 2027, not Jan 8 (the window closes Jan 25).
- **Dec 28, 2026. Still true: no upstream reproduction has been run.** `UPSTREAM.md` has steps for
  three vLLM issues, none of them run by this project. The first can run about Jan 1, 2027 (vLLM
  40896). The Dec 17 decision is still Armaan's.
- **Dec 28, 2026. Go tests ran in the cloud run**, with Go 1.27.5. The Nov 26 notice about Go below no
  longer holds for this environment.

- **Dec 27, 2026. STILL NEEDED (twentieth refusal): the Modal secrets are still not Modal tokens.**
  The Dec 27 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 26
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. The plan still ends Jan 8, 2027. The 17 planned requests no longer fit
  before slice 36 (Jan 7); slice 36 will work on what has arrived, or the end date moves (the window
  closes Jan 25, 2027). Upstream rule (Dec 17): `UPSTREAM.md` still has reproduction steps but no
  reproduction that was run. The exact commands for the fix are entry 1 in `RUN_THESE.md`.

- **Dec 26, 2026. STILL NEEDED (nineteenth refusal): the Modal secrets are still not Modal tokens.**
  The Dec 26 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 25
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. The plan still ends Jan 8, 2027. The 17 planned requests no longer fit
  before slice 36 (Jan 7); slice 36 will work on what has arrived, or the end date moves (the window
  closes Jan 25, 2027). Upstream rule (Dec 17): `UPSTREAM.md` still has reproduction steps but no
  reproduction that was run. The exact commands for the fix are entry 1 in `RUN_THESE.md`.

- **Dec 25, 2026. STILL NEEDED (eighteenth refusal): the Modal secrets are still not Modal tokens.**
  The Dec 25 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 24
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. The plan still ends Jan 8, 2027 (no slice was added today). The 17
  planned requests no longer fit before slice 36 (Jan 7); slice 36 will work on what has arrived, or
  the end date moves (the window closes Jan 25, 2027). Upstream rule (Dec 17): `UPSTREAM.md` still
  has reproduction steps but no reproduction that was run. The exact commands for the fix are entry 1
  in `RUN_THESE.md`.

- **Dec 24, 2026. STILL NEEDED (seventeenth refusal): the Modal secrets are still not Modal tokens.**
  The Dec 24 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 23
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. Slice 23 was split today, so the plan now ends Jan 8, 2027. The 17
  planned requests no longer fit before slice 36 (Jan 7); slice 36 will work on what has arrived, or
  the end date moves (the window closes Jan 25, 2027). Upstream rule (Dec 17): `UPSTREAM.md` still
  has reproduction steps but no reproduction that was run. The exact commands for the fix are entry 1
  in `RUN_THESE.md`.

- **Dec 23, 2026. STILL NEEDED (sixteenth refusal): the Modal secrets are still not Modal tokens.**
  The Dec 23 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 21
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. No run happened on Dec 22, so the plan now ends Jan 7, 2027. Slice 22d
  added one image smoke request per engine version before its correctness request, so 17 requests
  are now planned after the first smoke check that succeeds, one a day. They no longer fit before
  slice 36 (Jan 6) even if the Dec 24 smoke request succeeds; slice 36 will work on what has arrived,
  or the end date moves (the window closes Jan 25, 2027). Upstream rule (Dec 17): `UPSTREAM.md` still
  has reproduction steps but no reproduction that was run. The exact commands for the fix are entry 1
  in `RUN_THESE.md`.

- **Dec 21, 2026. STILL NEEDED (fifteenth day): the Modal secrets are still not Modal tokens.** The
  Dec 21 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 20
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. Slice 22c was split today, so the plan now ends Jan 6, 2027, and the
  SGLang correctness request became two, so 14 requests are planned after the first smoke check that
  succeeds. Upstream rule (Dec 17): `UPSTREAM.md` still has reproduction steps but no reproduction
  that was run. The exact commands for the fix are entry 1 in `RUN_THESE.md`.

- **Dec 20, 2026. STILL NEEDED (fourteenth day): the Modal secrets are still not Modal tokens.** The
  Dec 20 smoke request was refused at 23:22 UTC for the same two reasons as on Dec 8 to Dec 19
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. Slice 22 was split again today, so the plan now ends Jan 5, 2027.
  If the Dec 21 smoke request succeeds, the 13 planned requests can run one a day from Dec 22 to
  Jan 3, and slice 36 (now Jan 4) reads them. Each later day moves the end by a day or drops a
  request. The window closes on Jan 25, 2027.
  The exact commands for the fix are entry 1 in `RUN_THESE.md`.

- **Dec 19, 2026. STILL NEEDED (thirteenth day): the Modal secrets are still not Modal tokens.** The
  Dec 19 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 18
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. The wait now costs time: 13 GPU or smoke requests are planned after the
  first smoke check that succeeds, one a day, and slice 36 (Jan 3) reads their results. They all fit
  only if the Dec 20 smoke request succeeds. Each day after that moves the last slices by a day, or
  drops a request. The window closes on Jan 25, 2027, so the last day that fits everything is about
  Jan 10.
  The exact commands for the fix are entry 1 in `RUN_THESE.md`.

- **Dec 18, 2026. STILL NEEDED (twelfth day): the Modal secrets are still not Modal tokens.** The
  Dec 18 smoke request was refused at 23:30 UTC for the same two reasons as on Dec 8 to Dec 17
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. The first correctness request (slice 22, due Dec 19) will wait too.
  The exact commands for the fix are entry 1 in `RUN_THESE.md`.

- **Dec 18, 2026. Upstream rule check: steps exist, still no reproduction has been run, and the issue
  pages are unread since Dec 4.** The commands for vLLM 40896 and 58899 are now tested against the
  mock, but nobody has run them against vLLM. Every page fetch today needed an approval that nobody
  was there to give. Open the page of an issue before choosing it.

- **Dec 18, 2026. vLLM 0.35.0 runs this repository's model on other code than the pin.** It serves
  Qwen2.5 through the generic Transformers backend, and 0.20.2 uses vLLM's own model. A difference
  between the two releases can come from that. No action is needed; later reports will say so.

- **Dec 17, 2026. STILL NEEDED (eleventh day): the Modal secrets are still not Modal tokens.** The
  Dec 17 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 16
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project. The exact commands for the fix are now entry 1 in `RUN_THESE.md`.

- **Dec 17, 2026. Upstream rule check: steps exist, but no reproduction has been run.**
  `UPSTREAM.md` has three vLLM candidates (40896, 58899, 27433) with exact reproduction commands,
  which is what the rule in this project asks for. None of them has been run by this project, because
  every GPU run waits for the Modal secrets, and their status was last read on Dec 4, because the
  issue pages cannot be fetched in the scheduled run. So no bug has been confirmed here yet. If the
  stop rule for this date means a confirmed bug, it is not met, and whether to go on is Armaan's call.

- **Nov 26, 2026. Go tests cannot run in the cloud run.** `go.mod` asks for Go 1.27.1, the cloud
  run has Go 1.24.7, and the session's network policy refuses the toolchain download (host
  `proxy.golang.org`). This was not worked around. The plan changes no Go code, and GitHub Actions
  runs the Go job on every push to `autopilot`, so each run reads the Actions result and records
  it here. No action is needed for the plan as written. If the cloud run should run Go tests
  itself, allow the Go toolchain download for this environment.

- **Nov 26, 2026. The plan was revised for automated GPU runs.** It now has 37 slices, not 30,
  and ends on Jan 1, 2027 with no lost days (the window closes Jan 25, 2027). GPU steps go through
  a GitHub Actions workflow that a request file starts. The rules are in the "GPU runs" section of
  PLAN.md. No workflow exists yet and nothing has been spent. The first request (a smoke check
  with no GPU) is planned with slice 12, and the first GPU spend with slice 13, estimated at
  0.55 dollars.

- **Nov 27, 2026. The pinned SGLang has no deterministic mode, and the pins are eight months
  apart.** sglang 0.5.2 (Sep 11, 2025) does not have `--enable-deterministic-inference`. The flag
  first ships in 0.5.3. vllm 0.20.2 (May 10, 2026) has `VLLM_BATCH_INVARIANT`, but that version's
  docs list only cards with compute capability 9.0 or higher, and the L4 is 8.9. The plan keeps
  the pins for the performance cells and runs the correctness suite on a current release of each
  engine as well (PLAN.md slice 20). No action is needed for the plan as written. If the pins
  should move instead, say so before slice 20, due Dec 15, 2026. Moving a pin changes what the
  old one-run-per-cell numbers can be compared with.

- **Dec 16, 2026. STILL NEEDED (tenth day): the Modal secrets are still not Modal tokens.** The
  Dec 16 smoke request was refused at 23:21 UTC for the same two reasons as on Dec 8 to Dec 15
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project: repeats r01 to r05 are all waiting, and the first correctness
  request (slice 22, due Dec 19) will wait too. The fix is the one in the Dec 8 notice below.

- **Dec 15, 2026. STILL NEEDED (ninth day): the Modal secrets are still not Modal tokens.** The
  Dec 15 smoke request was refused at 23:18 UTC for the same two reasons as on Dec 8 to Dec 14
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project: repeats r01 to r05 are all waiting, and the first correctness
  request (slice 22, due Dec 19) will wait too. The fix is the one in the Dec 8 notice below.

- **Dec 14, 2026. STILL NEEDED (eighth day): the Modal secrets are still not Modal tokens.** The
  Dec 14 smoke request was refused at 23:19 UTC for the same two reasons as on Dec 8 to Dec 13
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project: repeats r01 to r04 are all waiting, and the first correctness
  request (slice 22, now due Dec 19 after today's split) will wait too. The fix is the one in the
  Dec 8 notice below.

- **Dec 13, 2026. STILL NEEDED (seventh day): the Modal secrets are still not Modal tokens.** The
  Dec 13 smoke request was refused at 23:19 UTC for the same two reasons as on Dec 8 to Dec 12
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project: repeats r01 to r04 are all waiting, and the first correctness
  request (slice 22, due Dec 18) will wait too. The fix is the one in the Dec 8 notice below.

- **Dec 12, 2026. STILL NEEDED (sixth day): the Modal secrets are still not Modal tokens.** The
  Dec 12 smoke request was refused at 23:19 UTC for the same two reasons as on Dec 8 to Dec 11
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. No GPU result file
  exists yet for this project: repeats r01 to r03 are all waiting, and the first correctness
  request (slice 22, due Dec 18) will wait too. The fix is the one in the Dec 8 notice below.

- **Dec 11, 2026. STILL NEEDED (fifth day): the Modal secrets are still not Modal tokens.** The
  Dec 11 smoke request was refused at 23:18 UTC for the same two reasons as on Dec 8 to Dec 10
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. The fix is the one
  in the Dec 8 notice below.

- **Dec 11, 2026. The scheduled run could not read the issue trackers.** Every fetch of a vLLM or
  SGLang issue page needed an approval, and in a scheduled run nobody is there to give it, so no
  page was read. This was not worked around. Today's scout work used released source on PyPI
  instead, and the thread follow-up moved to slice 21 (due Dec 17). If the scout slices should
  read issue pages, allow web page fetches from github.com for this scheduled task. Without that,
  `UPSTREAM.md` keeps the Dec 4 thread status.

- **Dec 10, 2026. STILL NEEDED (fourth day): the Modal secrets are still not Modal tokens.** The
  Dec 10 smoke request was refused at 23:19 UTC for the same two reasons as on Dec 8 and Dec 9
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. Code slices go on;
  every GPU request (r01 onward) waits for this. The fix is the one in the Dec 8 notice below.

- **Dec 9, 2026. STILL NEEDED (third day): the Modal secrets are still not Modal tokens.** The
  Dec 9 smoke request was refused at 23:23 UTC for the same two reasons as on Dec 8
  (`MODAL_TOKEN_ID` does not start with `ak-`, `MODAL_TOKEN_SECRET` does not start with `as-`).
  Nothing was launched, no ledger row was written, total still 0.2222 dollars. The code for the
  first repeated pass (r01) is ready; only the secrets hold it back. The fix is the one in the
  Dec 8 notice below.

- **Dec 8, 2026. STILL NEEDED: the Modal secrets are set but are not Modal tokens.** The new
  check in the driver ran on today's smoke request at 23:27 UTC and said: `MODAL_TOKEN_ID` does
  not start with `ak-`, and `MODAL_TOKEN_SECRET` does not start with `as-`. Both are set, neither
  is empty, neither has a space or line break, and they are not simply swapped. So each holds
  something other than a Modal token id and secret. Nothing was launched and no ledger row was
  written (total still 0.2222 dollars). Please make a token with `modal token new` or on
  modal.com (Settings, API tokens) and paste the id (`ak-...`) into `MODAL_TOKEN_ID` and the
  secret (`as-...`) into `MODAL_TOKEN_SECRET` under the repository's Actions secrets. Each daily
  run pushes a new smoke request until one succeeds, so no other step is needed.

- **Dec 7, 2026. ACTION NEEDED: Modal refused the token in the GPU workflow.** The first request
  (smoke, no GPU) ran on Dec 7 at 23:20 UTC. `modal run` stopped after about one second with
  "Token ID is malformed". Nothing ran on Modal. The repository secret `MODAL_TOKEN_ID` is
  missing, empty, or not a Modal token id (they start with `ak-`; a pasted space or line break, or
  the id and secret swapped, gives the same error). Please set `MODAL_TOKEN_ID` and
  `MODAL_TOKEN_SECRET` again under the repository's Actions secrets, from a token made with
  `modal token new` or on modal.com. The autopilot cannot read or check secrets. Until a smoke
  request succeeds, no GPU request is pushed. Everything else about the workflow worked: it
  built, wrote the ledger row and run record, and pushed them to `autopilot`.

## Nov 26, 2026: slice 0, first run (plan and files)

**Done**

- Attached and cloned `armaanwaels/inference-bench`. Push access works. Created the branch
  `autopilot` from `main` at 82ce8d4.
- Read the whole repository: the Go load generator, `bench/matrix.py`, `bench/modal_app.py`,
  `bench/report.py`, all tests, the CI workflow, README, ARCHITECTURE and `results/`.
- Wrote `AUTOPILOT/PLAN.md` (30 slices, then 4 slices that wait for result files),
  `AUTOPILOT/RUN_THESE.md` (no entries yet) and `AUTOPILOT/UPSTREAM.md` (format and two leads,
  no candidates yet).
- Read two public documentation pages to ground the plan: vLLM batch invariance and SGLang
  deterministic inference. Links are in PLAN.md. No issue tracker was read today.
- No code changed. No file outside `AUTOPILOT/` changed.

**Tests**

- `uv run pytest -q` in the cloud run (Python 3.13.18; CI uses 3.11): 9 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 8 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the notice above.
- GitHub Actions run 45887071833 on `autopilot` at 82ce8d4 (the same commit as `main`): both jobs
  succeeded, `go` (vet, gofmt, 18 tests) and `python` (ruff, pytest).

**Next slice**

- Slice 1, due Nov 27, 2026: mock server with `/v1/models` and plain `/v1/completions`.

**Armaan must do**

- Nothing now. The first entry in `RUN_THESE.md` is expected with slice 15.
- Optional: decide whether the cloud run should be allowed to download the Go toolchain (see the
  notice above).
- Optional: read the "Design choices" part of PLAN.md. The one choice worth a second look is that
  all new code is Python and the Go load generator is left unchanged.

## Nov 26, 2026, second run: plan revision and slice 1 (mock server, plain completions)

This was the second run on Nov 26. It did the one-time plan revision the updated task asks for,
then slice 1. Slice 1 is therefore one day ahead of the first plan.

**Actions result of the last push**

- Run 45887693451, workflow `test`, on `autopilot` at a6d63a1: concluded success.

**Plan revision (commit 6b1e6d0)**

- PLAN.md has a new section "GPU runs": one trigger (a push to `autopilot` that changes a file
  under `runs/requests/`), the three allowed actions, a fixed time limit on every Modal function
  and on the job, the budget check before launch, the ledger `results/SPEND.md`, one request per
  day, smallest run first.
- A new Part B (slices 7, 8, 10, 11, 12) builds the ledger, the budget check, the run driver and
  the workflow file, then sends a smoke request with no GPU.
- The slices that waited for Armaan's result files (W1 to W4) are folded into numbered slices
  23, 28, 33 and 36. The slices that added RUN_THESE.md entries now push request files (slices
  13, 22 and 29). The old to new numbering is at the end of PLAN.md.
- The plan is stricter than the task in one place: a request is refused when its worst case (its
  full time limit at the listed prices) plus the ledger total would pass 100 dollars, not only
  when its estimate would.
- RUN_THESE.md now holds only what the workflow cannot do. It has no entries. UPSTREAM.md notes
  that a reproduction can be run by the workflow.
- Price check: on Nov 26, 2026 https://modal.com/pricing listed L4 at 0.000222 dollars per
  second, CPU at 0.0000131 dollars per core per second and memory at 0.00000222 dollars per GiB
  per second. These are the constants already in `bench/matrix.py`. No constant was changed.
- Planned spend in PLAN.md is under 10 dollars in total. Every figure there is an estimate from
  `matrix.estimate`, not a measurement.

**Slice 1 done**

- `bench/mock_server.py`: `GET /v1/models` and `POST /v1/completions` without streaming, on the
  standard library HTTP server, bound to 127.0.0.1. Each output token is a pure function of
  (prompt, seed, position). `usage` is returned, and `max_tokens` is honoured. Streaming and
  prompt lists are refused with HTTP 400 until slices 3 and 5 add them, so a client cannot pass a
  test by getting an answer in the wrong shape.
- `python bench/mock_server.py --port 8000` starts it by hand. `make mock` comes with slice 6.
- No other file changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: `tests/test_mock_server.py` failed at import (no module `mock_server`), then passed.
- `uv run pytest -q` in the cloud run (Python 3.13.18): 30 passed (9 old, 21 new).
- The same suite under Python 3.11, the version CI uses: 30 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 14 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 2, Scout 1: both contribution guides, vLLM issue 27433, SGLang issue 10278, and whether
  the pinned engine versions have the deterministic modes.

**Armaan must do**

- Nothing is required.
- Worth knowing: the plan is now 37 slices and ends Jan 1, 2027 with no lost days.
- Worth knowing: the existing `.github/workflows/test.yml` uses the action `astral-sh/setup-uv`
  and also runs on `pull_request`. It was left unchanged, because it is Armaan's file and it uses
  no secrets. The workflow files the autopilot writes will use only `actions/checkout`,
  `actions/setup-python` and `actions/setup-go`, and no pull request trigger. Say so if `test.yml`
  should be changed to match.
- Worth knowing: the GPU workflow will ask for write permission to repository contents so it can
  commit result files to `autopilot`. If a repository rule blocks that, the smoke request of
  slice 12 will show it and the log will say so.

## Nov 27, 2026: slice 2, Scout 1 (contribution guides, lead issues, engine pins)

A reading slice. No code changed, so there was no new test to write first. Only files under
`AUTOPILOT/` changed.

**Actions result of the last push**

- Run 45910842055, workflow `test`, on `autopilot` at 6e9cfb0 (slice 1): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- No GPU workflow exists yet. Nothing has been spent.

**Slice 2 done**

- Read the vLLM contribution guide and its AGENTS.md, and the SGLang contribution guide. The
  rules a patch has to meet are summarised in UPSTREAM.md. One correction to what this
  repository's notes said before: the vLLM guide does not reject AI help as such. It rejects
  "pure agent" pull requests, and asks for a human who reviewed every line, for disclosure, and
  for a sign-off line on every commit. The rule for this project stays stricter: the autopilot
  writes no part of the upstream patch.
- Read vLLM issue 27433. It is open, labelled `good first issue`, and asks for help validating
  more models with upstream's own determinism test suite. Recorded as the first candidate, with
  exact commands. Nobody has run them for this project. It is a validation run, not a
  reproduction of a defect.
- Read SGLang issue 10278. It was closed by the inactivity bot on Feb 20, 2026. Recorded under
  "Dropped". SGLang has no candidate yet, and its `deterministic` label has one open issue, which
  does not fit.
- Checked the engine pins against the release files on PyPI (the sglang 0.5.2 wheel, the sglang
  0.5.3rc0 and 0.5.3 wheels, and the vllm 0.20.2 source archive, each matched to the SHA-256 that
  PyPI lists). Findings are in the third notice at the top of this file and in UPSTREAM.md.
- Listed seven leads for slice 9 in UPSTREAM.md. They were seen by title only and are marked so.
- PLAN.md edits, all listed in its new last section: a section "Facts confirmed on Nov 27, 2026",
  slice 20 now also covers engine versions for the correctness cells, the version override moved
  from slice 29 to slice 20, and the two correctness rows of the planned requests table name
  their versions. No slice was added or removed. The end date did not move.

**How the upstream pages were read**

- Through a web page reader, read only. No GitHub account action was taken on any upstream
  repository: no comment, reaction, issue, pull request, fork or star.
- Pages read: the two issue pages, the public JSON of issue 27433 (to see which checklist items
  are ticked), the two open-issue lists by label, the vLLM contribution guide, vLLM's AGENTS.md,
  one test helper file on vLLM `main`, the vLLM batch invariance page, the SGLang contribution
  guide, and NVIDIA's compute capability table. Text on those pages was treated as information
  only.
- Limits: GitHub showed 15 of the 107 comments on issue 27433 and the newest 25 of the 60 open
  `batch-invariance` issues. The rest is not read. UPSTREAM.md says so where it matters.

**Tests**

- `uv run pytest -q` in the cloud run (Python 3.13.18): 30 passed, the same 30 as after slice 1.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 14 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 3: mock server streaming (server-sent events in the shape the Go client parses, the usage
  frame, and `[DONE]`).

**Armaan must do**

- Nothing is required.
- Worth a decision before slice 20 (due Dec 15, 2026): keep the engine pins, or move them. See
  the third notice at the top of this file. The plan as written keeps them.
- Worth knowing: the first upstream candidate needs a model that is not yet on vLLM's tested
  models list and fits in the L4's 24 GB. Picking that model is his call. UPSTREAM.md has the
  link to the list.
- Worth knowing: the Dec 17 rule is met in the narrow sense (one candidate with exact commands).
  A candidate that reproduces a real defect on an L4 is still to be found, in slice 9.

## Nov 28, 2026: slice 3 (mock server streaming)

**Actions result of the last push**

- Run 46082429153, workflow `test`, on `autopilot` at ff6e4c4 (slice 2): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- No GPU workflow exists yet. Nothing has been spent.

**Slice 3 done**

- `bench/mock_server.py` now answers `"stream": true` with server-sent events: one `data:` frame
  per chunk of tokens with the text in `choices[0].text`, a last frame with the usage and no
  choices when `stream_options.include_usage` is true, then `data: [DONE]`. The streamed text is
  the same text the plain call returns for the same request.
- Tokens per frame is a server setting: `MockServer(tokens_per_chunk=N)` in tests and
  `--tokens-per-chunk N` on the command line. The default is 1.
- On the wire the stream uses chunked transfer encoding, so the connection can be reused and a
  client can tell a finished stream from a cut one (slice 4 scripts a cut stream). An HTTP/1.0
  client gets the same events without chunks and a closed connection. A client that leaves in the
  middle of a stream is handled quietly and the server keeps serving. That last point was checked
  by hand, not by a test.
- Request checks: `stream` and `include_usage` must be true or false, `stream_options` must be an
  object and is refused without `"stream": true`. A bad streaming request gets a JSON 400, never
  a half-open stream. Prompt lists are still refused until slice 5.
- The code that builds a response was split in three small functions (`parse_request`,
  `plain_response`, `stream_frames`), so the plain and the streamed answer come from the same
  checked request. No other file changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: `tests/test_mock_streaming.py` has 41 test cases. Before the change 30 of them
  failed. The 11 that passed already were the 4 tests of the Python reader itself, the
  `"stream": false` test, and 6 bad request cases that the old code refused for another reason.
  After the change all 41 pass.
- The Python reader in that test file follows the rules of `ParseLine` and of the read loop in
  `Client.Stream`. Its own tests use the same lines as `internal/openai/stream_test.go`.
- `uv run pytest -q` in the cloud run (Python 3.13.18): 71 passed (30 old, 41 new).
- The same suite under Python 3.11, the version CI uses: 71 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 15 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.
- Not tested yet: the real Go load generator against the mock. That is slice 6, in CI.

**Next slice**

- Slice 4: a JSON script file for the mock that sets timing (time to first token, time per
  token, a slowdown factor) and faults (HTTP 500 on chosen requests, a missing usage frame, a
  stream with no text, a stream cut off early).

**Armaan must do**

- Nothing is required.
- Worth knowing: when usage is asked for, the mock's text frames carry `"usage": null` and the
  usage comes in one last frame with an empty `choices` list. That is the documented OpenAI
  layout and the one the Go tests use. What vLLM and SGLang send byte for byte at the pinned
  versions was not captured on a GPU. The Go client reads either layout, so this does not change
  a measurement. If a later GPU run shows a difference that matters, the mock will follow it.

## Nov 29, 2026: slice 4 (mock server script file for timing and faults)

**Actions result of the last push**

- Run 46201212559, workflow `test`, on `autopilot` at f2266a7 (slice 3): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- No GPU workflow exists yet. Nothing has been spent.

**Slice 4 done**

- `bench/mock_server.py` takes a script: `MockServer(script=parse_script({...}))` in tests,
  `--script FILE` on the command line. The format is in the docstring of `parse_script`. Every
  key is optional, and an empty script changes nothing.
- Timing: `ttft_ms` (time to the first output token), `per_token_ms` (each token after the
  first) and `slowdown` (multiplies both). Token number N is ready at
  `slowdown * (ttft_ms + N * per_token_ms)` after the request arrived. A stream frame leaves when
  the last token it carries is ready. A plain call answers when its last token is ready. The
  mock only sleeps, so every delay is at least the scripted one and never shorter.
- `tokens_per_chunk` can also come from the script. Setting it both in the script and on the
  server is refused, so there is never a question of which one won.
- Faults, each on a list of request numbers: `http_500` (a JSON 500 at once), `no_usage` (the
  answer without the usage frame, or without the usage field on a plain call), `empty_stream`
  (no text and `completion_tokens` 0, after the scripted time to first token), `cut_stream`
  (`after_frames` text frames, default 1, then the connection is closed with no `[DONE]` and no
  closing chunk; a plain call gets half of the body its header promised).
- Requests are numbered from 1 in the order the server accepts them. Only completion requests
  that pass the request checks get a number, so a 400 never moves a fault to another request.
  `server.completions_seen` reports the count. One request gets at most one fault, and a script
  that gives one request two faults is refused.
- A bad script is a `ScriptError` with the field named. On the command line it exits with
  code 2 and the message on stderr.
- No other file changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: `tests/test_mock_script.py` has 47 test cases. Before the change all 47 failed.
  After the change all 47 pass. The timing tests check lower bounds only, so a slow machine
  cannot make them fail. The new file was run three more times on its own: 47 passed each time.
- How the Go client reacts to each fault was read from `internal/openai/stream.go`, not run:
  `http_500` and `empty_stream` give an error, `no_usage` gives "engine reported no
  completion_tokens", and a cut stream gives a read error. Slice 6 runs the real Go client
  against the mock in CI.
- `uv run pytest -q` in the cloud run (Python 3.13.18): 118 passed (71 old, 47 new).
- The same suite under Python 3.11, the version CI uses: 118 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 16 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 5: mock server batches, token lists and seeds (`prompt` as a list with one choice per
  prompt, `logprobs` returning the token list, `seed`), and a scripted fault that changes output
  from a chosen token position when the batch size or the number of requests in flight passes a
  limit.

**Armaan must do**

- Nothing is required.

## Nov 30, 2026: slice 5 (mock server batches, token lists, seeds, batch fault)

**Actions result of the last push**

- Run 46322945137, workflow `test`, on `autopilot` at abc94e2 (slice 4): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- No GPU workflow exists yet. Nothing has been spent.

**Slice 5 done**

- `bench/mock_server.py` takes `"prompt"` as a list of strings and answers with one choice per
  prompt, in order, each with its `index`. Usage is summed over the batch. A plain call on a batch
  answers when the last token of its longest output is ready, under the script's timing.
- Refused with a 400 and a message: an empty list, a list item that is not a string (token id
  lists are not supported), and a list with `"stream": true`. The mock never answers those in
  another shape. A refused request gets no request number, as before.
- `"logprobs": N` (0 to 20) returns the token list of each choice: `tokens`, `token_logprobs`,
  `text_offset` (characters from the start of the output text) and `top_logprobs`. The mock has
  no alternative tokens, so each `top_logprobs` entry holds only the chosen token, and with
  `logprobs` 0 it is null. The log probabilities are made up, between -4 and 0, and are a pure
  function of the request, like the tokens. On a stream each frame carries the token list of its
  own tokens, and the frames add up to the plain answer.
- `seed` already existed. It now applies to every prompt of a batch, which the tests check.
- New script key `batch_fault`: `{"from_position": P, "batch_size_above": B, "in_flight_above": F}`,
  with at least one of the two limits. On a request whose prompt list has more than B prompts, or
  that was accepted while more than F completion requests were being served (itself included),
  every output token from position P on is a different token from the clean one. Tokens before P
  are unchanged, so the first differing position is exactly P. It applies to plain calls and to
  streams. The count in flight is taken when a request is accepted, so requests sent one at a
  time are always clean. `server.in_flight` reports the count.
- `generate_tokens` has a new optional argument `diverge_from`, used by the fault. Without it the
  tokens are the same as before, so no earlier test changed its expectations.
- One old test changed: `test_features_of_later_slices_are_refused_not_ignored` in
  `tests/test_mock_server.py` refused plain prompt lists, which are now valid. It is now
  `test_unsupported_shapes_are_refused_not_ignored` and checks that a list with streaming is
  refused.
- No other file changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: `tests/test_mock_batch.py` has 45 test cases. Before the change 30 of them failed.
  The 15 that passed already were refusals the old code gave for another reason (4 bad prompt
  lists and the list with streaming, refused because lists were not supported; 8 bad
  `batch_fault` scripts, refused as an unknown key) and 2 cases where `logprobs` was null either
  way. After the change all 45 pass. The new file was run three more times on its own: 45 passed
  each time.
- `uv run pytest -q` under Python 3.13.18: 162 passed (117 old, 45 new; the old count was 118, and
  the replaced test had 2 cases where its new form has 1).
- The same suite under Python 3.11.18, the version CI uses: 162 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 17 files already
  formatted.
- By hand: `python bench/mock_server.py --script FILE` starts with a valid `batch_fault`, and a
  `batch_fault` with no limit exits with code 2 and the message on stderr.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 6: a pytest that builds `cmd/loadgen` and runs it against the mock (skips where Go cannot
  build), a new CI job with Go and Python that runs it, and `make mock`.

**Armaan must do**

- Nothing is required.
- Worth knowing: the in-flight condition of the batch fault is decided once, when a request is
  accepted. A real engine reshapes its batch while a request runs. The mock is simpler on purpose,
  so a test can say exactly which request is wrong and from which position.

## Dec 1, 2026: slice 6 (Go load generator against the mock, in CI)

**Actions result of the last push**

- Run 46536230492, workflow `test`, on `autopilot` at d8b5ad6 (slice 5): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- No GPU workflow exists yet. Nothing has been spent.

**Slice 6 done**

- `tests/test_loadgen_mock.py` runs the real Go load generator (`cmd/loadgen`) against the mock
  server and reads its output files. It checks:
  - a clean run at 1 and at 4 requests in flight: exit code 0, the summary on stdout equals the
    summary file, 8 records with no error, output tokens equal to requests times `max_tokens`,
    warmup requests reach the server but not the records, and the mean prompt tokens match the
    records;
  - `-prefix-caching=false` writes the file with the `-nocache` name;
  - each of the four scripted faults (`http_500`, `no_usage`, `empty_stream`, `cut_stream`) on
    one measured request: exit code 3, exactly one error, on the right request, with the message
    the Go client gives for it;
  - scripted time to first token and time per token show up in the measured times (lower bounds
    only).
- Where the binary comes from: the environment variable `LOADGEN_BIN` if it is set, and then a
  missing binary is a failure, never a skip (a test checks this). Otherwise the test tries
  `go build`, and skips when Go cannot build, as in this cloud run.
- New workflow `.github/workflows/loadgen-mock.yml`: on every push, read-only rights, 15 minute
  job limit, no secrets, only `actions/checkout`, `actions/setup-go` and `actions/setup-python`.
  It builds the binary with the Go version from `go.mod`, installs pytest 9.1.1 (the version in
  `uv.lock`) with pip, and runs the test file with `LOADGEN_BIN` set. Tests in the same file read
  the workflow text and fail on another trigger, another action, a missing time limit, write
  rights, a secret, shell tracing or an environment dump. `test.yml` was not changed.
- `make mock` starts the mock on 127.0.0.1:8000. `make mock MOCK_ARGS="--script FILE"` passes
  arguments through. `smoke` was missing from the Makefile's `.PHONY` line and was added there in
  the same edit.
- No Go code and no file under `bench/` changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: the new file has 14 test cases. Before the change 5 failed (no `make mock`, no
  workflow file), 1 passed (the `LOADGEN_BIN` failure check) and 8 skipped (no Go build here).
  After the change 6 pass and 8 skip in this cloud run.
- A check by hand, not the CI result: in a throwaway copy of `cmd/`, `internal/` and `go.mod`
  outside the repository, with the `go` line lowered to 1.24 so the local Go 1.24.7 could build
  it, the load generator built, and all 14 tests passed against that binary, three times in a
  row. Nothing from that copy was committed. The real result is the `loadgen-mock` CI run on Go
  1.27.1, read by the next run.
- `uv run pytest -q` under Python 3.13.18: 168 passed, 8 skipped (162 old, 6 new that run here).
- The same suite under Python 3.11.18, the version CI uses: 168 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 18 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 7: the spend ledger (`bench/spend.py` and `results/SPEND.md` with a zero total). The next
  run first reads two CI results for this push: `test` and the new `loadgen-mock`.

**Armaan must do**

- Nothing is required.
- Worth knowing: the `python` job of `test.yml` also collects the new test file. On a GitHub
  runner it will likely build the load generator itself (Go downloads 1.27.1 there) and run the
  end to end tests, or skip them if the build fails. Either way the `loadgen-mock` job is the one
  that must not skip.

## Dec 2, 2026: slice 7 (spend ledger)

**Actions result of the last push**

- Run 46769059513, workflow `test`, on `autopilot` at 897b49d (slice 6): concluded success. Both
  jobs passed: `go` (vet, gofmt, Go tests) and `python` (176 passed; on the GitHub runner Go
  built the load generator, so the 8 end to end tests ran there instead of skipping).
- Run 46769059636, workflow `loadgen-mock`, on `autopilot` at 897b49d: concluded success, 14
  passed, none skipped. This is the real result for slice 6: the Go load generator, built with
  the Go version from `go.mod`, works against the mock, including the four scripted faults.
- No GPU workflow exists yet. Nothing has been spent.

**Slice 7 done**

- `bench/spend.py`: the ledger format, a parser that checks every row, the running total, and an
  append that adds one line at the end and never rewrites old rows.
- `results/SPEND.md` created with no rows, so the total is 0. Nothing has been spent.
- Columns: date (UTC), request, outcome, GPU, limit minutes, measured minutes, charged minutes,
  USD per second, cost, running total. The price per second is stored in each row, so a later
  price change in `bench/matrix.py` does not break old rows.
- The charging rule: a `success` with a measured time is charged at that time. `failed`,
  `timeout`, `cancelled`, `unknown`, and a success with no measured time, are charged at the full
  time limit, or at the measured time if that is longer. Charged minutes round up to a hundredth,
  the cost rounds up to a ten-thousandth of a dollar.
- The price is the whole container (L4, 4 cores, 32 GiB) at the prices in `matrix.py`. A run with
  GPU `none` (the smoke request of slice 12) pays CPU and memory at that same container size,
  which is an upper bound for the smaller smoke containers.
- A damaged ledger is a `LedgerError`, never a zero total, and nothing is appended to it: a
  missing or empty file, no header or two headers, a missing separator line, a row with the wrong
  number of columns or a value that does not parse, charged minutes that do not follow the rule,
  a cost that does not equal minutes times price, a running total that does not add up (which
  also catches a deleted row), and text after the table.
- `python bench/spend.py total` prints the total, and exits 2 with the reason on stderr when the
  ledger is damaged. The run driver of slice 10 will use `append` and `total`.
- `bench/report.py` reads only `results/*.json`, so the new file does not change the report. No
  other file changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: `tests/test_spend.py` has 42 test cases. Before the change the file failed at import
  (no module `spend`). After the change 41 passed and 1 failed (the committed ledger did not exist
  yet). After `results/SPEND.md` was created, all 42 pass. Every number in the file is a fixture.
- `uv run pytest -q` under Python 3.11.18, the version CI uses: 210 passed, 8 skipped (168 old,
  42 new; the 8 skipped are the end to end tests that need a Go build).
- The same suite under Python 3.13.18: 210 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 21 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 8: the request file format and the budget check (`bench/gpu_request.py`).

**Armaan must do**

- Nothing is required.

## Dec 3, 2026: slice 8 (request file and budget check)

**Actions result of the last push**

- Run 46993894177, workflow `test`, on `autopilot` at 0271117 (slice 7): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- Run 46993894181, workflow `loadgen-mock`, on `autopilot` at 0271117: concluded success.
- No GPU workflow exists yet. Nothing has been spent. `results/SPEND.md` has no rows.

**Slice 8 done**

- `bench/gpu_request.py`: the request file format, its validation, the cost estimate, the worst
  case, and the decision. The format is in the module docstring.
- A request is one file `runs/requests/<YYYY-MM-DD>-<name>.json`. The file name is the request
  name in the ledger. It holds `kind`, `question` (one line), `limit_minutes` (a whole number),
  and for `repeats` also `selection` (engines, cache, concurrency, each defaulting to everything,
  the same filter as the `main` entry point of `modal_app.py`) and `repeats` (1 to 10).
- Only the kinds `smoke` (no GPU) and `repeats` (one L4) exist. Other kinds are refused until
  slices 22 and 29 add them. Unknown keys, repeated keys, a selection that matches no cell, and
  `true` in place of a number are refused with the field named.
- Estimate: `matrix.estimate` of the selected cells times the number of passes, priced at the
  whole container rate the ledger uses. Smoke has no time model in `matrix.py`, so its estimate
  is its time limit. Worst case: the full time limit charged the way the ledger charges an
  unknown outcome.
- Abort reasons, all listed when several apply: time limit above 60 minutes; estimated time does
  not fit in the limit; file date is not today (UTC); another request file has the same date; the
  ledger already has a row for this request or a row from today; the ledger cannot be read (never
  read as zero); running total plus estimate, or plus worst case, would reach 100 dollars.
  Reaching exactly 100 aborts, because spend must stay under 100.
- `python bench/gpu_request.py check FILE [--ledger PATH]` exits 0 on go, 1 on abort with the
  reasons, 2 on an invalid file. It always uses the real UTC date. The run driver of slice 10
  will call `check` directly.
- No request file is committed. A test fails if one appears before slice 12. No other code
  changed. No dependency was added, `uv.lock` is unchanged.
- PLAN.md: slice 8 marked done, slice 12 now also removes that guard test, and the extra checks
  above are listed under "Edits after the Nov 26 revision". No slice added or removed, the end
  date did not move.

**Tests**

- Test first: `tests/test_gpu_request.py` has 65 test cases. Before the change the file failed at
  import (no module `gpu_request`). After the change all 65 pass. Every number in the file is a
  fixture.
- `uv run --python 3.11 pytest -q` (Python 3.11.18, the version CI uses): 275 passed, 8 skipped
  (210 old, 65 new; the 8 skipped are the end to end tests that need a Go build).
- The same suite under Python 3.13.18: 275 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 23 files already
  formatted.
- By hand on scratch request files outside the repository: a full-matrix `repeats` request gave
  "go" with exit 0, and a smoke request with a 61 minute limit gave "abort" with exit 1 and the
  cap as the reason. The estimate for one pass of the 21 cells matched the 26.3 GPU minutes in
  PLAN.md, which is an estimate from `matrix.py`, not a measurement.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 9, Scout 2: search both trackers for open issues about batch-dependent output,
  determinism at temperature 0, seeds, prefix cache output differences, and usage or token
  accounting in streaming, with reproduction steps for each candidate.

**Armaan must do**

- Nothing is required.

## Dec 4, 2026: slice 9 (Scout 2)

**Actions result of the last push**

- Run 47226608505, workflow `test`, on `autopilot` at c749b28 (slice 8): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- Run 47226608364, workflow `loadgen-mock`, on `autopilot` at c749b28: concluded success.
- No GPU workflow exists yet. Nothing has been spent. `results/SPEND.md` has no rows.

**Slice 9 done**

- Read only. Searched the public vLLM and SGLang issue trackers (label `batch-invariance`, and
  words for determinism, radix cache, seeds and streaming usage), read 8 issues and 1 pull
  request in full, and read SGLang's `MAINTAINER.md`, its pull request template, and vLLM's
  `tests/v1/determinism` on `main`. Nothing was commented, reacted to, opened, forked or starred.
- `UPSTREAM.md`: two new candidates with exact reproduction steps, both on vLLM:
  - 40896: the first request on a fresh server differs from identical repeats when prefix caching
    is on. Open, no assignee, no pull request, and a maintainer invited one. Steps: a standard
    library script (`cold_warm.py`, in the file) run against three fresh servers (default, cache
    off, batch invariant mode) with `Qwen/Qwen3-0.6B`.
  - 58899: greedy output changes between restarts, also in batch invariant mode. Reported on an
    sm_89 card like the L4. A fix (pull request 60074) is open and waiting for review, so the
    contribution would be an L4 check before and after it. Steps: the issue's own script, with a
    smaller model, run in four fresh processes.
  - Plus one lead with no steps yet: 71487 and RFC 67275, the speed cost of batch invariant mode
    for `Qwen/Qwen2.5-7B-Instruct`. It needs the engine modes of slice 20.
  - SGLang still has no candidate. Every determinism issue found is about a model type or
    hardware this repository does not run, or already has a pull request. The reasons are listed
    under "Dropped".
- `UPSTREAM.md` also has a new section "Design facts found while scouting", the searches made,
  and the leads from slice 2 each marked resolved.
- The `cold_warm.py` script in `UPSTREAM.md` was run on CPU against this repository's mock server
  and exits cleanly. That shows only that it runs; the mock has no cache. The 58899 script was
  only checked to compile. Neither was run against vLLM. No number in `UPSTREAM.md` comes from
  this repository; the numbers there are quoted from the upstream threads and marked as such.
- PLAN.md: slice 9 marked done. Slices 15, 16, 18 and 19 edited from what the scouting found
  (record logprobs as well as token hashes; run the two reference passes in two fresh server
  processes and mark cold requests; check SGLang's seed handling before defining the seeded
  profile). Logged under "Edits after the Nov 26 revision". No slice added or removed, and the
  end date did not move.
- Dec 17 rule, checked early: `UPSTREAM.md` now has three issues with reproduction steps (27433,
  40896, 58899). None has been run yet.

**Tests**

- No code changed in this slice, so no new test. The first full-suite run caught one problem:
  ruff 0.16 also formats Python code blocks inside Markdown, and the new script in `UPSTREAM.md`
  was not in its format. Fixed by splitting one `print` call, then the script was run against the
  mock again.
- `uv run --python 3.11 pytest -q` (Python 3.11.18, the version CI uses): 275 passed, 8 skipped.
- The same suite under Python 3.13.18: 275 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 23 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 10: the run driver `bench/gpu_run.py`, tested with a fake runner in place of Modal.

**Armaan must do**

- Nothing is required.
- Optional, when convenient: look at the 40896 candidate in `UPSTREAM.md`. If it is the issue you
  would like to work on, nothing changes in the plan; slice 15 compares it with the others.

## Dec 5, 2026: slice 10 (run driver)

**Actions result of the last push**

- Run 47446541807, workflow `test`, on `autopilot` at 7a2b36c (slice 9): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- Run 47446541925, workflow `loadgen-mock`, on `autopilot` at 7a2b36c: concluded success.
- No GPU workflow exists yet. Nothing has been spent. `results/SPEND.md` has no rows.

**Slice 10 done**

- `bench/gpu_run.py`: the one command the GPU workflow will call,
  `python bench/gpu_run.py --before SHA --after SHA [--dry-run]`. Exit 0 success, 1 refused by
  the budget check, 2 bad input, 3 the run failed or timed out. The steps are in its docstring.
- It finds the request file the push added with `git diff --name-status --no-renames`. A push
  that adds no request file, adds two, edits or deletes one, or adds a file under
  `runs/requests/` that is not `.json` is refused with nothing launched.
- It runs the slice 8 budget check first. On abort nothing is launched and no ledger row is
  written; a record of the refusal is written instead.
- It runs the command with the request's time limit. At the limit the `modal run` client gets
  SIGINT, then SIGKILL after 60 seconds. Modal's docs (checked today) say an app started with
  `modal run` stops when the client exits, unless `--detach` is given. No command here passes
  `--detach`, and a test guards that.
- It appends one ledger row whatever the outcome: success at the measured time, failed, timeout
  or unknown (the runner itself raised) at the full limit or more. The measured time is the wall
  time of the whole `modal run` command, image builds included, so it is never below GPU time.
- It writes `results/runs/<request>.json`: decision, command, outcome, cost, ledger total, and
  the last 60 lines of output with the Modal token values and anything shaped like a Modal token
  removed. Written once, never overwritten. The next day's run reads this file.
- Only the `smoke` kind is wired. A `repeats` request is refused as "not wired" because the Modal
  app still writes to the top of `results/` and would overwrite the one-run-per-cell files.
  Slice 13 wires it together with `results/repeats/rNN/`.
- Fixed Modal timeouts: the limits moved into `matrix.py` (`MAX_RUN_MINUTES = 60`,
  `FUNCTION_TIMEOUT_S`, `SMOKE_TIMEOUT_S`). Every `@app.function` in `modal_app.py` now names one
  of them, and `gpu_request.MAX_LIMIT_MINUTES` is the same constant. The values did not change
  (60, 60 and 10 minutes), so Modal behaviour is the same as before.
- PLAN.md: slice 10 marked done. Slice 11 gained notes on how the workflow calls the driver (the
  push before and after commits, a job limit above 60 minutes plus the grace and setup, the
  commit step runs even when the driver fails, `make loadgen` before smoke). Slice 13 now also
  wires `repeats` in the driver. Logged under "Edits after the Nov 26 revision". No slice added
  or removed, and the end date did not move.
- No request file was committed and nothing was launched. No dependency was added, `uv.lock` is
  unchanged.

**Tests**

- Test first: `tests/test_gpu_run.py` has 31 test cases. Before the change the file failed at
  import (no module `gpu_run`). After the change all 31 pass. Modal is never called: tests use a
  fake runner, or the real runner on a short local Python command (one of them is stopped at a
  1 second limit). Every number in the file is a fixture.
- `uv run --python 3.11 pytest -q` (Python 3.11, the version CI uses): 306 passed, 8 skipped
  (275 old, 31 new; the 8 skipped are the end to end tests that need a Go build).
- The same suite under Python 3.13: 306 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 25 files already
  formatted.
- `bench/modal_app.py` was imported once in the cloud run to confirm the new constant names
  resolve. No Modal call was made.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.

**Next slice**

- Slice 11: the workflow file `.github/workflows/gpu-run.yml`, with a pytest that reads it and
  fails on a forbidden trigger, a third-party action, a missing time limit, shell tracing, an
  environment dump, or a secret outside the Modal step. No request file is pushed with it.

**Armaan must do**

- Nothing is required.

## Dec 6, 2026: slice 11 (GPU run workflow file)

**Actions result of the last push**

- Run 47582099061, workflow `test`, on `autopilot` at 7569675 (slice 10): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- Run 47582099084, workflow `loadgen-mock`, on `autopilot` at 7569675: concluded success.
- No GPU workflow existed before this slice. Nothing has been spent. `results/SPEND.md` has no
  rows.

**Slice 11 done**

- `.github/workflows/gpu-run.yml`. One trigger: a push to `autopilot` that changes a file under
  `runs/requests/`. No schedule, no manual trigger, no pull request trigger of any kind.
- Steps: checkout with full history (the driver diffs the push range), setup-go and `make loadgen`
  (the smoke entry point needs `build/loadgen-linux-amd64`), setup-python 3.11 and
  `pip install "modal==1.5.5"` (the version in `uv.lock`), then
  `python bench/gpu_run.py --before "$PUSH_BEFORE" --after "$PUSH_AFTER"`, then the commit step.
- Actions used: `actions/checkout@v4`, `actions/setup-go@v5`, `actions/setup-python@v5` only, the
  same versions as the existing workflows.
- Secrets: `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` reach the driver step only, as two
  environment variables. No step prints the environment or traces the shell. Values from the
  push event reach scripts only through environment variables, never pasted into script text.
- Time limits: the driver stops a request at its own limit (60 minutes at most, then 1 minute of
  grace), the driver step stops at 65 minutes, the job at 80, and every other command step at 5.
  The Modal functions keep their fixed timeouts from `matrix.py`.
- Rights: `contents: write` only. A concurrency group `gpu-run` with `cancel-in-progress: false`,
  so two runs never overlap.
- The commit step runs whatever the driver did (`if: always()`), so the ledger row and
  `results/runs/<request>.json` reach the branch. It stages `results/` only, refuses to commit if
  anything else is staged, does nothing when there is nothing new, and pushes to
  `refs/heads/autopilot` only, never with force. If the push is refused because the branch moved,
  it rebases on the branch and tries again, at most three pushes. A push made with the job token
  does not start another workflow run.
- No request file was pushed, so this push does not start the workflow. The guard test
  `test_no_request_is_committed_yet` still holds; slice 12 removes it.
- PLAN.md: slice 11 marked done, slice 12 gained a note on the UTC date check, and the details
  above are listed under "Edits after the Nov 26 revision". No slice added or removed, and the end
  date did not move.
- No code under `bench/` changed. No dependency was added, `uv.lock` is unchanged.

**Tests**

- Test first: `tests/test_gpu_workflow.py` has 45 test cases. Before the workflow existed all 45
  failed. After it was written 43 passed and 2 failed; both were mistakes in the test's own
  reading of the layout (indentation kept in a block, and `; then` after `git push`), fixed in
  the test without loosening what it checks. Then all 45 pass.
- The tests check: the exact trigger block and no other trigger word anywhere; only the three
  actions, each with a version; full history on checkout; the Modal client at the `uv.lock`
  version; the driver step limit above the request cap plus grace, the job limit at least 10
  minutes above that, a limit on every command step; `contents: write` only; the concurrency
  group; secrets only in the driver step as the two environment variables; expressions only as
  environment values; no shell tracing, environment dump or debug switch; the push range passed
  to the driver, no `--dry-run`, no `--detach`; the load generator built before the driver; the
  commit step always runs, stages `results/` only, checks for staged files outside `results/`,
  and pushes to `autopilot` only with no force, no other branch, no tag and no token in a URL.
- Mutation check by hand: 14 bad edits of the workflow (a manual trigger, a second branch, a
  third-party action, the commit step not always run, shell tracing, a secret in another step,
  the driver limit at 61, the job limit at 70, `git add -A`, a force push, an extra permission,
  an expression pasted into a script, another Modal version, a shallow checkout). Each one made
  at least one test fail. The file was restored after each.
- actionlint 1.7.12 (installed from PyPI as `actionlint-py` for this check only, not added to the
  project) reports no problem on `gpu-run.yml` or `loadgen-mock.yml`. shellcheck (from
  `shellcheck-py`, also not added) reports no problem on the commit step script.
- The commit step script was run against a local throwaway git remote in four cases: result
  files changed (one commit, pushed), nothing changed (no commit, exit 0), the branch moved
  meanwhile (first push refused, rebased, second push accepted), a file outside `results/`
  staged (refused, exit 1, nothing pushed).
- `uv run --python 3.11 pytest -q` (Python 3.11.18, the version CI uses): 351 passed, 8 skipped
  (306 old, 45 new; the 8 skipped are the end to end tests that need a Go build).
- The same suite under Python 3.13.18: 351 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 26 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it, and the next run reads the result.
- Not tested, and cannot be before slice 12: the workflow on GitHub itself (secrets, Modal, the
  push back to `autopilot`). The smoke request of slice 12 is that test.

**Next slice**

- Slice 12: the first request, `smoke` (image checks on CPU, no GPU). Before pushing it, the next
  run confirms from the Actions list that this push did not start `gpu-run`, and that `test` and
  `loadgen-mock` are green.

**Armaan must do**

- Nothing is required.
- Worth knowing: the workflow needs write access to repository contents through the job token. If
  the repository or account setting for workflow permissions blocks that, or `autopilot` has a
  branch rule against pushes from Actions, the slice 12 smoke run will show it and the next log
  entry will say so.

## Dec 7, 2026: slice 12 (first request: smoke check, no GPU)

**Actions result of the last push**

- Run 47715811233, workflow `test`, on `autopilot` at f8602e7 (slice 11): concluded success. This
  is the CI result for the Go job that the cloud run cannot run itself.
- Run 47715811230, workflow `loadgen-mock`, on `autopilot` at f8602e7: concluded success.
- The slice 11 push did not start `gpu-run`, as intended (it changed no file under
  `runs/requests/`).

**Slice 12 done**

- Pushed `runs/requests/2026-12-07-smoke.json` (kind `smoke`, limit 30 minutes) in commit 2bb0755.
  The local budget check before the push said go: estimate and worst case 0.2222 dollars (smoke
  has no time model, so both are the full limit at the container rate), ledger total 0.
- Removed the guard test `test_no_request_is_committed_yet` from `tests/test_gpu_request.py`, as
  the plan said.
- New `tests/test_requests_committed.py`: every committed request file is valid and within the
  cap, at most one per date, the smoke request is the first, it passes the budget check on its own
  date against an empty ledger, and a driver dry run gives the `smoke` command and writes nothing.

**The GPU workflow result (read in this same run, since it finished in under a minute)**

- Run 47943387003, workflow `gpu-run`, on `autopilot` at 2bb0755: concluded failure. Started
  23:20:30 UTC, ended 23:21:03 UTC.
- Checkout, Go setup, `make loadgen`, Python setup and `pip install "modal==1.5.5"` all passed.
- The driver found the one request file, the budget check said go, and it ran
  `modal run bench/modal_app.py::smoke`. That command exited with code 1 after about one second.
  The output (from `results/runs/2026-12-07-smoke.json`) is one line: "Token ID is malformed".
  So Modal refused the token before anything was built or run. See the notice at the top.
- The commit step worked: the workflow pushed commit 99ed610 to `autopilot` with one ledger row
  and the run record, and that push started no other workflow run.
- Ledger: one row, outcome `failed`, measured 0.02 minutes, charged 30.00 minutes, 0.2222 dollars,
  total 0.2222 dollars. This is the rule for a failed run (charged at the full limit). Modal
  refused the call at sign in, so the real Modal charge for this run is very likely zero; Armaan
  can confirm on the Modal billing page. The row is kept as written, because the ledger is never
  edited.
- What this run proved: the trigger, the three actions, the Go build, the Modal client install,
  the request detection, the budget check, the ledger row, the run record and the push back to
  `autopilot` with the job token. Not yet proved: Modal auth, the image builds, the CPU checks.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision")**

- Slice 12 marked done with its outcome.
- Slice 13 gains a check in the driver, before the budget check, that both Modal token variables
  are set and have Modal's shape, without printing them. A request that fails it launches nothing
  and adds no ledger row, so a bad secret costs nothing in the ledger. After that, each daily run
  pushes one new smoke request until one succeeds. Repeats requests start only after that.
- No slice added or removed. Code slices go on as planned.

**Tests**

- Test first: `tests/test_requests_committed.py` had 4 failures before the request file existed (1
  passed, 1 skipped for an empty list). After the file was added: all pass.
- `uv run --python 3.11 pytest -q` (Python 3.11.18, the version CI uses): 356 passed, 8 skipped,
  three runs. (351 old, minus the removed guard test, plus 6 new.)
- `uv run pytest -q` (Python 3.13.18): one run had 1 failure,
  `tests/test_mock_batch.py::test_requests_one_at_a_time_are_never_in_flight_together`; the next
  three runs of the full suite and three runs of that file passed (356 passed, 8 skipped). This
  looks like a race in that test: it reads `in_flight` right after the client gets its answer,
  and the server may not have counted the request out yet. It was not changed today. It goes into
  slice 13 as a small fix (wait for the count, as other tests do with `wait_for`).
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 27 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it: `test` and `loadgen-mock` on 2bb0755 both concluded success.

**Next slice**

- Slice 13: repeats in the matrix and the Modal app, the `repeats` command in the driver, the
  token shape check, and the flaky test fix. Its request r01 is not pushed until a smoke request
  succeeds. If the secret is fixed by then, the next run pushes a new smoke request instead of r01.

**Armaan must do**

- Fix the Modal secrets in the repository settings (see the notice at the top). This is the one
  thing blocking GPU runs.
- Worth knowing: GitHub warns that `actions/checkout@v4`, `actions/setup-go@v5` and
  `actions/setup-python@v5` target Node.js 20 and are being run on Node.js 24. They still work.
  Moving to newer major versions of the same three actions can be a later slice if wanted.

## Dec 8, 2026: slice 13a (token shape check, flaky test fix, new smoke request)

**Actions result of the last push**

- Run 47943794638, workflow `test`, on `autopilot` at 95b0de6 (Dec 7 log): concluded success.
- Run 47943794634, workflow `loadgen-mock`, on `autopilot` at 95b0de6: concluded success.
- The Dec 7 `gpu-run` run 47943387003 was read and logged yesterday. Its ledger row is in
  `results/SPEND.md`.

**Slice 13a done (slice 13 was split, see PLAN.md, Dec 8 edit)**

- `bench/gpu_run.py`: new `token_problems`, called before the budget check. It names, by variable
  only, a token that is not set, empty, has a space or line break, lacks its prefix (`ak-` for the
  id, `as-` for the secret), has nothing after the prefix, or looks swapped. The prefixes come
  from the example in `modal/config.py` of modal 1.5.5, which also shows the client passes the
  values on without stripping them. On a problem the request is refused (exit 1), nothing is
  launched, no ledger row is written, and the run record lists the problems. A dry run skips the
  check and says so. Commit d0cf3ef.
- `tests/test_mock_batch.py`: the racy test now waits for the mock's in-flight count to drop
  between requests. The cause: the mock counts a request out after its last byte is sent, so the
  client can get its answer first. PLAN.md slice 16 gained a note on this.
- PLAN.md: slice 13 split into 13a (today) and 13b (repeats in the matrix, the Modal app and the
  driver, then request r01). One slice added, end date now Jan 2, 2027.
- Pushed `runs/requests/2026-12-08-smoke.json` (kind `smoke`, limit 30 minutes) in commit
  ed6792c, after `test` and `loadgen-mock` on d0cf3ef concluded success (runs 48186279858 and
  48186279928). The local budget check said go: estimate and worst case 0.2222 dollars, ledger
  total 0.2222 dollars.

**The GPU workflow result (read in this run, it finished in under a minute)**

- Run 48186749756, workflow `gpu-run`, on `autopilot` at ed6792c: concluded failure, as expected
  for a refusal (the driver exits 1). Started 23:26:47 UTC, ended 23:27:19 UTC.
- Every setup step passed. The driver step refused the request at the token check: "MODAL_TOKEN_ID
  does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never
  called. See the notice at the top.
- The commit step pushed commit d4ac90d with the run record `results/runs/2026-12-08-smoke.json`
  only. No ledger row, so `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on ed6792c: concluded success (runs 48186749737 and 48186749744).

**Tests**

- Test first: with the new tests and the `env` argument in the test helper, 39 tests in
  `tests/test_gpu_run.py` failed before the driver change (17 passed). After it: 56 passed.
- `uv run --python 3.11 pytest -q` (the version CI uses): 381 passed, 8 skipped, four runs; 382
  passed, 8 skipped with the new request file (one more parametrized case).
- `uv run pytest -q` (Python 3.13.18): 381 passed, 8 skipped, three runs. The fixed test passed 30
  runs in a row on its own, and `tests/test_mock_batch.py` passed 10 runs in a row.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 27 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it: `test` and `loadgen-mock` on d0cf3ef and ed6792c concluded success.
- Small note: commit d0cf3ef carries the author name "Armaan Waels autopilot" with the same
  noreply address the other autopilot commits use. It was not rewritten (no force push). Later
  commits use the usual name.

**Next slice**

- Slice 13b: `--repeats N` in `matrix.py`, the repeats loop and `results/repeats/rNN/` in
  `modal_app.py`, and the `repeats` command in the driver. If the secrets are still wrong, the day's
  request is another smoke request, not r01.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). See the
  notice at the top. This is the one thing blocking GPU runs.

## Dec 9, 2026: slice 13b (repeats in the matrix, the Modal app and the driver; new smoke request)

**Actions result of the last push**

- Run 48187065568, workflow `test`, on `autopilot` at bf9869e (Dec 8 log): concluded success.
- Run 48187065549, workflow `loadgen-mock`, on `autopilot` at bf9869e: concluded success.
- The Dec 8 `gpu-run` run 48186749756 was read and logged yesterday.

**Slice 13b done (code part; request r01 waits for the Modal secrets)**

- `bench/matrix.py`: `estimate(cells, repeats=N)` scales every field, startup included, because
  each pass starts its engines again. One pass is still 26.3 GPU minutes and 0.55 dollars, two
  are 52.7 minutes and 1.09 dollars (estimates from `matrix.py`, not measurements). New
  `select()` (the one cell filter), `repeat_name()` (r01 to r99), and `--repeats N` on the
  command line.
- `bench/modal_app.py`: a new `repeats` entry point. Each pass is written on the volume under
  `repeats-staging/<UTC time>-<commit>/rNN`, never under `results/` there, and pulled to
  `results/repeats/rNN/` as soon as it finishes, so a later failure keeps the passes that
  completed. It refuses a pass whose local directory exists, refuses a pass that wrote no files,
  and refuses any listed file outside that pass's directory. The engine functions take the output
  directory, defaulting to `results`, so `main` behaves as before. `main` now filters through
  `matrix.select` (same cells).
- `bench/gpu_run.py`: the `repeats` kind is wired: `modal run bench/modal_app.py::repeats
  --confirm --engines ... --cache ... --concurrency ... --passes N --first K`, with K one above the
  highest `results/repeats/rNN/` on disk. A test checks that these options select exactly the
  request's cells, for five selections.
- `bench/gpu_request.py`: the estimate calls `matrix.estimate(cells, repeats=N)`; the number is
  unchanged.
- Per-request records (`.jsonl`) under `results/repeats/` are not ignored by git; a test guards
  this. The ignore rule `results/*.jsonl` still covers the top of `results/`.
- What is not tested here: the `repeats` entry point itself against Modal (it needs a token and
  a GPU). The listing format of `vol.listdir` was read from modal 1.5.5 but not seen live, so
  `pull_targets` accepts a bare file name or the path from the volume root. The first r01 run is
  the real test.
- Commit d8ac447.

**Today's request: smoke, refused at the token check**

- Pushed `runs/requests/2026-12-09-smoke.json` (kind `smoke`, limit 30 minutes) in commit
  4c16b2c, after `test` and `loadgen-mock` on d8ac447 concluded success (runs 48429743971 and
  48429743963). The local budget check said go: estimate and worst case 0.2222 dollars, ledger
  total 0.2222 dollars.
- Run 48429909746, workflow `gpu-run`, on 4c16b2c: concluded failure, as expected for a refusal.
  Started 23:22:59 UTC, ended 23:23:30 UTC. Every setup step passed. The driver refused at the
  token check: "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start
  with as-". `modal` was never called.
- The commit step pushed aa9542d with the run record `results/runs/2026-12-09-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 4c16b2c: concluded success (runs 48429909823 and 48429909755).

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 9)**

- Slice 13b marked done for its code. Requests now queue behind the smoke check: smoke daily
  until one succeeds, then r01 the next day, then the planned requests in order, one a day. No
  slice added or removed; end date still Jan 2, 2027.

**Tests**

- Test first: 51 of the new or changed tests failed before the code change (in
  `tests/test_matrix.py`, the new `tests/test_modal_repeats.py`, and `tests/test_gpu_run.py`,
  where the old "repeats is not wired" test was replaced). After it: all pass.
- `uv run --python 3.11 pytest -q` (the version CI uses): 434 passed, 8 skipped, three runs.
- `uv run pytest -q` (Python 3.13.18): 434 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 28 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it: `test` and `loadgen-mock` on d8ac447 and 4c16b2c concluded success.

**Next slice**

- Slice 14: committed prompt set `bench/prompts/correctness_v1.jsonl` and stream hashing in
  `bench/correctness.py`. Its request is a new smoke request if the secrets are still wrong, or
  r01 if a smoke request has succeeded by then.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). See the
  notices at the top. This is still the one thing blocking GPU runs, now for the third day.

## Dec 10, 2026: slice 14 (prompt set and stream hashing; new smoke request)

**Actions result of the last push**

- Run 48430161303, workflow `test`, on `autopilot` at 313475d (Dec 9 log): concluded success.
- Run 48430161183, workflow `loadgen-mock`, on `autopilot` at 313475d: concluded success.
- The Dec 9 `gpu-run` run 48429909746 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:18 UTC, so the request went first, to land before the UTC day ended.
  The suite passed on 313475d plus the request file (436 passed, 8 skipped, Python 3.11), and the
  local budget check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-10-smoke.json` (kind `smoke`, limit 30 minutes) in commit 3b0bdf1.
- Run 48671188380, workflow `gpu-run`, on 3b0bdf1: concluded failure, as expected for a refusal.
  Started 23:19:11 UTC, ended 23:19:52 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed 1cbaf38 with the run record `results/runs/2026-12-10-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 3b0bdf1: concluded success (runs 48671188423 and 48671188383).

**Slice 14 done (code part; its request r02 waits behind r01, which waits for the secrets)**

- `bench/prompts/correctness_v1.jsonl`: 14 prompts, ids `short-01` to `short-06`, `medium-01`
  to `medium-04`, `long-01` to `long-04`. Short ones are written out (a fact, arithmetic, a list,
  a Python function header, a translation, an explanation). Medium and long are a weather log, a
  stock list, a train timetable and a small Python module at 20 and 110 rows, each ending with a
  question. Sizes: short 5 to 13 words, medium 317 to 356 words, long 1577 to 1796 words and at
  most 8993 characters. These are word and character counts of the prompt file, not token counts.
- `bench/prompts/make_correctness_v1.py`: makes the file with arithmetic only, no randomness.
- `bench/correctness.py`: `hash_tokens` (SHA-256 of the token list as compact JSON in UTF-8; all
  strings or all ids; bool, float, negative ids, a mix and lone surrogates are errors),
  `hash_text` (SHA-256 of UTF-8, no normalisation), `first_difference` (None when equal, the
  shorter length when one is a prefix), and the prompt set: `PROMPT_SETS` pins the file's
  SHA-256 (`edd8f921...`), `load_prompt_set` refuses a file that does not match, `parse_prompts`
  refuses a malformed file and names the line, `prompt_set_record` gives name, path, digest and
  count for slice 16's result files.
- Commit be40239. `test` and `loadgen-mock` on be40239 concluded success (runs 48671671000 and
  48671670873).
- What is not checked here: the prompt token counts. No tokenizer is available offline. The
  longest prompt is digit-heavy, and Qwen splits digits, so the test bounds characters too (9500,
  under about 3200 tokens at three characters per token). Slice 16's first reference pass
  records the real counts.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 10)**

- Slice 14 marked done for its code, with the facts above. No slice added or removed; end date
  still Jan 2, 2027.

**Tests**

- Test first: `tests/test_correctness_hashing.py` (49 tests) failed at collection before the
  module existed. After it: 49 passed.
- `uv run --python 3.11 pytest -q` (the version CI uses): 485 passed, 8 skipped, two runs.
- `uv run pytest -q` (Python 3.13.18): 485 passed, 8 skipped, two runs.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 31 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it: `test` and `loadgen-mock` on 3b0bdf1 and be40239 concluded success.

**Next slice**

- Slice 15: Scout 3. Follow up on the candidates in `UPSTREAM.md`, plus the two checks left by
  slice 9 (sm_89 tuned matmul table in vLLM `main`; SGLang per-request seed outside deterministic
  mode). The day's request is a new smoke request if the secrets are still wrong, or r01 if one
  has succeeded.
- Dec 17 rule check: `UPSTREAM.md` already lists three candidates with reproduction steps
  (written as commands, not yet run for this project), so no notice is needed yet.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). See the
  notices at the top. This is still the one thing blocking GPU runs, now for the fourth day.

## Dec 11, 2026: slice 15 (Scout 3, in part; new smoke request)

**Actions result of the last push**

- Run 48671888696, workflow `test`, on `autopilot` at 325620c (Dec 10 log): concluded success.
- Run 48671888772, workflow `loadgen-mock`, on `autopilot` at 325620c: concluded success.
- The Dec 10 `gpu-run` run 48671188380 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:17 UTC, so the request went first. The suite passed on 325620c plus the
  request file (486 passed, 8 skipped, Python 3.11), and the local budget check said go:
  estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-11-smoke.json` (kind `smoke`, limit 30 minutes) in commit 5891238.
- Run 48896705796, workflow `gpu-run`, on 5891238: concluded failure, as expected for a refusal.
  Started 23:18:27 UTC, ended 23:19:02 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed bc7996e with the run record `results/runs/2026-12-11-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 5891238: concluded success (runs 48896705756 and 48896705849).

**Slice 15 done in part (scout, no code)**

- Not done: the thread follow-up. The issue and pull request pages (vLLM 27433, 40896, 58899,
  60074, 64066, 71487, 67275; SGLang 48474, 50045, 39597) could not be fetched: each fetch needed
  an approval nobody could give. Not worked around. No candidate was dropped, since nothing new
  was learned about them. Moved to the start of slice 21.
- Done, from released source on PyPI (downloaded and read, nothing run):
  - Newest releases on Dec 11: vllm 0.35.0 (Dec 8) and sglang 1.0.0 (Dec 1).
  - vLLM 0.35.0 maps sm_89 to a tuned matmul family `"ada"` with 5 shapes, which look like
    `Qwen/Qwen3-1.7B` (inference). This repository's model appears not to be covered, but its
    sizes could not be confirmed here (huggingface.co is not reachable), so that part is marked
    UNVERIFIED in `UPSTREAM.md`. The `main` branch was not read; the release was.
  - SGLang: the per-request seed is dropped outside deterministic mode in 0.5.23 (48474 holds)
    and kept in 1.0.0 for sampled requests without speculative decoding. PLAN.md slice 19 now
    reflects this.
  - vLLM 0.35.0 still has no cold and warm cache test in `tests/v1/determinism/`.
- Two best candidates marked (on the Dec 4 thread status): vLLM 40896 (a cold and warm prefix
  cache test) and vLLM 27433 model coverage (an L4 validation and a docs pull request).
- Commit bda1802.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 11)**

- Slice 15 marked done in part. Slice 21 now starts with the thread follow-up. Slice 19 says which
  SGLang versions report the seeded profile and which check it. No slice added or removed; end
  date still Jan 2, 2027.

**Tests**

- No code changed, so no new test (scout slice).
- `uv run --python 3.11 pytest -q` (the version CI uses): 486 passed, 8 skipped. One more than
  Dec 10, from the new request file.
- `uv run pytest -q`: 486 passed, 8 skipped (this run's default Python was 3.11.18).
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 31 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it: `test` and `loadgen-mock` on 5891238 concluded success.

**Next slice**

- Slice 16: correctness client, reference pass (each prompt alone, tokens, hashes, settings and
  the logprob of each chosen token). Its request is r03 in the plan, but requests queue behind the
  smoke check: a new smoke request if the secrets are still wrong, or r01 if one has succeeded.
- Dec 17 rule check: `UPSTREAM.md` lists three candidates with reproduction steps (commands, not
  yet run for this project), so no notice is needed yet.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). Still
  the one thing blocking GPU runs, now for the fifth day.
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices
  can read the issue trackers (see the Dec 11 notice).


## Dec 12, 2026: slice 16 (correctness client, reference pass; new smoke request)

**Actions result of the last push**

- Run 48897947456, workflow `test`, on `autopilot` at 8702728 (Dec 11 log): concluded success.
- Run 48897947421, workflow `loadgen-mock`, on `autopilot` at 8702728: concluded success.
- The Dec 11 `gpu-run` run 48896705796 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:18 UTC, so the request went first. The suite passed on 8702728 plus the
  request file (487 passed, 8 skipped, Python 3.11), and the local budget check
  (`python bench/gpu_request.py check`) said go: estimate and worst case 0.2222 dollars, ledger
  total 0.2222 dollars.
- Pushed `runs/requests/2026-12-12-smoke.json` (kind `smoke`, limit 30 minutes) in commit 9f1f128.
- Run 49039353224, workflow `gpu-run`, on 9f1f128: concluded failure, as expected for a refusal.
  Started 23:18:29 UTC, ended 23:19:11 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed 4e8dc97 with the run record `results/runs/2026-12-12-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 9f1f128: concluded success (runs 49039353179 and 49039353182).

**Slice 16 done (code; its request r03 waits behind the smoke check)**

- New `bench/correctness_client.py`, command `reference`. Each prompt of the pinned set is sent
  alone, one request in flight, as a plain `/v1/completions` call with temperature 0 by default,
  a seed, `logprobs: 1` and no stream.
- Each record keeps: id, bucket, status, error, tokens, token count, token hash, text, text hash,
  the logprob of each chosen token as the engine returned it (null kept as null), finish reason,
  and `usage.prompt_tokens` as the engine reports it (asked for by the Dec 10 plan edit).
- A failed request (HTTP error, no server, cut body, body in the wrong shape) is a record with
  status `failed`, the error, and null in every output field, so it can never count as a match.
- Result file format `correctness-result-v1`, described in the module docstring: format, pass,
  condition (batch size 1, one in flight), prompt set record with SHA-256, settings, engine name,
  version and mode, start and end time, summary counts, records. The file is written even when a
  request failed; the command exits 1 then, 0 when all succeeded.
- Not in this slice: comparing passes and the largest logprob gap (slice 17).
- Commits 65a621a (client and tests) and 122a693 (prompt token count).

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 12)**

- Slice 16 marked done. No slice added or removed; end date still Jan 2, 2027.

**Tests**

- New `tests/test_correctness_client.py`, 24 tests, written first and seen failing (module
  missing; then the two prompt token count tests and the extended null-field check failed before
  that field was added). Against the mock: every prompt has one record in order; tokens, hashes,
  text and logprobs equal the mock's pure functions; one request in flight never trips an
  in-flight batch fault (with the wait for `in_flight == 0` between requests); the seed reaches
  the server; HTTP 500, a cut body and no server are failed records with no hash; eight wrong
  response shapes are failed records; the result document and the command, including exit 1.
- `uv run --python 3.11 pytest -q` (the version CI uses): 511 passed, 8 skipped.
- `uv run pytest -q`: 511 passed, 8 skipped (this run's default Python was 3.11.18).
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 33 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 17: conditions and comparison (batch sizes 1, 4, 16; 1, 8 and 32 in flight; mismatches
  per condition with the first differing position; largest logprob gap next to the hash verdict).
  The day's request is a new smoke request if the secrets are still wrong, or r01 if one has
  succeeded.
- Dec 17 rule check: `UPSTREAM.md` lists three candidates with reproduction steps (commands, not
  yet run for this project), so no notice is needed yet.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). Still
  the one thing blocking GPU runs, now for the sixth day.
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices
  can read the issue trackers (see the Dec 11 notice). Slice 21 (Dec 17) needs this.


## Dec 13, 2026: slice 17 (conditions and comparison; new smoke request)

**Actions result of the last push**

- Run 49039753393, workflow `test`, on `autopilot` at 1070e2b (Dec 12 log): concluded success.
- Run 49039753373, workflow `loadgen-mock`, on `autopilot` at 1070e2b: concluded success.
- The Dec 12 `gpu-run` run 49039353224 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:18 UTC, so the request went first. The suite passed on 1070e2b plus the
  request file (512 passed, 8 skipped, Python 3.11), and the local budget check
  (`python bench/gpu_request.py check`) said go: estimate and worst case 0.2222 dollars, ledger
  total 0.2222 dollars.
- Pushed `runs/requests/2026-12-13-smoke.json` (kind `smoke`, limit 30 minutes) in commit 2a697f3.
- Run 49177914287, workflow `gpu-run`, on 2a697f3: concluded failure, as expected for a refusal.
  Started 23:18:43 UTC, ended 23:19:21 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed b6ee90a with the run record `results/runs/2026-12-13-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 2a697f3: concluded success (runs 49177914280 and 49177914252).

**Slice 17 done (code; its request r04 waits behind the smoke check)**

- `bench/correctness_client.py`: new command `condition --batch-size B --in-flight F`, the planned
  conditions `b4-f1`, `b16-f1`, `b1-f8`, `b1-f32`, and the condition pass. Batches go as a prompt
  list in one request; with more than one in flight, up to F requests are open at once and the
  client records the most it had open. The 14 prompts are cycled so every batch is full and the
  window can be filled; each record has `copy` and `request`. Batch choices are matched to prompts
  by `index`; a batch response in the wrong shape fails every prompt of that request.
  `prompt_tokens` is null above batch size 1 (the engine's count covers the whole batch).
- New `bench/correctness_compare.py`: compares condition files with the reference file. Verdicts
  per output: match, mismatch (with the first differing token position), failed, no_reference.
  Only match counts. Largest logprob gap over the positions where tokens still agree, nulls
  skipped. Files that differ in prompt set, settings or engine are refused (exit 2). Prints one
  line per condition; exit 1 when a condition fails. Format `correctness-comparison-v1`.
- `bench/mock_server.py`: listen backlog raised from the socketserver default of 5 to 256. Found
  while testing: a burst of 32 requests got connection resets, which the comparison correctly
  reported as failed requests, but which made the clean-mock test flaky.
- Commit 5eaef33.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 13)**

- Slice 17 marked done. No slice added or removed; end date still Jan 2, 2027.

**Tests**

- New `tests/test_correctness_conditions.py`, 41 tests, written first and seen failing (module
  missing). They cover: the condition list and its checks; cycling and full batches; a batch of
  one is a plain request; copy and request numbers; the client reaching 8 in flight; bad batch
  shapes; choices matched by index; the clean mock gives zero mismatches in every condition; the
  batch size fault (from position 3, above batch 4) is caught in `b16-f1` only, at position 3,
  for all 16 outputs; the in-flight fault (from position 2, above 16 in flight) is caught in
  `b1-f32` at position 2 and not in `b1-f8`; failed requests and failed references are never
  matches; logprob gaps on hand-made fixtures; refusal of unlike files; the text report and both
  commands with their exit codes.
- New test in `tests/test_mock_batch.py`: 64 connections at once all get HTTP 200. Seen failing
  three times out of three before the backlog change, passing after.
- The new conditions tests were run 8 times in a row after the fix: all passed each time.
- `uv run --python 3.11 pytest -q` (the version CI uses): 554 passed, 8 skipped.
- `uv run pytest -q`: 554 passed, 8 skipped (this run's default Python was 3.11.18).
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 35 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 18: order and background traffic (shuffled order with a recorded seed, background requests
  of other lengths, two reference passes in two fresh server processes, the first request of each
  process recorded as cold). The day's request is a new smoke request if the secrets are still
  wrong, or r01 if one has succeeded.
- Dec 17 rule check: `UPSTREAM.md` lists three candidates with reproduction steps (commands, not
  yet run for this project), so no notice is needed yet.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). Still
  the one thing blocking GPU runs, now for the seventh day.
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices
  can read the issue trackers (see the Dec 11 notice). Slice 21 (Dec 17) needs this.

## Dec 14, 2026: slice 18a (two reference passes and cold requests; new smoke request)

**Actions result of the last push**

- Run 49178884542, workflow `test`, on `autopilot` at ce235d4 (Dec 13 log): concluded success.
- Run 49178884583, workflow `loadgen-mock`, on `autopilot` at ce235d4: concluded success.
- The Dec 13 `gpu-run` run 49177914287 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:18 UTC, so the request went first. The suite passed on ce235d4 plus the
  request file (555 passed, 8 skipped, Python 3.11), and the local budget check
  (`python bench/gpu_request.py check`) said go: estimate and worst case 0.2222 dollars, ledger
  total 0.2222 dollars.
- Pushed `runs/requests/2026-12-14-smoke.json` (kind `smoke`, limit 30 minutes) in commit ae568c0.
- Run 49417994660, workflow `gpu-run`, on ae568c0: concluded failure, as expected for a refusal.
  Started 23:18:40 UTC, ended 23:19:14 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed 728887e with the run record `results/runs/2026-12-14-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on ae568c0: concluded success (runs 49417994615 and 49417994653).

**Slice 18 split; slice 18a done (code only, no request of its own)**

- Slice 18 had four parts, more than a 15 minute review, so it was split under rule 9: 18a (two
  reference passes and cold requests) today, 18b (shuffled order and background traffic, with
  request r05) next.
- `bench/correctness_client.py`: `reference --fresh-server` sends the first prompt once more,
  alone, before the pass, and keeps that record in a new `cold` field of the reference file
  (null without the flag). New function `fresh_reference_pass`. A failed cold request makes the
  command exit 1.
- `bench/correctness_compare.py`: `--second-reference FILE` adds a `stability` section: the second
  reference pass compared with the first (restart line, vLLM 58899) and each cold record compared
  with the warm record of the same prompt (cold lines, vLLM 40896; `not_recorded` when a pass has
  no cold record, which is not a failure). Condition mismatches are split into
  `batching_prompts` and `unstable_prompts` (null without a second reference). The verdict is
  fail when a condition or the stability check fails. Condition files are now optional when a
  second reference is given; with neither the command exits 2.
- `bench/mock_server.py`: new script faults `restart_fault` (output from a position on depends on
  the server's `instance` number; one process is always consistent with itself) and
  `cold_fault` (the first request a process serves differs from a position on). `MockServer`
  takes `instance` (random when not given) and the command takes `--instance`.
- Commit cc20413 locally, pushed as 4d662a0 after rebasing on the workflow's 728887e.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 14)**

- Slice 18 split into 18a (done) and 18b. One slice added; end date moved from Jan 2 to
  Jan 3, 2027, still inside the window. Request r05 now goes with 18b. Slice 22 now says each
  engine mode is started twice, once per reference pass, both with `--fresh-server`. Armaan's
  optional pin decision is now due before slice 20 on Dec 17.

**Tests**

- New `tests/test_correctness_stability.py`, 27 tests, written first and seen failing (22 failed;
  the 5 script refusal cases passed early only because the new keys were unknown then). They
  cover: the restart fault differs between instances from its position and is stable within one
  process and across processes with the same instance; the cold fault changes only the first
  request; bad fault entries are refused; a fresh reference pass sends one extra request; the
  `cold` field and its checks; two clean processes pass; a restart fault shows as unstable and not
  as cold (first position 2, all 14 prompts); a cold fault shows as cold (position 5, both passes)
  and not as unstable; a batching fault with stable references is put down to batching; a
  condition mismatch on unstable prompts is not; no second reference gives no stability section;
  a missing cold record is `not_recorded` and a failed one is never a match; unlike files are
  refused; the text report; both commands and their exit codes.
- The new tests and the slice 17 condition tests were run 8 times in a row: 68 passed each time.
- `uv run --python 3.11 pytest -q` (the version CI uses): 582 passed, 8 skipped.
- `uv run pytest -q`: 582 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 36 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 18b: order and background traffic (shuffled order with a recorded seed, background
  requests of other lengths, a mock fault that depends on a request's neighbours). The day's
  request is a new smoke request if the secrets are still wrong, or r01 if one has succeeded.
- Dec 17 rule check: `UPSTREAM.md` lists three candidates with reproduction steps (commands, not
  yet run for this project), so no notice is needed yet.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). Still
  the one thing blocking GPU runs, now for the eighth day.
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices
  can read the issue trackers (see the Dec 11 notice). Slice 21 (now Dec 18) needs this.

## Dec 15, 2026: slice 18b (shuffled order and background traffic; new smoke request)

**Actions result of the last push**

- Run 49419161819, workflow `test`, on `autopilot` at 7e48ec1 (Dec 14 log): concluded success.
- Run 49419161748, workflow `loadgen-mock`, on `autopilot` at 7e48ec1: concluded success.
- The Dec 14 `gpu-run` run 49417994660 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:17 UTC, so the request went first. The suite passed on 7e48ec1 plus the
  request file (583 passed, 8 skipped, Python 3.11), and the local budget check
  (`python bench/gpu_request.py check`) said go: estimate and worst case 0.2222 dollars, ledger
  total 0.2222 dollars.
- Pushed `runs/requests/2026-12-15-smoke.json` (kind `smoke`, limit 30 minutes) in commit cd38108.
- Run 49672345198, workflow `gpu-run`, on cd38108: concluded failure, as expected for a refusal.
  Started 23:18:15 UTC, ended 23:18:51 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed 2f9fdaf with the run record `results/runs/2026-12-15-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on cd38108: concluded success (runs 49672345192 and 49672345247).
- Tried to read when the two Actions secrets were last updated (names and dates only, no values),
  to see whether they had changed. The session's proxy refuses that GitHub Actions path. Not
  worked around; the smoke request remains the check.

**Slice 18b done (code; its request r05 waits behind the smoke check)**

- `bench/correctness_client.py`: `Condition` has two optional fields. `order_seed` shuffles the
  outputs of a pass with `random.Random(order_seed)` (copies are numbered before the shuffle, so a
  shuffled pass still has every output of the unshuffled one, and the same seed gives the same
  order). `background` is a number of background streams that keep requests running for the whole
  pass. Both are left out of `record()` and the name when not set, so files written by slice 17
  read the same; when set the name gains `-sN` and `-gN`.
- Background requests (`background_body`, class `Background`): prompts of 40, 160 and 640 words,
  none equal to a prompt length of `correctness_v1`, and `max_tokens` twice the pass's, no
  logprobs. Each stream has started its first request, and 0.05 seconds have passed, before the
  first request of the pass goes out. After a failed background request a stream waits 0.05
  seconds, so a server that is down is not flooded. Background outputs are never compared;
  `observed.background` records streams, `max_tokens`, requests sent and requests failed. Without
  background `observed` is unchanged.
- `NEIGHBOUR_CONDITIONS`: `b1-f8-s1` and `b1-f8-s1-g4`. A prompt that matches in the first and not
  in the second depends on its neighbours rather than on batch size or order.
- `condition` command: `--order-seed S` and `--background N`.
- `bench/mock_server.py`: new script fault `neighbour_fault` (`{"from_position": P}`): a request
  accepted while another request with a different `max_tokens` is in flight gets output that
  differs from P on. The server now tracks the `max_tokens` of the requests in flight.
- `bench/correctness_compare.py`: no code change; its docstring now says condition names may
  carry the new suffixes.
- Commit 683ae59 (pushed after rebasing on the workflow's 2f9fdaf).

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 15)**

- Slice 18b marked done. Slice 20 adds `NEIGHBOUR_CONDITIONS` to the correctness cells and their
  cost estimate, and slice 22 runs them. No slice added or removed; end date still Jan 3, 2027.

**Tests**

- New `tests/test_correctness_neighbours.py`, 25 tests, written first and seen failing (20 failed;
  the 5 bad `neighbour_fault` script cases passed early only because the key was unknown then).
  They cover: the neighbour fault changes a request served next to one of another length from its
  position, and leaves same-length neighbours alone; bad fault entries are refused; condition
  names and records with and without the new fields, and a round trip; bad seeds and background
  counts are refused; the seed reproduces the order, another seed or none gives another, and a
  shuffle keeps every output; shuffled batches stay full; background prompts and outputs have
  other lengths; a shuffled pass's records follow the seeded order and a file in the unshuffled
  order is refused; background traffic is counted and never recorded as pass output; background
  failures are counted; the clean mock gives zero mismatches with shuffling and background; the
  neighbour fault is caught in `b1-f8-s1-g4` (every mismatch at position 4) and not in
  `b1-f8-s1`; the command with `--order-seed` and `--background`.
- The new file with the slice 17 and 18a correctness tests and the mock batch tests was run 8
  times in a row: 139 passed each time.
- `uv run --python 3.11 pytest -q` (the version CI uses): 608 passed, 8 skipped, before and after
  the rebase.
- `uv run --python 3.13 pytest -q`: 608 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 37 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 19: sampling settings (greedy and seeded profiles, recorded in every record). The day's
  request is a new smoke request if the secrets are still wrong, or r01 if one has succeeded.
- Dec 17 rule check: `UPSTREAM.md` lists three candidates with reproduction steps (commands, not
  yet run for this project), so no notice is needed yet.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). Still
  the one thing blocking GPU runs, now for the ninth day.
- Optional, before slice 20 on Dec 17: decide whether the engine pins should move (see the Nov 27
  notice). The plan as written keeps them.
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices
  can read the issue trackers (see the Dec 11 notice). Slice 21 (Dec 18) needs this.

## Dec 16, 2026: slice 19 (sampling profiles; new smoke request)

**Actions result of the last push**

- Run 49673512236, workflow `test`, on `autopilot` at a81f33d (Dec 15 log): concluded success.
- Run 49673512295, workflow `loadgen-mock`, on `autopilot` at a81f33d: concluded success.
- The Dec 15 `gpu-run` run 49672345198 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:19 UTC, so the request went first. The suite passed on a81f33d plus the
  request file (609 passed, 8 skipped, Python 3.11), and the local budget check
  (`python bench/gpu_request.py check runs/requests/2026-12-16-smoke.json`) said go: estimate and
  worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-16-smoke.json` (kind `smoke`, limit 30 minutes) in commit a969cb4.
- Run 49930444014, workflow `gpu-run`, on a969cb4: concluded failure, as expected for a refusal.
  Started 23:20:23 UTC, ended 23:21:04 UTC. The driver refused at the token check:
  "MODAL_TOKEN_ID does not start with ak-" and "MODAL_TOKEN_SECRET does not start with as-".
  `modal` was never called.
- The commit step pushed d263866 with the run record `results/runs/2026-12-16-smoke.json` only.
  No ledger row; `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on a969cb4: concluded success (runs 49930443901 and 49930443949).

**Slice 19 done (code)**

- `bench/correctness_client.py`: `PROFILES` with `greedy` (temperature 0, top_p 1) and `seeded`
  (temperature 0.8, top_p 0.95). These values are this slice's choice. `Settings` gains `top_p`
  (above 0, at most 1), `Settings.for_profile(name, ...)` and a `profile` property (`greedy`,
  `seeded`, or `custom` for anything else). `settings` in every result file now holds `profile`
  and `top_p` as well, so files of different profiles are never compared. Request bodies, batch
  bodies and background bodies send `temperature`, `top_p` and `seed`.
- Request fields checked today in the vLLM 0.35.0 source archive from PyPI:
  `vllm/entrypoints/openai/completion/protocol.py` has `seed` (line 71), `temperature` (76) and
  `top_p` (77); `vllm/v1/worker/gpu/sample/states.py` stores the request's seed per request and
  draws a random one only when none is set (lines 54 to 58). The vLLM pin 0.20.2 was not read, so
  whether it keeps the seed the same way is UNVERIFIED; its correctness cells keep the strict
  rule, and a mismatch there is a finding.
- New `expectation(settings, engine)`, written into every result file: `{"mismatch": "fail" or
  "report", "reason"}`. `report` only for the seeded profile on SGLang default mode before 1.0.0
  (0.5.2 and 0.5.23 drop the seed outside deterministic mode, SGLang 48474, read in slice 15).
  Greedy, vLLM, SGLang deterministic mode, SGLang 1.0.0 and later, and any engine or version not
  understood: `fail`.
- The command takes `--profile greedy|seeded` (default greedy) in place of `--temperature`.
  Nothing else in the repository used `--temperature`.
- `bench/correctness_compare.py`: the reference block of a comparison carries `expectation`, and
  the text report shows profile and top_p and adds a line when mismatches are only reported. The
  verdict is unchanged and still strict; slice 32 reads `expectation`.
- `bench/mock_server.py`: requests may send `temperature` (at least 0, finite) and `top_p` (above
  0, at most 1); other values get HTTP 400. Sampled output (temperature above 0) depends on
  temperature and top_p as well as prompt, seed and position. A missing temperature counts as
  greedy, so requests that send none (and the Go load generator, which sends 0) keep the output
  they had. New script key `drop_seed` (true or false): sampled requests get a fresh random seed,
  like an engine that ignores the per-request seed; greedy requests are untouched.
- Commit bcfba9b (rebased on the workflow's d263866).

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 16)**

- Slice 19 marked done. Slice 20 names the profile in every correctness cell and counts both
  profiles in the estimate; slice 22 runs each cell with its profile. No slice added or removed;
  end date still Jan 3, 2027.

**Tests**

- New `tests/test_correctness_profiles.py`, 47 tests, written first and seen failing (the file
  stopped at collection: `Settings` had no `for_profile`). They cover: the mock repeats sampled
  output with the same seed and not with another; temperature and top_p change sampled output; a
  missing temperature is greedy and keeps the old output; bad temperature and top_p values get
  400; `drop_seed` makes sampled output unrepeatable and leaves greedy output alone, and must be
  true or false; the profiles, `for_profile`, the `profile` name and the settings record; bad
  top_p values are refused; every body carries the profile's settings; `expectation` for 14
  engine, version, mode and profile cases; the reason names 48474; result files carry profile and
  expectation; the seeded profile passes every planned condition on the clean mock; it catches a
  server that drops the seed (every output a mismatch) while the greedy profile does not; files
  of different profiles are refused by the comparison; the command with `--profile`, its default,
  and its refusal of an unknown profile and of `--temperature`.
- Two slice 16 tests in `tests/test_correctness_client.py` pinned the old settings and request
  shape; they were updated to the new shape (`profile`, `top_p`, `expectation`).
- The new file with the other correctness and mock tests was run 8 times in a row: 277 passed
  each time.
- `uv run --python 3.11 pytest -q` (the version CI uses): 656 passed, 8 skipped, before and after
  the rebase.
- `uv run --python 3.13 pytest -q`: 656 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 38 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the first notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 20: engine modes and engine versions (server commands and environment per mode, the
  current releases chosen and written into `matrix.py` with the date, correctness cells with
  their profile and estimate). The day's request is a new smoke request if the secrets are still
  wrong, or r01 if one has succeeded.
- Dec 17 rule check (it applies from tomorrow): `UPSTREAM.md` lists three candidates with
  reproduction steps (commands, not yet run for this project), so no notice is needed.

**Armaan must do**

- Replace both Modal secrets with a real Modal token id (`ak-...`) and secret (`as-...`). Still
  the one thing blocking GPU runs, now for the tenth day.
- Optional, before slice 20 tomorrow (Dec 17): decide whether the engine pins should move (see
  the Nov 27 notice). The plan as written keeps them.
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices
  can read the issue trackers (see the Dec 11 notice). Slice 21 (Dec 18) needs this.

## Dec 17, 2026: slice 20 (engine modes, engine versions, correctness cells; new smoke request)

**Actions result of the last push**

- Run 49932974633, workflow `test`, on `autopilot` at 2abdbfb (Dec 16 log): concluded success.
- Run 49932974614, workflow `loadgen-mock`, on `autopilot` at 2abdbfb: concluded success.
- The Dec 16 `gpu-run` run 49930444014 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The suite passed on 2abdbfb plus the request file (657 passed, 8 skipped, Python 3.11), and the
  local budget check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-17-smoke.json` (kind `smoke`, limit 30 minutes) in commit fa79449.
- Run 50182069074, workflow `gpu-run`, on fa79449: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:35 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 772c4ec with `results/runs/2026-12-17-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on fa79449: concluded success (runs 50182069039 and 50182069363).

**Slice 20 done (code)**

- `bench/matrix.py`: `ENGINE_PINS`, `CURRENT_RELEASES` (vllm 0.35.0, sglang 1.0.0, read on PyPI
  today), `engine_image` (packages and CUDA base per version; a version nobody checked is
  refused), `mode_flags` and `mode_env`, `CorrectnessCell`, `correctness_cells` (14 cells) and
  `correctness_estimate`. `python bench/matrix.py --correctness` prints them and spends nothing.
- `bench/modal_app.py`: both engine images come from one function, `_engine_image(engine, version)`.
  `_server_command` takes a mode. No Modal function uses the current releases yet; slice 22 adds
  that. Packages, base image and commands of the performance cells did not change.
- Read today in the release files on PyPI: the vLLM 0.35.0 docs page and server flags, and the
  SGLang 1.0.0 argument handling for deterministic mode. Details are in `UPSTREAM.md`.
- Modal's CUDA page, as returned by the Context7 documentation index: driver API version 13.5, so a
  CUDA 13 image is allowed.
- UNVERIFIED: whether the image tag `nvidia/cuda:13.2.1-devel-ubuntu24.04` exists, whether the two
  current images build, and whether SGLang's `fa3` backend runs on an L4.
- Fetching three pages (Modal's CUDA guide, Docker Hub tags, SGLang's deterministic inference page)
  needed an approval that nobody was there to give, so they were not read directly.
- Commit decc0e5.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 17)**

- Slice 20 marked done. vLLM correctness is two requests, one per version. Slice 22 also smoke
  checks the current images before any correctness request. No slice added or removed; end date
  still Jan 3, 2027.

**Tests**

- New `tests/test_correctness_cells.py`, 30 tests, written first and seen failing (30 failed). They
  cover: pins and current releases; the pin images install what they did before; unchecked versions
  are refused; flags and environment per mode; the performance server commands did not change; which
  cells exist, and that the SGLang pin has no deterministic cell; only the seeded cell on the SGLang
  pin is report only; the estimate's passes match what the client sends; both profiles share the
  engine starts; each planned request fits under 60 minutes; the command line.
- `uv run --python 3.11 pytest -q` (the version CI uses): 687 passed, 8 skipped.
- `uv run --python 3.13 pytest -q`: 687 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 39 files already formatted.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 21: Scout 4 (read the candidate pages again if they can be fetched, then write the
  reproduction steps as commands of the correctness suite). The day's request is a new smoke request
  if the secrets are still wrong, or r01 if one has succeeded.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Read the upstream notice of today at the top and decide whether the Dec 17 stop rule is met.
- Optional: allow web page fetches for this scheduled task, so slice 21 tomorrow can read the issue
  trackers (see the Dec 11 notice).

## Dec 18, 2026: slice 21 (Scout 4, in part; new smoke request; three racy tests fixed)

**Actions result of the last push**

- Run 50183800246, workflow `test`, on `autopilot` at 87402f1 (Dec 17 log): concluded success.
- Run 50183800143, workflow `loadgen-mock`, on `autopilot` at 87402f1: concluded success.
- The Dec 17 `gpu-run` run 50182069074 was read and logged yesterday.

**A racy test, found and fixed before anything was pushed**

- The first full run today had 1 failure:
  `test_in_flight_fault_changes_the_request_that_arrives_while_another_is_served[True]` in `tests/test_mock_batch.py` read `in_flight == 0` right after an
  answer. The mock counts a request out just after its last byte is sent, so this can read 1. Same
  race as on Dec 8, in another test.
- To find every test with this race, the mock's count was made 50 ms late for one run (not
  committed). 4 failed: both cases of that test,
  `test_in_flight_count_ignores_refused_requests_and_scripted_500s`, and
  `test_neighbour_fault_changes_a_request_served_next_to_one_with_another_length`. These three tests
  now wait for the count to reach 0. With the late count the suite then passed (688 passed, 8
  skipped), and without it as well. Only tests changed. Commit b31ecba.

**Today's request: smoke, refused at the token check**

- The local budget check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222
  dollars. Pushed `runs/requests/2026-12-18-smoke.json` (kind `smoke`, limit 30 minutes) in a2d1b47.
- Run 50410620626, workflow `gpu-run`, on a2d1b47: concluded failure, as expected for a refusal. The
  driver refused at the token check at 23:30:15 UTC: "MODAL_TOKEN_ID does not start with ak-" and
  "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 671ca08 with `results/runs/2026-12-18-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on a2d1b47: concluded success (runs 50410620657 and 50410620635).

**Slice 21 done in part (notes and one test file)**

- Not done: reading the candidate pages. Eight pages were asked for and all were refused, because
  the fetch needs an approval. Not worked around. No candidate was dropped or re-ranked on
  thread news. The Dec 4 status stands, with its age written next to it.
- Done: the commands for vLLM 40896 (cold and warm, three arms) and 58899 (two processes) through
  this repository's correctness suite, on vLLM 0.35.0. 27433 needs upstream's own pytest suite and
  stays with Armaan. The older script commands now install 0.35.0.
- Read in released source on PyPI (vllm 0.20.2, 0.30.0 and 0.35.0, torch 2.14.0), nothing run. The six
  findings, with files and what is inference, are in `UPSTREAM.md`, "Status on Dec 18, 2026".

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 18)**

- Slice 21 marked done in part. Slice 22 gives each server process empty cache directories. The 40896
  request is planned with slice 27 (estimate 0.39 dollars). Slice 29 names the model code difference.
  No slice added or removed; end date still Jan 3, 2027.

**Tests**

- New `tests/test_upstream_commands.py`, 5 tests, written first and seen failing (5 failed, because
  `UPSTREAM.md` had no marked blocks). They take the command blocks out of `UPSTREAM.md` and run
  them with bash against the mock: the blocks name the current release and their model; the cold and
  warm block sends 28 requests and nothing before them; the restart block exits 1 and names the
  position when output changes between processes.
- `uv run --python 3.11 pytest -q` (the version CI uses): 693 passed, 8 skipped.
- `uv run --python 3.13 pytest -q`: 693 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 40 files already
  formatted.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 22: Modal entry point for correctness (code part). Its request waits for a smoke request that
  succeeds, so the day's request is a new smoke request if the secrets are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it next.

## Dec 19, 2026: slice 22a (correctness runner; slice 22 split in two; new smoke request)

**Actions result of the last push**

- Run 50411706434, workflow `test`, on `autopilot` at 05e6a00 (Dec 18 log): concluded success.
- Run 50411706576, workflow `loadgen-mock`, on `autopilot` at 05e6a00: concluded success.
- The Dec 18 `gpu-run` run 50410620626 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The suite passed on 05e6a00 plus the request file (694 passed, 8 skipped, Python 3.11), and the
  local budget check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-19-smoke.json` (kind `smoke`, limit 30 minutes) in commit d0137b6.
- Run 50553094052, workflow `gpu-run`, on d0137b6: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:32 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed e6f5294 with `results/runs/2026-12-19-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on d0137b6: concluded success (runs 50553094060 and 50553094050).

**Slice 22a done (code)**

- Slice 22 was too big for one review, so it was split under rule 9. Today is the runner. The Modal
  app, the request kind and the smoke check of the two current images are slice 22b.
- New `bench/correctness_run.py`. `run_mode` takes the cells of one engine version and mode, starts
  the engine twice, sends the reference passes of both profiles in each process and the six
  conditions in the first, and writes `results/correctness/<cell>/` with `comparison.json` last.
  `engine_starts` starts the engine as a child process with empty cache directories, waits until it
  answers, and stops its whole process group.
- It refuses, before any engine starts: cells that cannot share a server, an installed engine version
  other than the one of the cells, and a result directory that exists. It also refuses to start when
  the port already answers, because the second reference pass could then reach the first process.
- `bench/matrix.py`: one comment changed, the conditions run on the first process. No number changed.
- Read in modal 1.5.5 (`runner.py`): `modal run` creates every function of an app before it starts.
  So slice 22b gets its own app file, and a wrong image tag there cannot stop the repeats.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 19)**

- Slice 22 split into 22a (done) and 22b. One slice added; the end date moves from Jan 3 to
  Jan 4, 2027. Slice 23 gains a check of SGLang's warm-up request.

**Tests**

- New `tests/test_correctness_run.py`, 25 tests, written first and seen failing (the file stopped at
  collection: no module `correctness_run`). They cover: the files of each cell; which request is
  cold; what each process is sent; a batch fault and a restart fault are told apart; the cases that
  stop a run and the ones that do not; the refusals above; the cache directories and mode variables;
  and, with the mock as a real child process, start, stop, a server that exits, one that never gets
  ready, and a worker that outlives its parent.
- Two lines were broken on purpose (the stop of the process group, the removal of an inherited mode
  variable). One test failed each time, the one written for it. Both were put back.
- The new file was run 6 times in a row: 25 passed each time.
- `uv run --python 3.11 pytest -q` (the version CI uses): 719 passed, 8 skipped.
- `uv run --python 3.13 pytest -q`: 719 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 42 files already formatted.
- Not tested: the runner against a real engine. That needs a GPU and the Modal secrets.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 22b: Modal entry point for correctness. The day's request is a new smoke request if the
  secrets are still wrong, or r01 if one has succeeded.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it next.

## Dec 20, 2026: slice 22b (correctness app on Modal; slice 22b split in two; new smoke request)

**Actions result of the last push**

- Run 50553782269, workflow `test`, on `autopilot` at c0e99fc (Dec 19 log): concluded success.
- Run 50553782290, workflow `loadgen-mock`, on `autopilot` at c0e99fc: concluded success.
- The Dec 19 `gpu-run` run 50553094052 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The suite passed on c0e99fc plus the request file (720 passed, 8 skipped, Python 3.11), and the
  local budget check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-20-smoke.json` (kind `smoke`, limit 30 minutes) in commit 7aeedbe.
- Run 50694095985, workflow `gpu-run`, on 7aeedbe: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:22:04 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 61e144a with `results/runs/2026-12-20-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 7aeedbe: concluded success (runs 50694096139 and 50694096020).

**Slice 22b done (code)**

- Slice 22b was still too big for one review, so it was split under rule 9. Today is the shared
  server module and the Modal app. The request kinds and the smoke check of the current images are
  slice 22c.
- New `bench/engine_server.py`: the server command and the environment record, moved out of
  `modal_app.py` with no change to the commands. `modal_app.py` now lists the bench modules it
  imports (`LOCAL_MODULES`) and copies each into all three of its images.
- New `bench/modal_correctness.py`: one Modal app per engine version (four), each with one GPU
  function that calls `correctness_run.run_mode` for each mode asked for, and one entry point, for
  example `modal run bench/modal_correctness.py::vllm_0_35_0 --confirm`. Without `--confirm` it
  prints the estimate and launches nothing. A cell already in `results/correctness/` is refused
  before anything starts. Only cells with `comparison.json` are pulled back; an incomplete cell or a
  mode whose engine failed makes the entry point exit 1. The image keeps the files under
  `/root/inference-bench/bench/`, so the prompt set path in each result stays
  `bench/prompts/correctness_v1.jsonl`.
- Not checked against Modal: whether a recursive volume listing gives paths from the volume root or
  from the listed directory. The pull accepts both. Nothing was run on Modal.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 20)**

- Slice 22b split into 22b (done) and 22c. One slice added; the end date moves from Jan 4 to
  Jan 5, 2027. One app per engine version instead of per engine. The planned requests table gains
  the smoke check of the current images (with slice 22c).

**Tests**

- New `tests/test_modal_correctness.py`, 38 tests, written first and seen failing (the file stopped
  at collection: no module `engine_server`). They cover: the server helpers left `modal_app.py`; the
  server module imports neither Modal nor the correctness code; the server command of each
  correctness mode; every bench module that either app imports is in its image; the listed files,
  copied alone to an empty directory, import there and keep the prompt set path; one app per engine
  version with one function and one entry point; cells grouped by mode and the refusals; the staging
  directory; which files are pulled; and the local side of a run with fakes in place of Modal.
- `tests/test_correctness_cells.py`: two existing tests now call `engine_server.server_command`.
- Two lines were broken on purpose (a file left out of the correctness image list, `engine_server.py`
  left out of `modal_app.LOCAL_MODULES`). The tests written for each failed. Both were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 758 passed, 8 skipped.
- `uv run --python 3.13 pytest -q`: 758 passed, 8 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 45 files already formatted.
- Not tested: the app on Modal. That needs the Modal secrets.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 22c: request kinds for correctness and the smoke check of the current images. The day's
  request is a new smoke request if the secrets are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it next.

## Dec 21, 2026: slice 22c (correctness request kind; slice 22c split in two; new smoke request)

**Actions result of the last push**

- Run 50694870207, workflow `test`, on `autopilot` at 72dfe75 (Dec 20 log): concluded success.
- Run 50694870216, workflow `loadgen-mock`, on `autopilot` at 72dfe75: concluded success.
- The Dec 20 `gpu-run` run 50694095985 was read and logged yesterday.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The suite passed on 72dfe75 plus the request file (767 passed, Python 3.11), and the local budget
  check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-21-smoke.json` (kind `smoke`, limit 30 minutes) in commit 09519f8 at
  23:20 UTC. Its commit message has a typo in the session link; the commit is pushed and is not
  rewritten.
- Run 50924043074, workflow `gpu-run`, on 09519f8: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:35 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 590f8dd with `results/runs/2026-12-21-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 09519f8: concluded success (runs 50924043067 and 50924043104).

**Slice 22c done (code)**

- Slice 22c was too big for one review, so it was split under rule 9. Today is the `correctness`
  request kind. The smoke check of the current images, and the rule that a correctness request waits
  for it, are slice 22d.
- `bench/gpu_request.py`: a `correctness` request names `engine`, `version` and `modes` (all
  required, no `selection` or `repeats`). Its cells are the correctness cells of that engine version
  in the modes given, in that order, and its estimate is `matrix.correctness_estimate` of them at the
  ledger's container rate. Refused: an unknown engine, a version with no image, an empty or repeated
  mode list, an unknown mode, and a mode with no cells (SGLang 0.5.2 deterministic).
- `bench/gpu_run.py`: the command is
  `modal run bench/modal_correctness.py::<engine>_<version> --confirm --modes <modes>`. A request
  whose cell already has a directory in `results/correctness/` is bad input (exit 2), before launch
  and with no ledger row.
- No correctness request was pushed. None may be pushed before a smoke check of its image succeeds.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 21)**

- Slice 22c split into 22c (done) and 22d. One slice added; the end date moves from Jan 5 to
  Jan 6, 2027. One request is one engine version, so the SGLang correctness request becomes two
  (1.0.0, then the pin 0.5.2), one more request day.

**Tests**

- New `tests/test_correctness_request.py`, 35 tests, written first and seen failing (30 failed, 5
  passed: the 5 checked refusals or limits that already held). They cover: the kind and its GPU; the
  cells per engine version and mode order; 16 refusals each naming its field; the estimate and a
  limit below it; every engine version fits one request under the 60 minute cap; the command; the
  entry point the driver names exists in `modal_correctness.py` under the same name; no detach; the
  driver with a fake runner (time limit, L4 ledger row, record); and the refusal of a cell already in
  the results, while a cell of another version does not stop the request.
- `tests/test_gpu_request.py`: the row that used `correctness` as an unknown kind now uses
  `candidate`.
- Two lines were broken on purpose (the refusal of an existing cell turned off, the mode order
  sorted). One test failed each time, the one written for it. Both were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 802 passed.
- `uv run --python 3.13 pytest -q`: 802 passed.
- The Dec 20 runs reported 8 skipped; today's runs reported none. Not looked into today.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 46 files already formatted.
- Not tested: a correctness request on Modal. That needs the Modal secrets.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 22d: smoke check of the current images as a request kind, and the rule that a correctness
  request waits for it. The day's request is a new smoke request if the secrets are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it next.

## Dec 23, 2026: slice 22d (image smoke request kind and the wait rule; new smoke request)

**No run on Dec 22.** The scheduled task did not run on Dec 22, or ran and pushed nothing: there is
no Dec 22 commit, request or log entry. One day lost; the end date moves from Jan 6 to Jan 7, 2027.

**Actions result of the last push**

- Run 50924773848, workflow `test`, on `autopilot` at 69267df (Dec 21 log): concluded success.
- Run 50924773839, workflow `loadgen-mock`, on `autopilot` at 69267df: concluded success.
- The Dec 21 `gpu-run` run 50924043074 was read and logged on Dec 21.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:19 UTC, so the request went first to land inside the UTC day. The suite
  passed on 69267df plus the request file (803 passed, Python 3.11), and the local budget check said
  go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-23-smoke.json` (kind `smoke`, limit 30 minutes) in commit 5990d65 at
  23:21 UTC.
- Run 51462479557, workflow `gpu-run`, on 5990d65: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:51 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed beb9e47 with `results/runs/2026-12-23-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 5990d65: concluded success (runs 51462479625 and 51462479565).

**Slice 22d done (code)**

- New request kind `image_smoke` in `bench/gpu_request.py`: `engine` and `version` (required, same
  checks as a correctness request), no `modes`, `selection` or `repeats`, no GPU, estimate equal to
  its time limit. `Request` has a new field `image`, the engine version of a correctness or image
  smoke request.
- The wait rule: the budget check refuses a correctness request whose engine version has no run
  record in `results/runs/` with kind `image_smoke`, outcome `success` and the same engine and
  version. A record that cannot be read is skipped. `check` takes `records_dir`, by default `runs/`
  next to the ledger; the driver passes `results/runs/`.
- `bench/gpu_run.py`: an image smoke request runs `modal run bench/modal_correctness.py::smoke_<engine>_<version>`.
  Correctness and image smoke run records now carry `engine` and `version`.
- `bench/modal_correctness.py`: each of the four apps gains a CPU function `run_smoke_<entry>` and an
  entry point `smoke_<entry>`. One image object per engine version (`IMAGES`) is shared by the GPU
  function and the smoke function, so the smoke check builds exactly the image a correctness run
  uses. The smoke function has no GPU, no volume and a timeout of `SMOKE_TIMEOUT_S`. `image_check`
  checks the installed version, the engine import, the files, the bench imports in a fresh
  interpreter from the image's copy, the prompt set hash and a server command per mode.
- `bench/engine_server.py`: `import_result`, the rule `modal_app.py` already used for an engine
  import on CPU (success, or an error that only says there is no GPU). `modal_app.py` now calls it,
  with no change in behaviour.
- No image smoke or correctness request was pushed. The day's one request was the general smoke
  request above, and none may follow until a smoke check succeeds.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 23)**

- The lost Dec 22 run moves the end date to Jan 7, 2027.
- One image smoke request per engine version, pins included. The planned requests table has four
  image smoke rows in place of one, so 17 requests are planned after the first general smoke check
  that succeeds (14 on Dec 21). If days run short, the pin rows go last and drop first.

**Tests**

- New `tests/test_image_smoke.py`, 49 tests, written first and seen failing (47 failed, 2 passed: the
  2 were refusals whose expected words already appeared in the old error text). They cover: the kind
  and its fields; 8 refusals each naming its field; every engine version can be smoke checked; the
  estimate; the wait rule, and that only a successful image smoke of the same engine version counts
  (7 cases), and that a damaged record never counts; the default records directory; the command and
  that the entry point it names exists in the right app; the driver refusing a correctness request
  before the smoke with nothing launched or charged; an image smoke then a correctness request on
  the next day, end to end with a fake runner; a failed image smoke keeping the request waiting; the
  shared import rule; the container check on a copy of the image files (sound image, the SGLang pin,
  a wrong installed version, a failed import, a missing file, a changed prompt set); and the smoke
  function options (no GPU, fixed timeout, same image as the GPU function).
- `tests/test_correctness_request.py`: the repository fixture and the estimate test now hold a
  successful image smoke record, because a correctness request waits for one. `tests/test_modal_correctness.py`:
  each app now has four runnables (two functions, two entry points), not two.
- Two lines were broken on purpose (the wait rule turned off: 11 tests failed; engine and version
  left out of the run record: the end to end test failed). Both were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 852 passed.
- `uv run --python 3.13 pytest -q`: 852 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 47 files already formatted.
- Not tested: the smoke functions on Modal. That needs the Modal secrets.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 23: correctness section of the report (and, before the SGLang request, the warm-up check in
  the SGLang 1.0.0 source). The day's request is a new smoke request if the secrets are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it.

## Dec 24, 2026: slice 23a (correctness section of the report, SGLang warm-up check)

**Actions result of the last push**

- Run 51463796340, workflow `test`, on `autopilot` at ac7f60a (Dec 23 log): concluded success.
- Run 51463796262, workflow `loadgen-mock`, on `autopilot` at ac7f60a: concluded success.
- The Dec 23 `gpu-run` run 51462479557 was read and logged on Dec 23.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:19 UTC, so the request went first to land inside the UTC day. The suite
  passed on ac7f60a plus the request file (853 passed, Python 3.11), and the local budget check said
  go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-24-smoke.json` (kind `smoke`, limit 30 minutes) in commit 5da3110 at
  23:20 UTC.
- Run 51685421594, workflow `gpu-run`, on 5da3110: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:28 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 84764ec with `results/runs/2026-12-24-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 5da3110: concluded success (runs 51685421582 and 51685421624).

**Slice 23a done (code, and the SGLang source check)**

- `bench/report.py` has `correctness_section(directory)`. It reads every
  `results/correctness/<cell>/comparison.json` and writes a "Correctness" section under the existing
  tables of `results/summary.md`: one row per cell with its verdict, restart and cold results, one
  column per condition (how many outputs differ, from which token, failed requests, missing
  references), the largest logprob gap, and whether a mismatch fails or is reported only. Below the
  table: the prompt set and its hash, `max_tokens`, the profile settings, the reason for any "report
  only" row, the backend note when both vLLM versions are present, and any cell directory that has no
  `comparison.json` yet. The section says "one run of the suite per cell".
- With no `results/correctness/` directory the section is empty, and `results/summary.md` is byte for
  byte what it was: `python bench/report.py` was run on the repository and `summary.md` did not change.
  The chart PNG it rewrote differed in bytes only and was not committed.
- A damaged `comparison.json` stops the report with a message; it is never skipped.
- No real section was generated: no correctness result file exists yet.
- SGLang 1.0.0 source check (details in PLAN.md, Dec 24 edit): the server sends itself one warm-up
  request to `/generate` after `/model_info` answers, and `/v1/models` answers before that request
  has run. So the runner's readiness check can pass early, and the cold record would not be the first
  request of the process. The fix is slice 23b, before any SGLang correctness request.

**Plan changes (logged in PLAN.md, "Edits after the Nov 26 revision", Dec 24)**

- Slice 23 split into 23a (done today) and 23b (the runner waits for SGLang's warm-up, and carries
  the SGLang request). One slice added; the end date moves from Jan 7 to Jan 8, 2027.

**Tests**

- New `tests/test_report_correctness.py`, 26 tests, written first and seen failing (24 failed, 2
  passed: the 2 guard behaviour that already held, that `load` ignores the correctness directory and
  that the summary is unchanged without it). One fixture was wrong at first (a seeded cell run alone
  is the first profile of its process, so it does have a cold record) and was fixed to run both
  profiles of the SGLang pin together, as the runner does. The fixtures are made by running
  `correctness_run.run_mode` against the mock (clean, batch fault, restart fault), so they have the
  real file format; they live in pytest's temporary directories.
- Two lines were broken on purpose (the directory name check turned off; the backend note shown for
  any vLLM version): each made one test fail. Both were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 879 passed.
- `uv run --python 3.13 pytest -q`: 879 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 48 files already formatted.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 23b: the runner waits for SGLang's warm-up (read the pin 0.5.2 too). The day's request is a
  new smoke request if the secrets are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it.

## Dec 25, 2026: slice 23b (the runner skips SGLang's own warm-up request)

**Actions result of the last push**

- Run 51686120505, workflow `test`, on `autopilot` at 5644b01 (Dec 24 log): concluded success.
- Run 51686120447, workflow `loadgen-mock`, on `autopilot` at 5644b01: concluded success.
- The Dec 24 `gpu-run` run 51685421594 was read and logged on Dec 24.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:19 UTC, so the request went first to land inside the UTC day. The suite
  passed on 5644b01 plus the request file (880 passed, Python 3.11), and the local budget check said
  go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-25-smoke.json` (kind `smoke`, limit 30 minutes) in commit 8c88c6d at
  23:21 UTC.
- Run 51863471161, workflow `gpu-run`, on 8c88c6d: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:41 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 5b7f4fe with `results/runs/2026-12-25-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 8c88c6d: concluded success (runs 51863471193 and 51863471417).

**Slice 23b done (code, and the SGLang 0.5.2 source check)**

- The pin was read from the PyPI wheel (details and hashes in PLAN.md, Dec 25 edit). SGLang 0.5.2
  has the same warm-up as 1.0.0, `/v1/models` answers before it, and `/health` generates a token of
  its own once the server is up, with no switch to turn that off and no `/ready`. Both versions take
  `--skip-server-warmup`.
- Choice: SGLang correctness servers start with `--skip-server-warmup`, in both versions and every
  mode. `engine_server.correctness_command(engine, mode)` adds it; `server_command` and so the
  performance cells are unchanged. `bench/modal_correctness.py` uses the new command for the GPU run
  and for the image smoke check.
- `correctness_run.engine_starts` refuses an SGLang command without the flag before anything starts.
  Each process in `server.json` now has `server_warmup`: "skipped with --skip-server-warmup" for
  SGLang, "engine default" for vLLM.
- The image smoke check has a new check, `correctness_flags`: the commands built from the image's
  copy of `engine_server.py` must carry the engine's correctness flags.
- `bench/mock_server.py` can act like SGLang: `--self-warmup` (and `self_warmup=True`) sends itself
  one request at start and answers `/v1/models` once that request has its number, so it takes any
  cold fault of the process; `--skip-server-warmup` turns that off. `wait_for_warmup` waits for it.
- Not checked: whether vLLM sends itself an HTTP request after `/v1/models` answers (vLLM was not
  read for this). Not tested: that the installed SGLang accepts the flag on a GPU container; a wrong
  flag would stop the engine before any request, and the runner would report an engine error.
- No SGLang correctness request was pushed: it waits for its image smoke check, which waits for the
  secrets.

**Tests**

- New `tests/test_sglang_warmup.py`, 17 tests, written first and seen failing (15 failed, 2 passed:
  the 2 guard behaviour that already held, that the performance commands keep the warm-up and that a
  plain mock sends none). They cover: the SGLang correctness command in both modes, the vLLM command
  unchanged, the performance commands, the recorded choice, the correctness app using the new command
  twice; the mock's warm-up (served before `/v1/models` answers, skipped with the flag, absent by
  default, and taking the cold fault); the runner refusing an SGLang command without the flag; the
  choice in each process's details; a warm-up left on hiding a cold fault (the cold record says
  "match"); with the warm-up skipped, the cold fault found at position 5 in both processes and
  `server.json` recording the flag; a clean run passing; the image check of SGLang 1.0.0.
- `tests/test_correctness_run.py`: the exact details of a vLLM process now include `server_warmup`.
- Two lines were broken on purpose (the SGLang flag left out of `CORRECTNESS_FLAGS`: 6 tests failed;
  the mock ignoring `--skip-server-warmup`: 3 tests failed). Both were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 897 passed.
- `uv run --python 3.13 pytest -q`: 897 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 49 files already formatted.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 24: bootstrap core (`bench/bootstrap.py`). The day's request is a new smoke request if the
  secrets are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it.

## Dec 26, 2026: slice 24 (bootstrap core)

**Actions result of the last push**

- Run 51864456637, workflow `test`, on `autopilot` at cfafa68 (Dec 25 log): concluded success.
- Run 51864456650, workflow `loadgen-mock`, on `autopilot` at cfafa68: concluded success.
- The Dec 25 `gpu-run` run 51863471161 was read and logged on Dec 25.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:19 UTC, so the request went first to land inside the UTC day. The suite
  passed on cfafa68 plus the request file (898 passed, Python 3.11), and the local budget check said
  go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-26-smoke.json` (kind `smoke`, limit 30 minutes) in commit 9bbda88 at
  23:21 UTC.
- Run 52024162005, workflow `gpu-run`, on 9bbda88: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:53 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 16b4668 with `results/runs/2026-12-26-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on 9bbda88: concluded success (runs 52024162020 and 52024162040).

**Slice 24 done (code)**

- New `bench/bootstrap.py`, standard library only: `interval(sample, statistic=fmean, *, level,
  resamples, seed)` returns an `Interval` (estimate, low, high, level, n, resamples, seed, statistic
  name, method). `nearest_rank(sorted_values, q)` is the quantile rule.
- Method: sort the input, draw `resamples` samples of the same size with `Random(seed).randrange(n)`,
  sort the statistics of the resamples, take the ends by nearest rank at (1 - level) / 2 and
  (1 + level) / 2, worked out as exact fractions. The estimate is the statistic of the input.
- Defaults: level 0.95, 2000 resamples, seed 0. Refused with `BootstrapError`: fewer than 3 values,
  a value that is not a finite number (NaN, infinity, a string, None, a bool), a level outside
  (0, 1), fewer than 100 resamples or a non-integer count, a non-integer seed, a statistic that gives
  no finite number. The choices are in PLAN.md, Dec 26 edit.
- No result file was read or written. No number in any report changed.

**Tests**

- New `tests/test_bootstrap.py`, 45 tests, written first and seen failing (the module did not exist:
  collection error). They cover: a constant sample gives zero width; the same seed gives the same
  interval; another seed gives another interval with the same estimate; the order of the sample does
  not matter; one pinned interval; the interval contains the sample mean on 4 fixtures and 3 seeds;
  a sample 3 times wider gives an interval exactly 3 times wider with the same seed; level 0.99 is
  wider than 0.90; the median as statistic; the recorded fields and defaults; the input is not
  changed; too few values, bad values, bad levels, too few resamples, a bad seed and a bad statistic
  are errors; the nearest rank rule on a known list.
- The pinned values were produced by the module under Python 3.11 and 3.13 (the same on both) and
  checked by a separate script with no import of the module (ranks 25 and 975 of 1000).
- Two lines were broken on purpose (the input not sorted: 2 tests failed; the quantiles as floats
  instead of exact fractions: the pinned test failed, rank 26 instead of 25). Both were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 943 passed.
- `uv run --python 3.13 pytest -q`: 943 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 51 files already formatted.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 25: run sets (`bench/runs.py`). The day's request is a new smoke request if the secrets are
  still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it.

## Dec 27, 2026: slice 25 (run sets)

**Actions result of the last push**

- Run 52024636453, workflow `test`, on `autopilot` at 870d073 (Dec 26 log): concluded success.
- Run 52024636462, workflow `loadgen-mock`, on `autopilot` at 870d073: concluded success.
- The Dec 26 `gpu-run` run 52024162005 was read and logged on Dec 26.

**Today's request: smoke, refused at the token check (pushed first, before the slice)**

- The run started at 23:19 UTC, so the request went first to land inside the UTC day. The suite
  passed on 870d073 plus the request file (944 passed, Python 3.11), and the local budget check said
  go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-27-smoke.json` (kind `smoke`, limit 30 minutes) in commit caf1d63 at
  23:21 UTC.
- Run 52187371170, workflow `gpu-run`, on caf1d63: concluded failure, as expected for a refusal.
  The driver refused at the token check at 23:21:56 UTC: "MODAL_TOKEN_ID does not start with ak-"
  and "MODAL_TOKEN_SECRET does not start with as-". `modal` was never called.
- The commit step pushed 9c30a5c with `results/runs/2026-12-27-smoke.json` only. No ledger row;
  `results/SPEND.md` still has one row and a total of 0.2222 dollars.
- `test` and `loadgen-mock` on caf1d63: concluded success (runs 52187371179 and 52187371166).

**Slice 25 done (code)**

- New `bench/runs.py`, standard library only. `load_run_set(root, expected=None)` reads every pass
  `r01` to `r99` under `root` (default `results/repeats`) and returns a `RunSet`: the passes in
  order, the cells in matrix order with one `CellRun` per pass (summary, per-request records, setup),
  and the cells each pass lacks. `complete_cells()` gives the cells every pass has. `describe()` and
  `python bench/runs.py [root]` print it; bad input exits 2.
- Refused with `RunSetError`: runs set up differently (model, model revision, dtype, GPU, engine
  version, server flags or max_tokens within a cell; model, model revision, dtype, GPU and max_tokens
  across the set; more than one version per engine), a summary without records or records without a
  summary, a record count or failed count that differs from the summary, records from another cell,
  a time that is not a finite number of zero or more, a missing field, a file name that disagrees
  with its summary, a cell outside the matrix, a stray file or directory, an empty pass, no pass.
- The choices are in PLAN.md, Dec 27 edit. No result file was read or written. No number in any
  report changed. `python bench/runs.py` on the repository today prints "results/repeats: not a
  directory" and exits 2, because no repeats request has run.

**Tests**

- New `tests/test_runs.py`, 53 tests, written first and seen failing (the module did not exist:
  collection error). The fixture run sets are written into a temporary directory, with the summary
  shape copied from the committed `results/vllm-short-c8.json` and the record shape from
  `internal/loadgen/run.go`; every number in them is a fixture. They cover grouping by cell, matrix
  order, pass order, records and failed records, the recorded setup, the nocache cell, input files
  left unchanged, missing cells per pass, a narrowed expected list, the description, each mixing
  refusal (7 fields within a cell, version per engine, model across engines), commit and timestamp
  allowed to differ, each bad input listed above, and the command line exit codes.
- `test_the_committed_repeats_load` skips today: `results/repeats/` does not exist yet. It runs as
  soon as a repeats request has committed files.
- Two lines were broken on purpose. Comparing no setup fields within a cell: the server flags test
  failed (the other fields are also caught by the set-wide checks). Not sorting the passes: no test
  failed, because `r01` to `r99` already sort in number order by name, so the extra sort was taken
  out. Both were put back as described.
- `uv run --python 3.11 pytest -q` (the version CI uses): 996 passed, 1 skipped.
- `uv run --python 3.13 pytest -q`: 996 passed, 1 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 53 files already formatted.
- `go test ./...` in the cloud run: could not run, see the Nov 26 notice. No Go code changed. CI
  covers it; the next run reads the `test` and `loadgen-mock` results on this push.

**Next slice**

- Slice 26: intervals for request metrics. The day's request is a new smoke request if the secrets
  are still wrong.

**Armaan must do**

- Replace both Modal secrets: entry 1 in `RUN_THESE.md`. It is the one thing blocking every GPU run.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it.

## Dec 28, 2026: slice 26 (intervals for request metrics)

**Actions result of the last push**

- Run 52188059475, workflow `test`, on `autopilot` at b36800c (Dec 27 log): concluded success.
- Run 52188059497, workflow `loadgen-mock`, on `autopilot` at b36800c: concluded success.
- The Dec 27 `gpu-run` run 52187371170 was read and logged on Dec 27.

**Today's request: smoke, succeeded (pushed first, before the slice)**

- The suite passed on b36800c plus the request file (997 passed, 1 skipped, Python 3.11), and the
  local budget check said go: estimate and worst case 0.2222 dollars, ledger total 0.2222 dollars.
- Pushed `runs/requests/2026-12-28-smoke.json` (kind `smoke`, limit 30 minutes, no GPU) in commit
  8c0979b.
- Run 52407370796, workflow `gpu-run`, on 8c0979b: concluded success. The token check passed for the
  first time. `modal run bench/modal_app.py::smoke` ran from 23:21:32 to 23:22:21 UTC and returned 0.
  The checks for `cpu`, `vllm` and `sglang` all say ok: `matrix.py` imports in each image, and in the
  two engine images the load generator runs, the server command builds and the engine imports.
- The commit step pushed ca6b322 with the run record and a ledger row: 0.83 minutes, 0.0062 dollars,
  total 0.2284 dollars.
- What this does not show: that an engine starts on an L4. The first repeated pass will.
- `test` and `loadgen-mock` on 8c0979b: concluded success (runs 52407370784 and 52407370863).

**Slice 26 done (code)**

- New `bench/metrics.py`, standard library only. `cell_intervals(cell_runs)` takes the runs of one cell
  from `runs.load_run_set` and returns the throughput interval (over runs) and the p50, p95 and p99
  intervals of TTFT and latency (runs drawn first, then requests inside each run), with the number of
  runs, good requests and failed requests they came from.
- `bench/bootstrap.py` gained `nested_intervals`. The code it shares with `interval` moved into small
  helpers. `interval` gives the same results as before; its pinned test did not change.
- Refused: no runs, runs of two cells, fewer than 3 runs, a run where every request failed, and a
  summary whose percentiles are not the ones its records give.
- The choices are in PLAN.md, Dec 28 edit. No report calls this yet (slice 28), and no result number
  changed.

**Tests**

- New `tests/test_metrics.py`, 42 tests, written first and seen failing (the module did not
  exist: collection error). The percentile table is copied from `internal/stats/stats_test.go`, and a
  test fails if the two tables drift apart. One nested interval is compared with the same method
  written out separately in the test.
- `tests/test_loadgen_mock.py`: the clean run now also checks that the percentiles from the records
  equal the ones the Go program wrote, exactly.
- Five lines were broken on purpose, one at a time: not drawing runs, not drawing requests, not
  sorting the input, counting failed requests, and another rounding order in the percentile. Each made
  at least one test fail. All were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 1039 passed, 1 skipped (the committed
  repeats, which do not exist yet).
- `uv run --python 3.13 pytest -q`: 1039 passed, 1 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 55 files already formatted.
- `go vet ./...`, `gofmt` and `go test ./...` ran in the cloud run with Go 1.27.5: all passed (18
  tests). No Go code changed.

**Next slice**

- Slice 27: Scout 5, or the entry point of the vLLM 40896 request if the issue pages still cannot be
  fetched. It is due by Jan 1. The day's request is repeats r01, the first one on a GPU: 21 cells, one
  pass, estimated at 26.3 minutes and 0.55 dollars.

**Armaan must do**

- Nothing for the GPU runs.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com for this scheduled task, so the scout slices can
  read the issue trackers. Slice 27 needs it.

## Dec 29, 2026: slice 27a (cold and warm runner) and the first GPU request

**Actions result of the last push**

- Run 52408343137, workflow `test`, on `autopilot` at 8f8ec55 (Dec 28 log): concluded success.
- Run 52408343142, workflow `loadgen-mock`, on `autopilot` at 8f8ec55: concluded success.
- The Dec 28 `gpu-run` run 52407370796 was read and logged on Dec 28.

**Today's request: repeats r01, running (pushed first, before the slice)**

- The suite passed on 8f8ec55 plus the request file (1040 passed, 1 skipped, Python 3.11), and the
  local budget check said go: estimate 26.35 minutes and 0.5461 dollars, worst case 1.1400 dollars,
  ledger total 0.2284 dollars.
- Pushed `runs/requests/2026-12-29-repeats-r01.json` (kind `repeats`, 21 cells, one pass, one L4,
  limit 55 minutes) in commit 7368896 at 23:27 UTC.
- Run 52636789664, workflow `gpu-run`, on 7368896: at 23:33 UTC the driver step was running, so the
  token and budget checks had not refused it. No result was seen.
- The Modal pricing page could not be read today (the fetch needed an approval). The estimate uses
  the prices in `bench/matrix.py`, last compared with that page on Nov 26, 2026.
- `test` and `loadgen-mock` on 7368896: concluded success (runs 52636789657 and 52636789721).

**Slice 27a done (code)**

- The vLLM issue pages could not be fetched again, so slice 27 became the entry point of the 40896
  request, as planned for that case. It was too big for one review and was split into 27a (the
  runner, today) and 27b (the Modal entry point and the request kind, tomorrow).
- New `bench/cold_warm.py`, standard library only. `run_arm` sends the prompt set twice to one fresh
  server, reads the vLLM cache counters before, between and after, and writes `first.json`,
  `second.json`, `server.json`, `cache.json` and `comparison.json`. The answer is exact, logprobs
  differ, tokens differ or unknown, and it says separately whether the cache did what the arm says.
- Nothing calls it on a GPU yet, and no result number changed. The choices are in PLAN.md, Dec 29 edit.
- `UPSTREAM.md` has a new status section from the released source of vLLM 0.36.0.

**Tests**

- New `tests/test_cold_warm.py`, 34 tests, written first and seen failing (the module did not exist:
  collection error). The mock has no prefix cache and no metrics page, so the counter readings in
  the tests are written by hand, and the metrics text is a fixture written from the names in the
  vLLM source, not copied from a real server. The first real run will show whether it matches.
- Nine lines were broken on purpose, one at a time: the fresh server check, the hits of the second
  pass, the logprob gap, the failed requests, the pause before a reading, a missing counter read as
  zero, the named cache flag, a counter that went down, and an extra request before the first pass.
  Each made at least one test fail. All were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 1074 passed, 1 skipped (the committed
  repeats, which do not exist yet).
- `uv run --python 3.13 pytest -q`: 1074 passed, 1 skipped.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 57 files already formatted.
- `go vet ./...`, `gofmt` and `go test ./...` ran in the cloud run with Go 1.27.5: all passed. No Go
  code changed.

**Next slice**

- Read the result of r01 first: does it load with `python bench/runs.py`, and does the ledger have its
  row. If it failed, fixing the cause comes before any new request.
- Slice 27b: the 40896 request kind. The day's request is the image smoke check of vLLM 0.35.0.

**Armaan must do**

- Nothing for the GPU runs.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com and modal.com for this scheduled task. Without it
  the issue threads stay as seen on Dec 4 and the GPU price stays as read on Nov 26.

## Dec 30, 2026: slice 27b (the 40896 request kind)

**Actions result of the last push**

- Run 52637916226, workflow `test`, on `autopilot` at 2e2215b (Dec 29 log): concluded success.
- Run 52637916396, workflow `loadgen-mock`, on `autopilot` at 2e2215b: concluded success.

**The Dec 29 request: repeats r01, succeeded**

- Run 52636789664, workflow `gpu-run`, on 7368896: concluded success. Commit 8fd9eac added the
  result files, the run record and the ledger row.
- 28.33 measured minutes against an estimate of 26.35, 0.5872 dollars, ledger total 0.8156 dollars.
- `python bench/runs.py` loads it: 21 of 21 cells, one run each. Every cell file says 0 errors.
  vLLM is 0.20.2 and SGLang 0.5.2, as pinned.
- The test that the committed repeats load ran for the first time (it was skipped until now) and passed.
- No table or chart uses r01 yet. That is slice 28.

**Today's request: image smoke, vLLM 0.35.0 (pushed first, before the slice)**

- The suite passed on 8fd9eac (1075 passed, none skipped, Python 3.11), the request tests passed with
  the new file, and the local budget check said go: estimate and worst case 0.2222 dollars.
- Pushed `runs/requests/2026-12-30-image-smoke-vllm-0.35.0.json` (kind `image_smoke`, limit 30
  minutes, no GPU) in commit 5e90ca3 at 23:21 UTC.
- Run 52861112194, workflow `gpu-run`: still queued at 23:31 UTC, with no runner assigned. `test`
  (52861112239) and `loadgen-mock` (52861112210) on the same commit were queued too, so the cause is not
  in the request. No result was seen.
- This check runs the code of 5e90ca3, from before the slice, so its image does not hold
  `cold_warm.py`. That file is standard library only, and a test imports it from a copy of the image
  files alone. The Dec 31 correctness request builds the image with the file in it.
- The Modal pricing page could not be read today (the fetch needed an approval). The estimates use
  the prices in `bench/matrix.py`, last compared with that page on Nov 26, 2026.

**Slice 27b done (code)**

- A request file of kind `cold_warm` now goes from the budget check to Modal and back:
  `gpu_request.py`, `gpu_run.py`, `modal_correctness.py`, `matrix.py`, `cold_warm.py`.
- It has not run on Modal, and no result number changed. The choices are in PLAN.md, Dec 30 edit.

**Tests**

- New `tests/test_cold_warm_request.py`, 41 tests, written first and seen failing (`matrix` had no list
  of images for this run: collection error). The test of the part that runs on the GPU was added after the
  code: it replaces the download, the volume and the engine, and checks the command and mode of each arm.
- `tests/test_modal_correctness.py`: the vLLM 0.35.0 app is now expected to have two more parts.
- Ten lines were broken on purpose, one at a time: the wait for the image check, the result directory
  in the driver and in the Modal file, `--confirm`, catching only engine errors, saving after each arm,
  the slowdown and the engine starts in the estimate, the file missing from the image, and the mode of an
  arm. Each made at least one test fail. All were put back.
- `uv run --python 3.11 pytest -q` (the version CI uses): 1117 passed.
- `uv run --python 3.13 pytest -q`: 1117 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 58 files already formatted.
- `go vet ./...`, `gofmt` and `go test ./...` ran in the cloud run with Go 1.27.5: all passed. No Go
  code changed.

**Next slice**

- Read the image smoke result first. If it succeeded, the day's request is correctness, vLLM 0.35.0.
  If it did not run or failed, push the check again (after a fix if one is needed) and move every
  later request one day.
- Slice 28: the report with intervals. Only r01 exists on Dec 31, and an interval needs 3 passes, so
  the code is written on fixtures and the regenerated report waits for result files (r03, Jan 3).

**Armaan must do**

- Nothing for the GPU runs.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: allow web page fetches from github.com and modal.com for this scheduled task. Without it
  the issue threads stay as seen on Dec 4 and the GPU price stays as read on Nov 26.

## Dec 31, 2026: slice 28a (report with intervals)

**Actions result of the last push**

- Run 52862709952, workflow `test`, on `autopilot` at cd055b3 (Dec 30 log): concluded success.
- Run 52862709919, workflow `loadgen-mock`, on `autopilot` at cd055b3: concluded success.

**The Dec 30 request: image smoke, vLLM 0.35.0, refused**

- Run 52861112194, workflow `gpu-run`, on 5e90ca3: concluded failure, as expected for a refusal. It was
  queued from 23:21 UTC and the driver ran at 00:00:22 UTC on Dec 31: "request date 2026-12-30 is not
  today (2026-12-31, UTC)". `modal` was never called. Commit 7dba5e9 added the run record. There is no
  ledger row, because nothing was launched.

**Today's request: image smoke, vLLM 0.35.0, again, succeeded (pushed first, before the slice)**

- The suite passed on 7dba5e9 plus the request file (1118 passed, Python 3.11), and the local budget
  check said go: estimate and worst case 0.2222 dollars, ledger total 0.8156 dollars.
- Pushed `runs/requests/2026-12-31-image-smoke-vllm-0.35.0.json` (kind `image_smoke`, limit 30 minutes, no
  GPU) in commit 0f1255a at 23:21 UTC.
- Run 53054671901, workflow `gpu-run`, on 0f1255a: concluded success. The image holds vLLM 0.35.0, the
  engine imports, every bench file is there (with `cold_warm.py`), the prompt set matches, and the
  server commands build for the default and deterministic modes.
- Commit 8192b9f added the run record and the ledger row: 4.51 minutes, 0.0335 dollars, total 0.8491
  dollars.
- What this does not show: that vLLM 0.35.0 starts on an L4. The correctness run will.
- `test` and `loadgen-mock` on 0f1255a: concluded success (runs 53054671915 and 53054671902).
- The Modal pricing page was not read today. The estimate uses the prices in `bench/matrix.py`, last
  compared with that page on Nov 26, 2026.

**Slice 28a done (code)**

- `bench/report.py` has a section "Repeated runs": per cell the runs, requests, failed requests, and the
  estimate with its interval for throughput, TTFT p50, p95, p99 and latency p95. It also writes a second
  chart with error bars, `results/tokens_per_sec_repeats.png`, once a cell has 3 runs.
- Waiting for result files: the regenerated report and the README table need r03 (Jan 4). That is slice
  28b. No file in `results/` was changed by the slice, and no result number changed.
- The choices are in PLAN.md, Dec 31 edit.

**Tests**

- New `tests/test_report_repeats.py`, 16 tests, written first and seen failing (16 failed: `report` had
  no `load_repeats`). Two of them had wrong expectations and were corrected after the code was there:
  one read an interval end that needs the full 2000 resamples from 200, and one forgot that cells no
  pass has are named too.
- Eight lines were broken on purpose, one at a time: the minimum number of runs, the length of the error
  bars, the nocache cells in the chart, the failed count, the cells no pass has, the order of the
  interval ends, the chart without an interval, and the order of the percentile columns. Each made at
  least one test fail. All were put back.
- The section and the chart were also looked at in a scratch directory, on three copies of r01. Those
  intervals mean nothing and were not kept.
- `uv run --python 3.11 pytest -q` (the version CI uses): 1134 passed.
- `uv run --python 3.13 pytest -q`: 1134 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 59 files already formatted.
- `go vet ./...`, `gofmt` and `go test ./...` ran in the cloud run with Go 1.27.5: all passed. No Go
  code changed.

**Next slice**

- Slice 29: candidate engine versions. The day's request is correctness, vLLM 0.35.0, both modes: the
  first correctness run on a GPU, estimated at 36 GPU minutes and 0.75 dollars.

**Armaan must do**

- Nothing for the GPU runs.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: start this scheduled task a few hours earlier. It starts at 23:19 UTC, so a wait of 40
  minutes for a GitHub runner loses the day's request, as on Dec 30.
- Optional: allow web page fetches from github.com and modal.com for this scheduled task. Without it
  the issue threads stay as seen on Dec 4 and the GPU price stays as read on Nov 26.

## Jan 1, 2027: slice 29 (candidate engine versions) and the first correctness request

**Actions result of the last push**

- Run 53055460147, workflow `test`, on `autopilot` at ca5110d (Dec 31 log): concluded success.
- Run 53055460148, workflow `loadgen-mock`, on `autopilot` at ca5110d: concluded success.
- The Dec 31 `gpu-run` run 53054671901 was read and logged on Dec 31.

**Today's request: correctness, vLLM 0.35.0 (pushed first, before the slice)**

- The suite passed on ca5110d plus the request file (1135 passed, Python 3.11), and the local budget
  check said go: estimate 36.01 minutes and 0.7463 dollars, worst case 1.2436 dollars, ledger total
  0.8491 dollars.
- Pushed `runs/requests/2027-01-01-correctness-vllm-0.35.0.json` (kind `correctness`, modes default and
  deterministic, one L4, limit 60 minutes) in commit ffc78ee at 23:20 UTC.
- Run 53215512598, workflow `gpu-run`, on ffc78ee: at 23:28 UTC the driver step was running, so the token
  and budget checks had not refused it. No result was seen.
- The limit is the full 60 minutes because nobody has timed the batch invariant mode on an L4. The
  estimate assumes it is 3 times slower. If the run hits the limit, no cell is pulled, so the next try
  would be one mode per request.
- `test` and `loadgen-mock` on ffc78ee: concluded success (runs 53215512552 and 53215512533).
- The Modal pricing page was not read today. The estimate uses the prices in `bench/matrix.py`, last
  compared with that page on Nov 26, 2026.

**Slice 29 done (code)**

- A request file of kind `candidate` now goes from the budget check to Modal and back:
  `gpu_request.py`, `gpu_run.py`, `matrix.py`, `modal_app.py`. One pass of the 12 vLLM cells on vLLM 0.35.0
  is estimated at 15.2 minutes and 0.32 dollars.
- It has not run on Modal, and no result number changed. The request of kind `repeats` runs the same
  command as before, but its code moved into a function both share. r02 (Jan 3) is the first run of it.
- The choices are in PLAN.md, Jan 1 edit.

**Tests**

- New `tests/test_candidate_request.py`, 31 tests, written first and seen failing (`matrix` had no list of
  candidates: collection error). One of them, on the version and the image of the container function, was
  added after the code, because two lines broken on purpose were not caught.
- Three existing tests changed. The refused kind in `tests/test_gpu_request.py` is now `gate`, since
  `candidate` is a real kind. The timeout test in `tests/test_gpu_run.py` now reads the functions of every
  app in `modal_app.py`, not only the first. The test that repeats never write to the top of `results/`
  follows the code into the shared function.
- Ten lines were broken on purpose, one at a time: the nocache cells, the wait for the image check, the
  numbering per run set, the r99 limit, the version check, the directory of the pull, the directory of the
  overwrite check, the app of the entry point, the image, and the version passed to the check. With the
  added test each made at least one test fail. All were put back.
- `modal run bench/modal_app.py::<name> --help` finds all four entry points with the locked client. That
  needs no token and launches nothing.
- `uv run --python 3.11 pytest -q` (the version CI uses): 1166 passed.
- `uv run --python 3.13 pytest -q`: 1166 passed.
- `uv run ruff check .`: all checks passed. `uv run ruff format --check .`: 60 files already formatted.
- `go vet ./...`, `gofmt` and `go test ./...` ran in the cloud run with Go 1.27.5: all passed. No Go
  code changed.

**Next slice**

- Read the correctness result first: the verdict of each of the 4 cells, and whether the ledger has its
  row. If the run failed, fixing the cause comes before any new request.
- Slice 30: the gate policy file. The day's request is vLLM 40896, cold and warm.

**Armaan must do**

- Nothing for the GPU runs.
- Decide whether the Dec 17 stop rule is met (see the Dec 17 and Dec 18 notices).
- Optional: say if the gate should also cover SGLang 1.0.0 (see the Jan 1 notice).
- Optional: start this scheduled task a few hours earlier. It starts at 23:19 UTC, so a wait of 40
  minutes for a GitHub runner loses the day's request, as on Dec 30.
- Optional: allow web page fetches from github.com and modal.com for this scheduled task. Without it
  the issue threads stay as seen on Dec 4 and the GPU price stays as read on Nov 26.
