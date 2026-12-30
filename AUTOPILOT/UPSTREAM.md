# Upstream issues this work could help with

Candidate open issues in vLLM and SGLang. The autopilot only reads. It never comments, reacts,
opens an issue or pull request, forks or stars, and it never writes the upstream patch. Armaan
chooses the issue, writes the patch and submits it himself.

**Dec 17, 2026 rule:** from that date, if this file has no issue with a reproduction, the top of
`LOG.md` says so.

## Status on Dec 29, 2026 (slice 27a, part of Scout 5)

**The issue pages could not be read again.** Three were asked for (vLLM 40896, 58899, 27433), and
each fetch needed an approval that nobody was there to give. This was not worked around. The thread
status of every candidate is still the one seen on **Dec 4, 2026**, now 25 days old. So the question
of this slice, what maintainers asked for in recent merged pull requests, is open and moves to
slice 33.

**What was checked instead: the released source of vLLM 0.36.0** (PyPI, uploaded Dec 25, 2026), next
to 0.35.0. Read, not run.

1. **40896 is now partly covered upstream, for one model family.**
   `tests/v1/determinism/test_batch_invariance.py` has a new test,
   `test_gdn_prefill_split_or_resumed_from_a_hit`. Its `hit` case sends one prompt twice with prefix
   caching on, asserts that the second answer has `num_cached_tokens`, and asserts equal tokens and
   equal logprobs. It is skipped unless `IS_GDN_MODEL`, which `utils.py` sets only when
   `VLLM_TEST_MODEL` names a model with a `linear_attention` layer type. It is the only test in that
   folder that mentions `num_cached_tokens`. Other test folders were not checked one by one.
2. **What this means for the contribution** (inference). A cold and warm test for the default test
   model, which has no such layers, was not found in 0.36.0, so the idea still stands. It is
   smaller now: the pattern exists, and `LLM_with_max_seqs` takes `enable_prefix_caching` since this
   release. It also means maintainers accept this kind of test. Someone may already be extending
   it, so the check for open pull requests matters more than before.
3. **0.36.0 changed how logprobs are computed in batch invariant mode.** Its docs page
   (`docs/features/batch_invariance.md`) says vLLM now "Computes every returned logprob (sampled,
   top-k and prompt) from contiguous FP32 logits". A logprob gap measured on 0.35.0 may not be there
   on 0.36.0. The planned request runs 0.35.0. Before anything is posted upstream, the result has to
   be repeated on the newest release.
4. **For 27433 and 71487 nothing changed on the L4.** The `"ada"` table of tuned matmul shapes has the
   same 5 shapes as in 0.35.0. `Qwen2ForCausalLM` still maps to the Transformers backend. The new
   docs list adds Qwen3.5, Qwen3.6 and Phi-4-mini as validated, so check that list before choosing a
   model.

**The two best candidates are unchanged**: vLLM 40896 first, vLLM 27433 (model coverage) second.
`bench/cold_warm.py` now runs the three arms of the 40896 commands below. The request goes out
about Jan 1, 2027. Its request kind (`cold_warm`) was added on Dec 30, 2026. It has not run yet.

## Status on Dec 18, 2026 (slice 21, Scout 4)

**The issue pages could not be read again.** Eight pages were asked for (vLLM 40896, 58899, 27433,
71487, 67275, pull requests 60074 and 64066, SGLang 48474). Every fetch needed an approval that
nobody was there to give, so no page was read. This was not worked around with another tool. The
thread status of every candidate is still the one seen on **Dec 4, 2026**, now 14 days old. Open
the page before acting on a candidate.

**What was checked instead**, in released source on PyPI (read, not run). The newest releases are
the same as yesterday: vllm 0.35.0 and sglang 1.0.0.

1. **vLLM 0.35.0 does not run this repository's model with the same code as the pin.** In
   `vllm/model_executor/models/registry.py`, `Qwen2ForCausalLM` (the class of Qwen2.5) maps to
   vLLM's own `qwen2` model in 0.20.2 and to the generic Transformers backend
   (`TransformersForCausalLM`) in 0.35.0. So a difference between the pin and 0.35.0 can come from
   the model code and not only from the engine. Any comparison of the two must say so.
2. **The suite's cold check cannot show 40896.** vLLM 0.35.0 reuses full cache blocks only
   (`get_computed_blocks` in `vllm/v1/core/kv_cache_manager.py`), and the default block is 64 tokens
   (`DEFAULT_BLOCK_SIZE` in `vllm/config/cache.py`; it was 16 in 0.20.2). The cold request of
   `--fresh-server` is the first prompt of the set, `short-01`, which is 24 bytes long and cannot
   fill a block of 64. Its repeat never reads the cache. The commands below send the whole prompt
   set twice to one server instead, so the medium prompts run cold and then warm. (The second
   prompt of `cold_warm.py` in the 40896 entry has the same limit. Its first prompt is long enough.)
3. **58899 may already be gone in batch invariant mode on 0.35.0.** vLLM 0.35.0 sets
   `torch._inductor.config.batch_invariant = True` (`batch_invariant.py`, line 1518). vLLM 0.30.0,
   the version in the issue, has no such line. In torch 2.14.0, which 0.35.0 requires, that option
   makes `filter_reduction_configs_for_determinism` keep one config per reduction kernel, so
   there is nothing left to pick by timing. Inference from reading the code, not verified by a run.
   Whether this came from pull request 60074 is not known.
4. **One choice by timing seems to remain on 0.35.0** (inference, not verified). vLLM sets
   `benchmark_combo_kernel = not deterministic` (`vllm/config/compilation.py`, line 1176) and reads
   Inductor's `deterministic` there, not `batch_invariant`. With that switch on, torch times the
   kernels to decide whether to join them (`speedup_by_combo_kernel` in
   `torch/_inductor/scheduler.py`). Whether joining changes any output bit was not checked. It is a
   question to test, not a finding to report.
5. **A restart on the same machine is not a fresh start.** vLLM sets `TRITON_CACHE_AUTOTUNING=1` by
   default (`vllm/env_override.py`, also in 0.30.0), which saves autotuning results on disk. A
   second process could read the first one's pick, and then both would agree for the wrong reason.
   The restart commands below give each process empty cache directories.
6. **This repository's model does not have the kernel of 58899.** The issue is about Qwen3's norm on
   q and k. vLLM's `qwen3.py` describes Qwen2 attention as "QKV bias and opt-in q/k-norm", off unless
   the model config asks for it. So the 58899 commands use `Qwen/Qwen3-0.6B`, and the correctness
   cells on Qwen2.5 can neither confirm nor clear that issue. (The Qwen2 code of the Transformers
   library itself was not read.)

**The two best candidates are unchanged** (on the Dec 4 thread status): vLLM 40896 first, vLLM
27433 (model coverage) second. 58899 drops further, because of points 3 and 6. SGLang still has
no candidate. Nothing was moved to "Dropped", because no page could be read.

### Commands through this repository's correctness suite

Run from the repository root with a server on port 8000. They need one L4.
`tests/test_upstream_commands.py` runs both client blocks against the mock server, which shows that
the commands work. None has been run against vLLM.

**40896, cold and warm.** Three arms, each with a freshly started server:

```
pip install vllm==0.35.0
# cache-on
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85 --enable-prefix-caching
# cache-off
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85 --no-enable-prefix-caching
# batch-invariant
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85 --enable-prefix-caching
```

Client block, once per arm, with nothing else sent to the server before it. First
`export ARM=cache-on MODE=default`, then `ARM=cache-off MODE=default`, then
`ARM=batch-invariant MODE=deterministic`:

<!-- suite: 40896 -->
```
for RUN in first second; do
  python bench/correctness_client.py reference --url http://127.0.0.1:8000 \
    --model Qwen/Qwen2.5-7B-Instruct --max-tokens 64 --profile greedy --seed 0 \
    --engine vllm --engine-version 0.35.0 --mode "$MODE" \
    --out "results/correctness/40896-$ARM-$RUN.json"
  curl -s http://127.0.0.1:8000/metrics | grep "^vllm:prefix_cache_hits_total"
done
python bench/correctness_compare.py "results/correctness/40896-$ARM-first.json" \
  --second-reference "results/correctness/40896-$ARM-second.json" \
  --out "results/correctness/40896-$ARM.json"
```

How to read it. The line named "restart" compares the two passes; here that means cold against
warm. The hit counter must rise during the second pass in the two arms with the cache on, or the
arm shows nothing. Each long prompt starts with the same text as a medium one, so in the first
pass only the medium prompts are fully cold. The issue predicts mismatches, or equal tokens with a
logprob gap above 0, in `cache-on`, and a gap of 0 in the other two arms. The verdict looks at
tokens only, so a "pass" with a gap above 0 still shows the issue. Estimate with the rates in
`bench/matrix.py`, not a measurement: 19 GPU minutes and 0.39 dollars for the three arms.

**58899, two processes.** Start the server with the command below, run the client block with
`RUN=first`, stop the server, start it again with the same command, and run the block with
`RUN=second`. Use `MODE=deterministic` as written, or `MODE=default` without `VLLM_BATCH_INVARIANT=1`:

```
VLLM_CACHE_ROOT=$(mktemp -d) TRITON_CACHE_DIR=$(mktemp -d) VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-0.6B --dtype bfloat16 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85 --no-enable-prefix-caching
```

<!-- suite: 58899 -->
```
python bench/correctness_client.py reference --fresh-server --url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-0.6B --max-tokens 64 --profile greedy --seed 0 \
  --engine vllm --engine-version 0.35.0 --mode "$MODE" \
  --out "results/correctness/58899-$MODE-$RUN.json"
if [ "$RUN" = second ]; then
  python bench/correctness_compare.py "results/correctness/58899-$MODE-first.json" \
    --second-reference "results/correctness/58899-$MODE-second.json" \
    --out "results/correctness/58899-$MODE.json"
fi
```

Two processes may pick the same config by chance, so a pass here does not clear the issue. The
script `restart_pick.py` in the 58899 entry forces the pick and is the stronger test.

**27433, model coverage.** The maintainers ask for a run of their own pytest suite, so it has no
command here and stays with Armaan, with the steps in its entry.

## Status on Dec 11, 2026 (slice 15, Scout 3, partly done)

**What could not be done today.** The issue and pull request pages could not be read. Each page
fetch needed an approval that nobody was there to answer in this scheduled run, so the fetch was
never sent. This was not worked around. So the status of 27433, 40896, 58899 (and pull requests
60074 and 64066), 71487, 67275, SGLang 48474, 50045 and 39597 is still as seen on Dec 4, 2026.
No candidate was dropped today, because nothing new was learned about any of them. The thread
follow-up moves to slice 21 (Scout 4), which reads every candidate page again before it writes
the final reproduction commands.

**What was done today, from released source on PyPI** (the same method as slice 2; the files
were downloaded and read, nothing was run):

- Newest releases on PyPI on Dec 11, 2026: **vllm 0.35.0** (files uploaded Dec 8, 2026) and
  **sglang 1.0.0** (uploaded Dec 1, 2026). Both are newer than the releases recorded on Nov 27.
  The reproduction commands below still say 0.34.0; slice 20 chooses the current release for the
  correctness cells, and slice 21 updates the commands to match.
- **vLLM, tuned batch invariant matmul table for the L4 (sm_89).** Read in the 0.35.0 source
  archive, file `vllm/model_executor/determinism/batch_invariant_configs.py` (the function moved
  there; it is no longer in `vllm/model_executor/layers/batch_invariant.py`).
  `_get_tuned_matmul_arch_family` returns `"ada"` for compute capability 8.9:
  `if capability.major == 8 and capability.minor == 9: return "ada"`. The table
  `_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS` has an `"ada"` entry with 5 shapes (N, K):
  (12288, 2048), (2048, 6144), (4096, 2048), (151936, 2048), (2048, 2048). Shapes not in the table
  use one default config (`_get_matmul_config` returns `default` when
  `device_configs.get((N, K))` is None). Only bf16 uses the table. A100 (8.0) gets no family at
  all, which matches what 71487 reports.
  - Inference, not verified: those 5 shapes are the linear layers of `Qwen/Qwen3-1.7B` (hidden
    size 2048, MLP size 6144, vocabulary 151936), the default model of the upstream test suite.
  - UNVERIFIED (the model config could not be read here: huggingface.co is not reachable from
    this run): `Qwen/Qwen2.5-7B-Instruct`, this repository's model, has hidden size 3584 and MLP
    size 18944, so its shapes would be (4608, 3584), (3584, 3584), (37888, 3584) and
    (3584, 18944). None of these is in any family's table in 0.35.0 (checked against all four:
    ada, hopper, blackwell, sm120). If the config confirms the sizes, batch invariant mode on an
    L4 runs this model on the default config for every linear layer, the same situation 71487
    describes for the A100.
  - A second effect, read in `vllm/config/vllm.py` (0.35.0): when the model's shapes are in the
    table, batch invariant mode turns on breakable CUDA graphs and runs without `torch.compile`;
    when they are not, that switch stays off. So for this repository's model the compiled path,
    where 58899's Inductor config pick happens, is the one that runs. Whether 0.35.0 contains pull
    request 60074 was not checked.
  - What this changes: the 71487 lead gets stronger. An L4 throughput comparison of this model
    with the mode on and off would be data for a card that has a table but not for this model.
    It still needs PLAN.md slice 20 before it has a reproduction.
- **SGLang, per-request seed outside deterministic mode (48474).** Read in the wheels of 0.5.23
  and 1.0.0, file `sglang/srt/sampling/sampling_batch_info.py`. On both, the completions route
  passes the request's `seed` on as `sampling_seed` (`serving_completions.py`).
  - **0.5.23: the issue's claim holds.** The seed tensor is built only `if enable_deterministic`,
    `else None`, so outside deterministic mode the seed is dropped.
  - **1.0.0: it no longer holds for this repository's setup.** A new helper `_rows_with_seed`
    keeps the seed of each row that sets one and has `top_k > 1` (any temperature above 0, since
    temperature 0 sets `top_k = 1`), and the comment says: "A deterministic run defaults to 42;
    otherwise the row stays random." The one exception is speculative decoding, which logs
    "sampling_seed is ignored with speculative decoding unless --enable-deterministic-inference is
    set." This repository does not use speculative decoding. The sampler also forces the
    `pytorch` sampling backend for seeded rows, with the comment "Seeded draws must not depend on
    the row's batch slot".
  - What this changes for PLAN.md slice 19: on SGLang 1.0.0 a seeded request in default mode is
    expected to repeat, so a mismatch is a finding, not an expected difference. On 0.5.23 and on
    the pin 0.5.2 (no deterministic mode at all) it is expected to differ and is reported, not
    failed. Whether 48474 was closed by this change was not seen (the page could not be read).
- **vLLM 0.35.0 test suite, for the 27433 and 40896 steps.** `tests/v1/determinism/utils.py`
  still defaults to `Qwen/Qwen3-1.7B`, and `test_batch_invariance.py` reads the same environment
  settings with the same defaults as recorded on Dec 4. In 0.35.0 neither
  `test_batch_invariance.py` nor `test_online_batch_invariance.py` mentions a cold or warm cache;
  `test_batch_invariance.py` sets `enable_prefix_caching=False` in four places. So the cold and
  warm test suggested under 40896 is still not in the release (a duplicate check against open
  pull requests is still needed). The docs page in 0.35.0 still says "NVIDIA GPUs with compute
  capability 8.0 or higher".

**The two best candidates, as of Dec 11** (on the Dec 4 thread status, to be confirmed in
slice 21 before Armaan acts on either):

1. **vLLM 40896**, contribution: a cold and warm prefix cache test in batch invariant mode. A
   defect, no assignee, a maintainer invited a pull request, and the test is still missing in
   0.35.0.
2. **vLLM 27433, model coverage**, contribution: a validation run on an L4 and a `[Doc]` pull
   request. Labelled `good first issue`, the path is well worn (two docs pull requests from 8.x
   cards), and today's finding means the L4 path in batch invariant mode is mostly untuned for
   anything but the default test model, which is worth checking with a real run.

Kept but not marked: vLLM 58899 (a fix pull request already exists; the contribution is a
comment with L4 results) and the 71487 lead (no reproduction until slice 20).

## Status on Dec 4, 2026

Slice 9 (Scout 2) searched both trackers and read every lead left by slice 2. Result:

- **Three candidates with a reproduction** (exact commands, nobody has run them for this project
  yet), in this order:
  1. vLLM 40896: the first request on a fresh server differs from identical repeats when prefix
     caching is on. A defect, open, no assignee, no linked pull request, and a maintainer invited
     a pull request. This repository already runs vLLM with the cache on and off.
  2. vLLM 58899: greedy output changes between restarts, also in batch invariant mode, because
     an Inductor kernel picks its config by timing. Reported on an sm_89 card like the L4. A fix
     (pull request 60074) is open and waiting for review, so the useful contribution is an
     independent check on an L4, not a patch.
  3. vLLM 27433 (the "model coverage" part, from slice 2). A validation run, not a defect.
- **One lead with no reproduction yet**: vLLM 71487 and RFC 67275, the speed cost of batch
  invariant mode for `Qwen/Qwen2.5-7B-Instruct`, the model this repository benchmarks. It needs
  the engine modes of PLAN.md slice 20 before this repository can measure it.
- **SGLang still has no candidate.** The searches found SGLang issues on determinism, but each
  is about a hybrid or mixture-of-experts model, speculative decoding, or hardware other than
  NVIDIA, or already has a pull request. One SGLang issue (48474) matters for the design of the
  correctness suite and is recorded under "Design facts".
- Slice 15 (Scout 3) checks these again, drops stale ones and marks the two best.

Earlier status, Nov 27, 2026 (slice 2): one candidate (vLLM 27433), no reproduction of a defect,
no SGLang candidate.

A reproduction that needs a GPU can be run by the GPU workflow (see "GPU runs" in `PLAN.md`),
under the same budget and one request per day rules. The result file path is then recorded with
the candidate.

## What the two projects ask of a contributor

Read on Nov 27, 2026. These are the rules Armaan's own patch has to meet. They are summarised
here so he does not have to find them again. Quoted text is copied from the pages.

### vLLM

Sources: https://docs.vllm.ai/en/latest/contributing/ and
https://github.com/vllm-project/vllm/blob/main/AGENTS.md

- **Sign-off.** Every commit needs a `Signed-off-by:` line (the DCO). `git commit -s` adds it.
- **AI use.** The guide does not ban AI help. It bans pull requests with no human behind them:
  "Do not submit "pure agent" PRs. The human submitter is responsible for reviewing all changed
  lines, validating behavior end-to-end, and running relevant tests." AGENTS.md says the same more
  sharply: "Pure code-agent PRs are **not allowed**. A human submitter must understand and defend
  the change end-to-end." It adds that breaking its rules "can result in automatic banning".
  When AI tools gave real help, the pull request must say so in its description, and the commits
  must carry a trailer such as `Co-authored-by:`.
  The rule for this project is stricter than the guide: the autopilot writes no part of the
  upstream patch. Armaan writes it.
- **What an AI-assisted pull request description must contain** (AGENTS.md): why it does not
  duplicate an open pull request, the test commands that were run with the exact pytest summary
  line, model evaluation results when output or serving changes, and a clear statement that AI
  help was used.
- **Check for duplicates first.** AGENTS.md lists the searches to run before proposing a change
  (open pull requests that mention the issue number, and by keywords).
- **No busywork.** One-off pull requests for a typo or a style fix are not wanted.
- **Tests.** "Include sufficient tests to ensure the project stays correct and robust." Fixes to
  behaviour a user can see need a test through a real entry point (`LLM` or the OpenAI server).
  No one-off kernel benchmarks under `tests/`.
- **Docs.** A change a user can see must update the rendered docs in the same pull request.
- **Title.** Bracketed tags first, for example `[Bugfix][Scheduler] Fix priority handling`.
  `[Doc]` or `[Docs]` for documentation.
- **Size.** More than 500 changed lines of architecture needs an RFC issue first.
- **Limit.** A contributor without write access may have at most 6 open pull requests.
- **CI.** Upstream CI does not start by itself on a new contributor's pull request. A reviewer
  starts it. The guide says not all unit tests pass on CPU, so local CPU runs are not enough.

### SGLang

Source: https://docs.sglang.io/docs/developer_guide/contribution_guide

- **Fork and branch.** New contributors work from a fork, on a branch, never on `main`.
- **Formatting.** `pre-commit run --all-files` must pass before the pull request is opened.
- **Tests.** Unit tests live under `test/registered/unit/` and mirror the source tree. Tests
  registered for CI must use `CustomTestCase`. Tests that need a server follow
  `test/registered/README.md`.
- **Accuracy.** "If your code changes model output, run an accuracy evaluation appropriate for
  the affected model and feature." The guide's own example is a GSM8K run, and it warns that this
  check "can have significant variance (1%-5%) in accuracy due to batching and the
  non-deterministic nature of the inference engine". (The range is written with a dash on the
  page.)
- **Title.** `[Type] scope: title`, checked by CI. Types: `Feat`, `Fix`, `Refactor`, `Perf`,
  `Doc`, `Test`, `CI`, `Chore`, `Misc`.
- **Review.** Read on Dec 4, 2026 in `.github/MAINTAINER.md`
  (https://github.com/sgl-project/sglang/blob/main/.github/MAINTAINER.md): a bot assigns each pull
  request to a Merge Oncall. Each changed file protected by `.github/CODEOWNERS` needs one code
  owner approval, unless a Merge Oncall bypasses. The oncalls are listed by area. Those that
  matter here: Scheduler (`python/sglang/srt/managers`, `python/sglang/srt/model_executor`),
  KV Cache (`python/sglang/srt/mem_cache`), and Router, API (`python/sglang/srt/entrypoints`).
- **CI.** Only trusted contributors can start CI. A new contributor needs someone with permission
  to do it. MAINTAINER.md adds: a maintainer comments `/tag-and-rerun-ci`, and for an author
  without that permission a maintainer must approve each new push with `/approve-ci`. While
  issue 21065 is open ("CI Maintenance Mode") only pull requests that fix CI are merged.
- **Pull request template** (read Dec 4, 2026,
  https://github.com/sgl-project/sglang/blob/main/.github/pull_request_template.md): sections
  Motivation, Modifications, Accuracy Tests (when model output can change) and Speed Tests and
  Profiling (when speed can change), then a checklist: pre-commit formatting, unit tests, docs,
  accuracy and speed results, code style.
- **AI use and sign-off.** Neither the contribution guide, MAINTAINER.md nor the pull request
  template mentions AI-written changes or a sign-off line. That is what these three pages say,
  not proof that no rule exists elsewhere. The `.agents/skills` folder was not read.

## Engine versions and their deterministic modes

Checked on Nov 27, 2026 against the release files on PyPI, not against memory.

| | vLLM | SGLang |
|---|---|---|
| Pinned in this repository | 0.20.2 | 0.5.2 |
| Pin released on PyPI | May 10, 2026 | Sep 11, 2025 |
| Newest release on PyPI on Nov 27, 2026 | 0.34.0 (Nov 16, 2026) | 0.5.23 (Oct 30, 2026) |
| Newest release on PyPI on Dec 11, 17 and 18, 2026 | 0.35.0 (Dec 8, 2026) | 1.0.0 (Dec 1, 2026) |
| Deterministic mode | `VLLM_BATCH_INVARIANT=1` | `--enable-deterministic-inference` |
| Does the pin have it | Yes | **No** |

**vLLM 0.20.2.** The source archive on PyPI has the setting in `vllm/envs.py`, a docs page
(`docs/features/batch_invariance.md`) and a test suite (`tests/v1/determinism/`). Three things
about the L4, which is an Ada Lovelace card with compute capability 8.9 (NVIDIA's table at
https://developer.nvidia.com/cuda/gpus):

- The 0.20.2 docs page says: "Batch invariance currently requires NVIDIA GPUs with compute
  capability 9.0 or higher", and names H100, H200, B100 and B200. The L4 is not on that list.
- The 0.20.2 code has a path for capability 8.x all the same
  (`enable_batch_invariant_mode` treats family 80 like family 100), and its test helper says:
  "Supports testing on Ampere and Ada Lovelace devices. Note: For devices with SM < 90, batch
  invariance does not support CUDA Graphs."
- The current docs page (https://docs.vllm.ai/en/stable/features/batch_invariance/, which is
  0.34.0) says "NVIDIA GPUs with compute capability 8.0 or higher".

So on the pin the mode exists, and whether it holds on an L4 is not promised by that version's
docs. That is a question the correctness run can answer with a result file. Nothing is claimed
here about the answer. `Qwen/Qwen2.5-7B-Instruct`, the model this repository uses, is on the
tested models list of both the 0.20.2 page and the current page.

**SGLang 0.5.2.** The wheel on PyPI has no match for `enable_deterministic_inference` or
`batch_invariant` in any Python file. The flag is not in 0.5.3rc0 (Sep 15, 2025) either. The
first final release with it is 0.5.3 (Oct 6, 2025). In 0.5.3 the mode accepts the attention
backends `flashinfer`, `fa3` and `triton`, turns the radix cache off unless the backend is `fa3`,
and forces the sampling backend to `pytorch`. 0.5.3 also ships
`python3 -m sglang.test.test_deterministic --n-trials <n> --test-mode <single|mixed|prefix>`,
which sends the same prompt in random batch sizes to a running server and counts unique outputs.
Later releases were not opened today, so what the mode accepts in 0.5.23 is not recorded yet.

**Current releases, read on Dec 17, 2026 (slice 20)** in the 0.35.0 source archive and the 1.0.0
wheel on PyPI:

- vLLM 0.35.0: `VLLM_BATCH_INVARIANT=1` is still the only switch, and its docs page still says
  "NVIDIA GPUs with compute capability 8.0 or higher" and lists `Qwen/Qwen2.5-7B-Instruct` as tested.
  `python -m vllm.entrypoints.openai.api_server` still works but warns that it goes away in 0.37.0
  in favour of `vllm serve`.
- SGLang 1.0.0: `--enable-deterministic-inference` accepts the attention backends `ascend`, `fa3`,
  `fa4`, `flashinfer`, `intel_xpu` and `triton`. With none given it picks `fa3` on "Hopper (SM90)
  and older architectures". The radix cache stays on for `ascend`, `fa3`, `fa4` and `triton` and is
  turned off for the others. The sampling backend is forced to `pytorch`.

**What follows for this project.** The SGLang half of the correctness suite cannot test a
deterministic mode on the pin. PLAN.md slice 20 now says how this is handled. Also worth
knowing: the two pins are eight months apart in age, so the existing one-run-per-cell comparison
is between a May 2026 vLLM and a September 2025 SGLang.

## How a candidate is recorded

```
### <engine> #<number>: <title as shown>

- Link:
- Status as seen, and the date seen: (open or closed, labels, assignee, last activity)
- Why it fits: (which part of this repository exercises it)
- Reproduction steps: (exact commands; say whether they need a GPU)
- Reproduction run by: (nobody yet / the GPU workflow on <date> / Armaan on <date>, with the
  result file path)
- What a fix or contribution would need: (tests the maintainers ask for, files likely involved)
- Notes from the thread: (what maintainers asked for; facts only)
```

A candidate counts as "with a reproduction" when its steps are exact commands that someone can
run without guessing. Whether the steps were actually run, and by whom, is recorded separately.

## Candidates

### vLLM #27433: [Feature]: Batch Invariant Feature and Performance Optimization (the "Model coverage" part)

- Link: https://github.com/vllm-project/vllm/issues/27433
- Status as seen, and the date seen: open on Nov 27, 2026. Opened Oct 23, 2025. Labels
  `batch-invariance`, `feature request`, `good first issue`. Four assignees (bwasti, PaulZhang12,
  yewentao256, sfeng33). 107 comments, last updated Nov 25, 2026. The issue body is a checklist.
  Unchecked on Nov 27: "FLASHINFER_MLA support" (help needed, waits on a FlashInfer issue),
  "Optimize the batch invariant performance" (help needed), and under "Nice to have": "Prefix
  caching support", AMD support, XPU support, speculative decoding support. Below the checklist:
  "Model coverage ... Help needed for validations of more models. 1. Test a model using the script
  in https://github.com/vllm-project/vllm/tree/main/tests/v1/determinism 2. Submit a PR updating
  the document".
  Seen again on Dec 4, 2026 in the issue list only (not reopened): still open, 110 comments, last
  updated Dec 3, 2026.
- Why it fits: the maintainers ask for exactly the kind of run this project is set up to make: one
  model, one GPU, same request alone and inside a batch, outputs compared. The correctness suite
  (PLAN.md Part D) makes the same comparison over HTTP. The L4 (capability 8.9) is the cheap end
  of the supported range, and recent comments on the thread report validations on other 8.x cards
  (an RTX 4090 on Oct 14, 2026, an A100 on Oct 23, 2026), each followed by a small docs pull
  request (61575, 63348). The contribution is a docs change with evidence, which a first-time
  contributor can write by hand.
- Limits of the fit, stated plainly: upstream already has the test suite, including an HTTP test
  (`test_online_batch_invariance.py`), so this repository's suite is a second, independent check
  and not a new idea. `Qwen/Qwen2.5-7B-Instruct` is already on the tested list, so validating it
  again adds no line to the docs. A contribution needs a model that is not on the list and fits in
  the L4's 24 GB. Choosing it is Armaan's call. The list is at
  https://docs.vllm.ai/en/latest/features/batch_invariance/#tested-models
- Reproduction steps (need a GPU with compute capability 8.0 or higher; written from the vLLM
  contribution guide and AGENTS.md as read on Nov 27, 2026):

  ```
  git clone https://github.com/vllm-project/vllm.git
  cd vllm
  uv venv --python 3.12 --seed --managed-python
  source .venv/bin/activate
  VLLM_USE_PRECOMPILED=1 uv pip install -e .
  vllm download-kernels
  uv pip install -r requirements/test/cuda.in
  .venv/bin/python -m pytest tests/v1/determinism/test_batch_invariance.py -v
  ```

  The first five lines are the contribution guide's install for Python-only work. The test
  dependency line and the pytest form are from AGENTS.md. The two pages differ in small ways (the
  guide installs test dependencies from `requirements/common.txt` and `requirements/dev.txt`), so
  if the sixth line fails, the guide's form is the fallback:
  `uv pip install -r requirements/common.txt -r requirements/dev.txt --torch-backend=auto`.
  None of this has been run for this project.

  With no model set, the suite uses `Qwen/Qwen3-1.7B` (the default in
  `tests/v1/determinism/utils.py` on `main`, read Nov 27, 2026). That model is already on the
  tested list, so this first run only shows whether the suite passes on an L4. For a model that
  is not on the list, the last line becomes:

  ```
  VLLM_TEST_MODEL=<model id> .venv/bin/python -m pytest tests/v1/determinism/test_batch_invariance.py -v
  ```

  The suite turns batch invariant mode on by itself (`conftest.py`). On `main` it runs each test
  once per attention backend: `FLASH_ATTN`, `TRITON_ATTN` and `FLEX_ATTENTION` on CUDA. Expected
  output: the pytest summary line. A validation counts when every test passes. In 0.20.2 the test
  file reads these settings from the environment, which matter on a 24 GB card:
  `VLLM_NEEDLE_BATCH_SIZE` (default 128), `VLLM_GPU_MEMORY_UTILIZATION` (default 0.5),
  `VLLM_MAX_MODEL_LEN` (default 5120). Confirmed on Dec 4, 2026 in the file on `main`: the same
  three names with the same defaults, plus `VLLM_TEST_SEED` (12345), `VLLM_NEEDLE_TRIALS` (5),
  `VLLM_MIN_PROMPT` and `VLLM_MAX_PROMPT` (1024 and 2048 in the needle test).
- Reproduction run by: nobody yet. The GPU workflow cannot run these steps as written, because it
  runs this repository's Modal entry points and not upstream's pytest suite. Decided in
  slice 21: the run is left to Armaan and no entry point is added.
- What a fix or contribution would need: a pull request titled with `[Doc]` or `[Docs]` that adds
  the model to the tested models list in `docs/features/batch_invariance.md`, with the GPU, the
  dtype, the test command and the exact pytest summary line in the description, a
  `Signed-off-by:` line, and a note on AI help if any was used. A check first that no open pull
  request already adds the same model.
- Notes from the thread: 15 of the 107 comments were visible in the page read today, the first
  ones and the last ones. In them, people who validated a model posted the GPU, the dtype and the
  pass count, then linked a docs pull request. A comment from Oct 4, 2026 reports that a model on
  the tested list no longer started in batch invariant mode after a later change, which suggests
  the list can go stale and that a failing validation is as useful to the maintainers as a
  passing one. The middle of the thread has not been read.

### vLLM #40896: [Bug]: vLLM v1 with prefix caching: first request differs from subsequent identical requests at temperature=0

- Link: https://github.com/vllm-project/vllm/issues/40896
- Status as seen, and the date seen: open on Dec 4, 2026. Opened Apr 25, 2026 against vLLM
  0.19.0 on an H100. Labels `batch-invariance` and `bug`. No assignee. No linked branch or pull
  request. 12 entries in the thread, the last one on Dec 4, 2026.
- What the issue says: on a fresh server with prefix caching on (the default), the first
  `/v1/completions` request at temperature 0 can return output A, and identical repeats return a
  stable output B. With `--no-enable-prefix-caching` every run matches. Restarting the server
  brings A back for the first request.
- Notes from the thread (facts as posted, not checked here):
  - May 8, 2026, maintainer yewentao256: "we haven't fully supported deternism with prefix caching
    currently, feel free to explore more and have a pr towards this", pointing to 27433.
  - Aug 17, 2026, brianosaurus: on a recent `main` commit with `Qwen/Qwen3-0.6B`, greedy token ids
    matched cold and warm on an H100 and on an RTX 4090 (sm_89, like the L4), but logprobs did
    not, in default mode. With `VLLM_BATCH_INVARIANT=1` cold and warm were bit exact on both
    cards. The same post reports the same pattern on SGLang 0.5.9 on the RTX 4090, bit exact with
    `--enable-deterministic-inference`. Method: flush the cache, two cold runs (must match each
    other), then a warm run, cache reuse confirmed by the counter `vllm:prefix_cache_hits_total`.
  - Dec 4, 2026, GarvitAggarwal178: on an sm_86 laptop card, traces the cold and warm difference
    to two places: the unquantized linear layer (fixed in that test by routing it through the
    batch invariant matmul) and FlashAttention 2 split selection (fixed in that test by
    `max_num_splits=1`). Says these were diagnostic changes, not a proposed fix.
  - Related: vLLM 54487 (see below) is the same mechanism and two commenters there proposed to
    close it as a duplicate of 40896.
- Why it fits: this repository already runs vLLM with prefix caching on and off (21 cells). The
  correctness suite (PLAN.md Part D) sends the same prompt repeatedly and compares outputs, which
  is this issue's own test. The thread shows that token ids often match while logprobs do not,
  so the suite has to compare logprobs as well as token hashes to see it (PLAN.md slice 16 was
  edited for this on Dec 4, 2026).
- Reproduction steps (need one GPU; an L4 is enough for `Qwen/Qwen3-0.6B`; written Dec 4, 2026,
  not run). Save the script below as `cold_warm.py`. It uses only the Python standard library.
  It was checked on CPU against this repository's mock server (`bench/mock_server.py`), which only
  shows that it runs; the mock has no cache and no metrics.

  ```python
  """Send each prompt N times in a row to one server and compare every run with the first.

  Usage: python cold_warm.py BASE_URL MODEL [N]
  Start the server fresh before each use, so run 1 of the first prompt meets an empty cache.
  """

  import json
  import sys
  import urllib.error
  import urllib.request

  BASE, MODEL = sys.argv[1], sys.argv[2]
  N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
  PROMPTS = [
      "deterministic inference prompt " * 128,  # the prompt of vLLM issue 54487
      "Explain what a hash table is in two sentences.",  # one of the prompts of vLLM issue 58899
  ]


  def complete(prompt):
      body = {"model": MODEL, "prompt": prompt, "temperature": 0, "max_tokens": 32, "logprobs": 1}
      req = urllib.request.Request(
          BASE + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
      )
      with urllib.request.urlopen(req, timeout=600) as resp:
          lp = json.load(resp)["choices"][0]["logprobs"]
      return lp["tokens"], lp["token_logprobs"]


  def cache_hits():
      try:
          with urllib.request.urlopen(BASE + "/metrics", timeout=60) as resp:
              text = resp.read().decode()
      except urllib.error.HTTPError:
          return None
      lines = [x for x in text.splitlines() if x.startswith("vllm:prefix_cache_hits_total")]
      return sum(float(x.split()[-1]) for x in lines) if lines else None


  for p, prompt in enumerate(PROMPTS):
      runs = []
      for i in range(N):
          before = cache_hits()
          tokens, logprobs = complete(prompt)
          after = cache_hits()
          hit = None if before is None or after is None else after - before
          runs.append((tokens, logprobs))
          same = tokens == runs[0][0]
          gap = max(abs(a - b) for a, b in zip(logprobs, runs[0][1])) if same else None
          msg = f"prompt {p} run {i + 1}: cache hits {hit}, tokens same as run 1: {same}"
          print(f"{msg}, max logprob gap vs run 1: {gap!r}")
      distinct = len({tuple(t) for t, _ in runs})
      print(f"prompt {p}: {distinct} distinct token sequences in {N} runs")
  ```

  Then, with a fresh server for each of the three arms (stop the server with Ctrl+C after each
  script run):

  ```
  pip install vllm==0.35.0
  vllm serve Qwen/Qwen3-0.6B --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85
  python cold_warm.py http://127.0.0.1:8000 Qwen/Qwen3-0.6B 5 > cold_warm-default.txt

  vllm serve Qwen/Qwen3-0.6B --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85 --no-enable-prefix-caching
  python cold_warm.py http://127.0.0.1:8000 Qwen/Qwen3-0.6B 5 > cold_warm-nocache.txt

  VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-0.6B --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85
  python cold_warm.py http://127.0.0.1:8000 Qwen/Qwen3-0.6B 5 > cold_warm-batch-invariant.txt
  ```

  0.35.0 is the newest vLLM release seen on PyPI on Dec 18, 2026; use a newer one if there is
  one, and record it. Expected files: the three `cold_warm-*.txt`. What the issue predicts, if it
  shows on an L4: in `cold_warm-default.txt` run 1 of prompt 0 differs from runs 2 to 5 (other
  tokens, or the same tokens with a logprob gap above 0), and runs 2 to 5 show cache hits; in the
  other two files every gap is 0.0. A run where all three files show 0.0 is also a result worth
  reporting: it says the mechanism did not cross a visible boundary on this card and prompt. For
  `Qwen/Qwen2.5-7B-Instruct`, this repository's model, the same commands work with that model
  name.
- Reproduction run by: nobody yet. Decided in slice 21: it runs through this repository's
  correctness suite with the commands in "Status on Dec 18, 2026", as its own small request
  (PLAN.md slice 27).
- What a fix or contribution would need: the maintainer comment says default mode does not
  promise this. Two contributions a first-time contributor could defend:
  1. A test, not a fix: `tests/v1/determinism/test_batch_invariance.py` on `main` (read Dec 4,
     2026) has no test that names a cold or warm cache or compares a first request with a
     repeat; four of its `LLM(...)` setups turn prefix caching off explicitly. A test that runs
     one prompt cold, then warm, in batch invariant mode, and asserts identical logprobs would
     cover the unchecked "Prefix caching support" item of 27433. The other files in that folder
     (for example `test_online_batch_invariance.py`) were not read, so a duplicate check comes
     first.
  2. Docs: pull request 65962 ("[Docs] Clarify prefix-caching determinism expectations", linked
     from 54487) is open, so a docs change here would duplicate it. Not recommended.
  Either way: `Signed-off-by:`, the exact pytest summary line, and a note on AI help, as in
  "What the two projects ask of a contributor".

### vLLM #58899: [Bug]: Greedy output changes between restarts, also with VLLM_BATCH_INVARIANT=1: the q/k-norm + RoPE combo kernel picks its reduction config by timing

- Link: https://github.com/vllm-project/vllm/issues/58899
- Status as seen, and the date seen: open on Dec 4, 2026. Opened Sep 27, 2026 against vLLM 0.30.0.
  Label `batch-invariance`. No assignee. The fix, pull request 60074 ("[Bugfix][Compile] Pin
  Inductor kernel configs under VLLM_BATCH_INVARIANT",
  https://github.com/vllm-project/vllm/pull/60074), is open: opened Oct 5, 2026, reviews
  requested from eight code owners, none given on the page read Dec 4, 2026. It had the label
  `needs-rebase` on Oct 7 and Oct 15; whether it still has it was not clear from the page.
- What the issue says: Qwen3's fused q/k RMSNorm plus RoPE kernel has two Inductor configs that
  add up in a different order, and Inductor picks one by timing at first launch. So two fresh
  processes can give different greedy tokens for the same prompt, also in batch invariant mode,
  where the kernel is tuned in many places. The issue includes a script that pins the pick
  ("first" or "last") so the difference shows on any GPU without relying on timing.
- Why it fits: the issue was reported on an sm_89 card (RTX 6000 Ada), the same compute
  capability as the L4, and the pull request was tested on another sm_89 card (RTX 4000 Ada) with
  `Qwen/Qwen3-0.6B`. PLAN.md slice 18 already runs the reference pass twice; a run in two fresh
  server processes is the same comparison across restarts. The useful contribution while the
  pull request waits is an independent before and after check on an L4, posted on the pull
  request, which Armaan would write himself.
- Reproduction steps (need one GPU; written Dec 4, 2026 from the issue's own script, with the
  model changed to `Qwen/Qwen3-0.6B` so it fits on an L4; not run). Save as `restart_pick.py`:

  ```python
  """vLLM issue 58899: pin Inductor's autotune pick, generate greedily, save the token ids.

  Usage: python restart_pick.py first|last OUT.json
  """

  import json
  import os
  import sys

  os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # engine in this process, so the patch applies

  from torch._inductor.runtime import triton_heuristics as th

  PICK = sys.argv[1]


  def fixed_timings(self, *args, **kwargs):
      n = len(self.launchers)
      return {l: float(n - i if PICK == "last" else i) for i, l in enumerate(self.launchers)}


  th.CachingAutotuner.benchmark_all_configs = fixed_timings

  from vllm import LLM, SamplingParams

  llm = LLM("Qwen/Qwen3-0.6B", seed=0, max_model_len=2048, gpu_memory_utilization=0.6)
  prompts = [
      "The capital of France is",
      "Write a haiku about autumn leaves.",
      "Explain what a hash table is in two sentences.",
      "List three prime numbers greater than 100.",
      "Translate 'good morning' into Spanish and German.",
      "What is the derivative of x^3 + 2x?",
      "Describe the water cycle briefly.",
      "Give one tip for writing clean Python code.",
  ]
  sp = SamplingParams(temperature=0.0, max_tokens=64, logprobs=5)
  out = {p: list(llm.generate([p], sp)[0].outputs[0].token_ids) for p in prompts}
  json.dump(out, open(sys.argv[2], "w"), indent=1)
  ```

  Then, each line a fresh process:

  ```
  pip install vllm==0.35.0
  VLLM_BATCH_INVARIANT=1 python restart_pick.py first pick-bi-first.json
  VLLM_BATCH_INVARIANT=1 python restart_pick.py last pick-bi-last.json
  python restart_pick.py first pick-default-first.json
  python restart_pick.py last pick-default-last.json
  python -c "import json,sys; a,b=(json.load(open(f)) for f in sys.argv[1:]); print(sum(a[k]!=b[k] for k in a), 'of', len(a), 'prompts differ')" pick-bi-first.json pick-bi-last.json
  python -c "import json,sys; a,b=(json.load(open(f)) for f in sys.argv[1:]); print(sum(a[k]!=b[k] for k in a), 'of', len(a), 'prompts differ')" pick-default-first.json pick-default-last.json
  ```

  Expected files: the four `pick-*.json` and the two printed lines. The issue predicts that some
  prompts differ between "first" and "last" on a release without pull request 60074. To check the
  pull request itself, the same commands are run again on a build of its branch. The patch
  replaces a function inside `torch._inductor`, so it may need adjusting for the torch version
  that the chosen vLLM release installs; if `benchmark_all_configs` does not exist there, the run
  stops with an `AttributeError` and that is the first thing to record.
- Reproduction run by: nobody yet. This one cannot run through this repository's HTTP correctness
  suite as is, because it patches the engine process. Decided in slice 21: it
  stays a command list for Armaan. "Status on Dec 18, 2026" has a weaker check through the suite,
  and why the issue may already be fixed in 0.35.0.
- What a fix or contribution would need: no new patch, since 60074 exists. A comment with the L4
  results before and after the pull request, written by Armaan. A second route to the same
  symptom (a race while loading compile caches) was reported on Oct 27, 2026 in the thread and
  is addressed by a separate open pull request, 64066.

### vLLM #71487 and RFC #67275: speed of batch invariant mode on Ampere and Ada cards (lead, no reproduction yet)

- Links: https://github.com/vllm-project/vllm/issues/71487 and
  https://github.com/vllm-project/vllm/issues/67275
- Status as seen, and the date seen: 71487 open on Dec 4, 2026, opened Dec 3, 2026, label
  `batch-invariance`, no assignee, no pull request. A first-time contributor said on Dec 4 that
  they will take the A100 work. 67275 not reopened today; seen in the label list as open, last
  updated Nov 13, 2026.
- What the issue says: on an A100 (sm_80) the batch invariant matmul has no tuned config table,
  so every linear layer uses one default Triton config, and decode with
  `Qwen/Qwen2.5-7B-Instruct` is much slower with the mode on than off. The author proposes a
  generic config for shapes with no table entry and asks that any change shows no regression at
  any batch size, including prefill.
- Why it fits: `Qwen/Qwen2.5-7B-Instruct` on one L4 is exactly what this repository benchmarks,
  and the gate (PLAN.md Part F) compares throughput between two run sets. Batch invariant mode on
  versus off on the L4 is the same comparison. Checked on Dec 11, 2026 in the 0.35.0 release (not `main`): the
  L4 has a table (`"ada"`), but with 5 shapes that do not include this repository's model, if
  its sizes are as recorded there (UNVERIFIED). See "Status on Dec 11, 2026". If so, L4 numbers
  for this model are new data for 67275.
- Reproduction steps: none yet. It needs the engine modes of PLAN.md slice 20 (vLLM with
  `VLLM_BATCH_INVARIANT=1` as a mode). After slice 20 it is one performance pass per mode through
  the GPU workflow, with this repository's load generator.
- What a contribution would need: measured numbers with the method stated, posted by Armaan to
  67275 or 71487. Not a code change.

## Design facts found while scouting

These are not candidates. They change how this repository's correctness suite should be built.

- **Compare logprobs, not only token hashes** (vLLM 40896, 54487). In several reports the greedy
  token ids were the same and only the logprobs moved. A suite that hashes tokens only would call
  those runs equal. PLAN.md slice 16 now records the returned logprobs too.
- **A cold first request is its own condition** (vLLM 40896, 54487). With prefix caching on, the
  first request on a fresh server takes a different path from its repeats (the last cached block
  is recomputed with a shorter query, as explained in 54487). The reference pass of the suite is
  that cold request when the server is fresh. PLAN.md slice 18 now names it.
- **Restarts are their own condition** (vLLM 58899). Output can change between two fresh
  processes with nothing else changed. Slice 18 already runs the reference pass twice; it should
  do so in two server processes, not one.
- **SGLang seeded sampling may need the deterministic flag** (SGLang 48474,
  https://github.com/sgl-project/sglang/issues/48474, open on Dec 4, 2026, opened Nov 4, 2026, no
  comments, no assignee). The issue says the per-request `sampling_seed` is honoured only with
  `--enable-deterministic-inference`. Not checked in SGLang's source; slice 15 checks it against
  the current release before slice 19 defines the seeded sampling profile. If it holds, seeded
  sampling on SGLang default mode is expected to differ from run to run and is reported, not
  counted as a defect. The issue asks for a separate option; it is a feature request from another
  project's maintainer and is not a candidate for Armaan.
  Checked on Dec 11, 2026 (slice 15) in the released wheels: true for 0.5.23, no longer true for
  1.0.0 without speculative decoding. See "Status on Dec 11, 2026".

## Searches made on Dec 4, 2026

All on the public GitHub issue pages, open issues, sorted by last update, first page only (25
results).

- vLLM, label `batch-invariance`: 66 open, 9 closed. Read: 40896, 58899, 59086, 54487, 71701,
  71487, and pull request 60074.
- vLLM, words `include_usage stream usage`: 10 open. None is about usage or token counts on the
  plain completions route with a dense model; they concern speculative decoding metrics, a Rust
  frontend, chat tool calls and one model family. No candidate.
- SGLang, word `deterministic`: 124 open. SGLang, words `"enable-deterministic-inference"`:
  31 open. Read: 48474, 47213.
- SGLang, words `"radix cache" temperature`: 49 open. Titles only; all are about other hardware,
  hybrid or mixture-of-experts models, or cache tiers this repository does not use.
- SGLang, words `usage stream include_usage`: 6 open. No candidate.
- Also read: SGLang `.github/MAINTAINER.md` and the pull request template (see "What the two
  projects ask of a contributor"), and the file list of `tests/v1/determinism` and the file
  `test_batch_invariance.py` on vLLM `main`.

## Leads left from slice 2, resolved on Dec 4, 2026

- vLLM 27433, "Prefix caching support": now covered by the 40896 candidate above.
- vLLM 59086 (AWQ on sm8x): closed when seen on Dec 4, 2026. Moved to "Dropped".
- vLLM 58899: now a candidate above.
- vLLM 67275: folded into the 71487 lead above.
- vLLM 58973 (speculative prefill and RMSNorm autotune): not opened. Dropped by title, see below.
- vLLM 67696 (CPU backend for batch invariance): not opened. Dropped by title, see below.
- SGLang 50045 (SGLang 1.0 release tracker): not opened today. It is a release tracker, not a
  defect; slice 15 looks at it once for any item about the OpenAI routes.

## Dropped

- **SGLang 10278: [Feature] Support deterministic inference with Batch Invariant Ops.**
  https://github.com/sgl-project/sglang/issues/10278 Seen Nov 27, 2026: closed as completed on
  Feb 20, 2026 by the inactivity bot, no assignee, labels `deterministic` and `enhancement`, all
  three sub-issues closed. The checklist in its body still shows unfinished items (for example
  radix cache support with FlashInfer, and speculative decoding), but a closed roadmap is not an
  open issue to help with. Kept here as background: it links the pull requests that built the
  mode (10645, 10678, 10694, 10651) and the test module `sglang.test.test_deterministic`.
- **SGLang 38695: [Feature] Unify the MoE router GEMM behind one gate layer.**
  https://github.com/sgl-project/sglang/issues/38695 Seen by title on Nov 27, 2026: the only open
  issue with the label `deterministic`, opened Sep 9, 2026, with a linked pull request (49668).
  Dropped by title: it is a refactor of mixture-of-experts code that already has a pull request,
  and this repository tests one dense model.
- **vLLM 59086: VLLM_BATCH_INVARIANT=1 is not batch-invariant for AWQ models on sm8x in the
  default mode.** https://github.com/vllm-project/vllm/issues/59086 Seen Dec 4, 2026: closed.
- **vLLM 54487: prefix-caching hash configuration changes deterministic repeated output.**
  https://github.com/vllm-project/vllm/issues/54487 Seen Dec 4, 2026: open, labels
  `batch-invariance` and `bug`, linked docs pull request 65962. Two commenters showed the hash
  setting is not the cause and proposed closing it as a duplicate of 40896. Kept as background for
  the 40896 candidate, not as a separate candidate.
- **vLLM 71701: top-p sampling is still batch-dependent under VLLM_BATCH_INVARIANT=1 after
  #66792.** https://github.com/vllm-project/vllm/issues/71701 Seen Dec 4, 2026: open, opened
  Dec 3, 2026 on a B200, fix already up as pull request 71823 the next day. Nothing left to help
  with. Background for PLAN.md slice 19: in that report seeded requests take a different sampling
  kernel from greedy ones in vLLM, so the seeded profile tests a different code path.
- **vLLM 58973 (speculative prefill and RMSNorm autotune) and vLLM 67696 (CPU backend for batch
  invariance).** Dropped by title on Dec 4, 2026: this repository uses neither speculative
  decoding nor a CPU engine.
- **SGLang 47213 (Qwen3.5 prefix-cache reuse changes logprobs in deterministic mode), 46259
  (FlashInfer prefill not split invariant on a Qwen3.5 hybrid model), 50138 (Mamba-1 logprobs
  alone versus in a batch).** Seen Dec 4, 2026 (47213 read, the others by title). All three are
  about hybrid or state-space models, which this repository does not run; 47213 also already has
  pull request 47580.
- **SGLang 43956 (Qwen3.8-27B scores depend on batch shape).** Seen by title Dec 4, 2026. A 27B
  model in bf16 does not fit on one 24 GB L4, and it has pull request 44094.
- **SGLang 39597 (greedy decoding not reproducible across restarts with FlashInfer autotune).**
  Seen by title Dec 4, 2026. About speculative decoding (DFLASH). Worth a second look in slice 15
  only if the restart check of PLAN.md slice 18 shows SGLang output changing between restarts
  without speculative decoding.
