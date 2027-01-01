# GPU spend ledger

Written by `bench/spend.py`. One row per GPU run request, appended after the run and never edited.
The project limit is 100 US dollars in total.

- A run that succeeded is charged at its measured time. A run that failed, timed out, was
  cancelled, or whose time is unknown is charged at its full time limit.
- The price per second is the whole container (GPU, CPU and memory) at the prices Modal lists, as
  recorded in `bench/matrix.py` when the row was written.
- Costs are measured time multiplied by listed prices. The invoice is on Modal's side.

| Date (UTC) | Request | Outcome | GPU | Limit min | Measured min | Charged min | USD per second | Cost USD | Total USD |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | 2026-12-07-smoke | failed | none | 30.00 | 0.02 | 30.00 | 0.00012344 | 0.2222 | 0.2222 |
| 2026-12-28 | 2026-12-28-smoke | success | none | 30.00 | 0.83 | 0.83 | 0.00012344 | 0.0062 | 0.2284 |
| 2026-12-29 | 2026-12-29-repeats-r01 | success | L4 | 55.00 | 28.33 | 28.33 | 0.00034544 | 0.5872 | 0.8156 |
| 2026-12-31 | 2026-12-31-image-smoke-vllm-0.35.0 | success | none | 30.00 | 4.51 | 4.51 | 0.00012344 | 0.0335 | 0.8491 |
| 2027-01-01 | 2027-01-01-correctness-vllm-0.35.0 | success | L4 | 60.00 | 27.38 | 27.38 | 0.00034544 | 0.5675 | 1.4166 |
