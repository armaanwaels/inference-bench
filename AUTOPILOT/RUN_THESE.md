# Commands for Armaan to run

Since Nov 26, 2026 GPU steps run through the GitHub Actions workflow described in the "GPU runs"
section of `PLAN.md`. The workflow runs them on Modal and commits the result files to
`autopilot`. This file now holds only what cannot be done through that workflow. The autopilot
itself still has no GPU and no keys. Until result files are committed, no number from them
appears anywhere in this repository.

## How entries are written

Each entry has:

- **Added**: the date and the slice that added it.
- **Why the workflow cannot do it**: one line.
- **Needs**: what must be set up first (for example a Modal login, done by Armaan on his machine).
- **Commit to run from**: the commit the commands were written for.
- **Commands**: copy and paste, in order. The first command of every entry prints the plan and
  the cost estimate and spends nothing.
- **Expected files**: the exact paths that should exist afterwards.
- **Then**: what to commit, and on which branch. Add a row to `results/SPEND.md` for any GPU time
  used, so the budget total stays right.
- **Status**: open, or done with the date and the commit that added the files.

## Entries

### 1. Replace the two Modal secrets

- **Added**: Dec 17, 2026, slice 20. The problem itself dates from Dec 7.
- **Why the workflow cannot do it**: only the owner can create a Modal token and set a repository
  secret. The autopilot never sees or types a token.
- **Needs**: a Modal login, and the GitHub CLI logged in as the owner (or the GitHub settings page).
- **Commit to run from**: any. Nothing in the repository is used.
- **Commands**: they spend nothing. Each `gh` command asks for the value, so the token does not end
  up in the shell history.

  ```
  modal token new
  gh secret set MODAL_TOKEN_ID --repo armaanwaels/inference-bench
  gh secret set MODAL_TOKEN_SECRET --repo armaanwaels/inference-bench
  ```

  `modal token new` writes the token to `~/.modal.toml`. Paste `token_id` (starts with `ak-`) at the
  first prompt and `token_secret` (starts with `as-`) at the second.
- **Expected files**: none by hand. The next daily run pushes a smoke request, and the workflow then
  commits `results/runs/<date>-smoke.json` with outcome `success` and a new row in
  `results/SPEND.md`.
- **Then**: nothing to commit.
- **Status**: done. The Dec 28, 2026 smoke request reached Modal and succeeded. Commit ca6b322 added
  `results/runs/2026-12-28-smoke.json` and the ledger row.

Nothing is open.

## What could land here

- The workflow cannot reach Modal or cannot push to `autopilot` (a secret is missing or expired,
  or Actions lacks write permission). LOG.md will say so at the top, and the fix or the fallback
  commands will be listed here.
- A run that needs more than the workflow allows (above 60 GPU minutes in one request, or another
  GPU type).
- The upstream patch. It is not a command list: Armaan writes and submits it himself, from the
  notes in `UPSTREAM.md`.
