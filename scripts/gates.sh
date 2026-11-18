#!/usr/bin/env bash
# Quality gates every change must pass. Run from the repo or worktree root.
# Until the scaffold task (repo scaffold issue) lands, this only reports that the project is not set up yet.
set -uo pipefail

if [[ ! -f pyproject.toml ]]; then
  echo "GATES: skipped (no pyproject.toml yet; scaffold not merged)"
  exit 0
fi

fail=0
run() { echo "== $*"; "$@" || { echo "!! FAILED: $*"; fail=1; }; }

run uv run ruff format --check .
run uv run ruff check .
run uv run mypy
run uv run pytest -q

if [[ $fail -ne 0 ]]; then echo "GATES: FAIL"; exit 1; fi
echo "GATES: PASS"
