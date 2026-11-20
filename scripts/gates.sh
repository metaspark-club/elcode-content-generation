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

check_generated_models() {
  local status
  status=$(git status --porcelain --untracked-files=all -- src/content_gen/contracts/generated) \
    || return 1
  if [[ -n "$status" ]]; then
    echo "Generated models are stale or uncommitted; regenerate and commit them:"
    echo "$status"
    return 1
  fi
  bash scripts/generate_models.sh || return 1
  git diff --exit-code -- src/content_gen/contracts/generated || return 1
  status=$(git status --porcelain --untracked-files=all -- src/content_gen/contracts/generated) \
    || return 1
  if [[ -n "$status" ]]; then
    echo "Generated models changed; regenerate and commit them:"
    echo "$status"
    return 1
  fi
}

run check_generated_models
run uv run ruff format --check .
run uv run ruff check .
run uv run mypy
# 4 workers: faster than auto on Windows (worker startup cost); override with PYTEST_WORKERS.
run uv run pytest -q -n "${PYTEST_WORKERS:-4}" --dist loadgroup --junitxml=reports/junit.xml

if [[ $fail -ne 0 ]]; then echo "GATES: FAIL"; exit 1; fi
echo "GATES: PASS"
