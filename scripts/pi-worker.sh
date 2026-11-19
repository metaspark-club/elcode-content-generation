#!/usr/bin/env bash
# Run a Pi (openai-codex) worker on ONE task, fully isolated from global Pi config.
#
# Loads nothing global: no skills, extensions, MCP servers, prompt templates or themes,
# and no AGENTS.md/CLAUDE.md auto-discovery (the orchestrator playbook must not reach workers).
# The worker sees only: docs/agents/worker-rules.md + AGENTS.md (conventions) + the work order.
#
# Usage (run from inside the task's worktree):
#   scripts/pi-worker.sh <model> <work-order.md> [message]
#     model: gpt-6.2-sol | gpt-6.2-astra | gpt-6.1-sol   (provider openai-codex is implied)
#   Fix rounds: PI_CONTINUE=1 scripts/pi-worker.sh <model> <review-feedback.md>
#   Thinking level: PI_THINKING=medium (default high)
set -euo pipefail

MODEL="${1:?model required, e.g. gpt-6.2-sol}"
ORDER="${2:?work order file required}"
MSG="${3:-Execute the work order in the appended instructions. Follow worker-rules exactly. When finished, print the final report described in worker-rules.}"

ROOT="$(git rev-parse --show-toplevel)"
SESS_DIR="$ROOT/.pi-sessions"
mkdir -p "$SESS_DIR"

ARGS=(
  -p
  --model "openai-codex/$MODEL"
  --thinking "${PI_THINKING:-high}"
  --no-skills --no-extensions --no-mcp --no-prompt-templates --no-themes
  --no-context-files --offline
  --session-dir "$SESS_DIR"
  --append-system-prompt "$ROOT/docs/agents/worker-rules.md"
  --append-system-prompt "$ROOT/AGENTS.md"
  --append-system-prompt "$ORDER"
)
if [[ "${PI_CONTINUE:-0}" == "1" ]]; then
  ARGS+=(--continue)
fi

# Close stdin: in print mode, `pi --continue` otherwise waits on an open pipe forever.
exec pi "${ARGS[@]}" "$MSG" < /dev/null
