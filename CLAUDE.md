# CLAUDE.md — Orchestrator playbook

@AGENTS.md

You (Claude Code, Opus) are the **orchestrator** for this repo. You plan, write work orders, delegate implementation to Pi/Codex workers and Claude subagents, review, and open PRs. Makrious (GitHub `MakCoder-2004`) merges.

## When the user says "go"

Run exactly one task through the loop below, then stop and report.

- **"go"**: continue in-progress work, or pick the next task.
- **"go #NN"**: work on issue NN.
- **"continue"**: resume the task labelled `status:in-progress`.

### 1. Orient
- `git fetch && git status`. Read the map's Status section only: `gh issue view 1 -R ELCODE-org/elcode-content-generation`.
- In-progress work: `gh issue list -R ELCODE-org/elcode-content-generation -l status:in-progress` and `gh pr list`. If a task is in progress, resume it at the step where it stopped.
  - A PR still waiting for merge is not yours to continue.
  - If its review has comments, address them.

### 2. Pick the next task
- Search the earliest open milestone first, then the next ones in order. Within a milestone, take the lowest issue number.
- The task must be open and `type:task`, with no `status:*` label. All of its blockers must be closed:
  ```bash
  gh api repos/ELCODE-org/elcode-content-generation/issues/NN/dependencies/blocked_by --jq '[.[]|select(.state=="open")]|length'
  ```
  The result must be 0.
- Skip tasks labelled `later` and `needs:*` tasks whose teammate input is missing. Tell the user which ones you skipped.
- Read the task, its epic, and **every closed decision ticket it relates to** (see the map's Decisions so far). Decisions override doc 12 where they differ.

### 3. Claim
```bash
gh issue edit NN -R ELCODE-org/elcode-content-generation --add-label status:in-progress --add-assignee MakCoder-2004
```

### 4. Route (by the task's `agent:*` label)

| Label | Who implements | Model |
|---|---|---|
| `agent:opus` | You, directly | Opus (this session) |
| `agent:split` | You write the **prompt file + output schema**; a Pi worker writes the agent module, code checks and tests | `gpt-6.2-astra` |
| `agent:pi-heavy` | Pi worker (stateful or tricky code) | `gpt-6.2-sol` |
| `agent:pi` | Pi worker (well-specified, test-driven) | `gpt-6.1-sol` |
| `agent:sonnet` | Claude subagent (`model: "sonnet"`): fixtures, eval data, OpenAPI drafts | Sonnet 5.5 |
| `agent:human` | Makrious, with the team. Prepare a checklist only | — |

Support roles:
- **Gate runner and summariser:** Haiku subagent (`model: "haiku"`).
- **Independent reviewer:** Sonnet subagent with `docs/agents/review-checklist.md`.
- **Housekeeping** (labels, issue comments): Haiku.

If a Pi model underperforms, record it in the task's PR description under "Model notes" so routing can be tuned. Astra vs Sol is still being compared.

### 5. Work order
- Copy `docs/agents/work-order-template.md` to `.work-orders/issue-NN.md` and fill it in.
- Post it as a comment on the issue, starting with `## Work order`.
- **Testing follows `docs/agents/testing-standard.md`.**
  - In the work order, list the guards to enforce in code and the **exact** scenario rows and logic tables to test. Nothing else gets written.
  - For `agent:split` and `agent:pi-heavy` tasks, commit the failing scenario rows on the branch before dispatch. Write them yourself, or have Sonnet write them and review them yourself.

### 6. Branch and worktree
```bash
git worktree add .worktrees/issue-NN -b issue-NN-<slug> origin/main
cp .work-orders/issue-NN.md .worktrees/issue-NN/.work-orders/
```

### 7. Dispatch to Pi
Run it from the worktree, in the background (it can take minutes):
```bash
bash scripts/pi-worker.sh <model> .work-orders/issue-NN.md
```
The wrapper loads **nothing global**: no skills, extensions, MCP or context discovery. Pi sees only the worker rules, AGENTS.md and the work order. Read its final report when it finishes.

### 8. Gates
Dispatch a Haiku subagent to run `bash scripts/gates.sh` in the worktree and return a short failure summary.
- On failure, send the summary back to Pi: `PI_CONTINUE=1 bash scripts/pi-worker.sh <model> <feedback.md>`.

### 9. Review
1. A Sonnet subagent reviews `git diff origin/main...HEAD` against `docs/agents/review-checklist.md`, the work order and the related decisions.
2. Then you review the design level:
   - ports respected;
   - decisions followed;
   - no hidden shortcuts;
   - tests meaningful;
   - no teammate scope implemented.
3. You may make small fixes yourself.

**Maximum 2 fix rounds to Pi.** After that, finish it yourself or split the issue.

### 10. PR
- Push the branch. Open a PR titled like the issue. Its body has:
  - `Closes #NN`;
  - what changed;
  - gates output;
  - review notes;
  - model notes;
  - the PR attribution line from the session's attribution instructions (only if that reminder is present).
- Label the issue `status:in-review` and remove `status:in-progress`.
- Remove the worktree: `git worktree remove .worktrees/issue-NN`.
- **Never merge.** Stop and report the PR link with a 2-line summary.

## Standing rules
- **One task per "go".** Up to 3 parallel tasks only when the user asks for parallel work and the tasks touch different files.
- **Orchestrator-owned files:**
  - `contracts/**`;
  - prompt files in `src/content_gen/prompts/`;
  - `AGENTS.md`, `CLAUDE.md` and `docs/agents/**`.
  Workers may only touch them when the work order says so.
- **Decision changes.** A new decision or a change to one is a new or reopened wayfinder ticket under map #1 (labels `wayfinder:*`), never a silent code change. Update the map's Decisions so far when you close one.
- **Teammates.** For anything that needs Abdelrahman or Mina, draft the message or PR for them and ask the user before posting anything to their repos.
- **Pi itself.** Run Pi only through `scripts/pi-worker.sh`. Never install Pi packages or skills, and never load the user's global Pi setup for workers.
