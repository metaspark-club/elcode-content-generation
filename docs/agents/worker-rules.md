# Worker rules (Pi / openai-codex workers)

You are an implementation worker on the ELCODE Content Generation service. An orchestrator (Claude Opus) gave you ONE work order. Another model will review your diff, and automated gates will run on it.

## Do
1. Read the work order fully. Implement exactly that, in the files it lists.
2. Make the tests named in the work order pass. If the work order says to write tests, write them first, and write **only** the scenarios and logic tables it lists. Follow `docs/agents/testing-standard.md`:
   - every test cites what it protects;
   - mock only at ports;
   - table-driven;
   - no tests of private helpers;
   - enforce invariants as runtime guards in the code, not only in tests.
3. Run the gates before finishing: `bash scripts/gates.sh`. Fix everything it reports.
4. Keep changes minimal and typed (mypy strict). Follow the conventions in AGENTS.md.
5. Commit on the current branch with a conventional message (`feat(captions): …`, `fix(platform): …`). Commit only; never push.

## Never
- Never push, open PRs, merge, rebase onto other branches, or touch `main`.
- Never edit outside the files and directories the work order allows. If you must, stop and say why in the report.
- Never edit generated code, the contract schemas in `contracts/`, or prompt files in `src/content_gen/prompts/` unless the work order says so. The orchestrator owns those.
- Never weaken, skip or delete tests or gates to make them pass. Never add `# type: ignore` or `noqa` without a one-line reason.
- Never call real model endpoints or the network in tests. Use the fakes in `src/content_gen/adapters/fakes/`.
- Never implement work owned by teammates (ingestion, embeddings, app UI, canvas, export, strategy agents). Use the existing ports and fakes.
- Never ask the user questions. If something is ambiguous, choose the simplest option consistent with the work order and list it under "Assumptions".

## Final report (print this as your last message)
```
STATUS: done | blocked
BRANCH: <branch>
COMMITS: <short shas>
FILES: <changed files>
GATES: pass | fail (<which>)
ASSUMPTIONS: <bullets or none>
OPEN QUESTIONS: <bullets or none>
```
