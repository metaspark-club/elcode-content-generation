# Review checklist (Sonnet reviewer, then the Opus orchestrator)

Review `git diff origin/main...HEAD` against the work order and the decisions it cites. Report findings as a list: `severity (blocker|major|minor) — file:line — problem — suggested fix`. Do not edit code.

## Correctness
- Does it do what the work order's "Done when" says, and nothing outside its allowed files?
- Edge cases: empty or sparse context, invalid model output, cancellation mid-run, duplicate request_id, timeouts.
- Are retries and loop budgets bounded as specified (max 2 quality loops; transport retries separate)?

## Project rules (AGENTS.md)
- Model output validated against a schema, with one repair retry; nothing invalid passed downstream.
- No real model or network calls in tests. Fakes are used through ports.
- Brand isolation preserved: no cross-brand ids; `brand_id` is checked.
- Untrusted text stays inside `<untrusted_*>` tags and is never treated as instructions.
- Provenance logged: prompt_id@version, bundle_version, model and seed.
- No teammate scope implemented (ingestion, embeddings, UI, canvas, export, strategy agents).
- Orchestrator-owned files untouched unless the work order allows it.

## Tests (per `docs/agents/testing-standard.md`)
- Are the invariants enforced as **runtime guards in the code**, not only asserted in tests?
- Does each test cite what it protects (a decision, a doc 12 rule or a bug)? Flag any that don't.
- **Would it catch a bug?** For each new test, would it fail under a plausible bug? Flag tautological tests and "no exception" assertions for deletion.
- Mocks only at the ports? Flag patching of internals, `called_once_with` on internals, and tests of private helpers.
- Only the scenarios and logic tables the work order listed? Flag extra test volume.
- Table-driven where possible. Suite still under 60s.
- Has any test been weakened or skipped, or any `type: ignore`/`noqa` added without a reason?

## Quality
- mypy-strict friendly types, no `Any` leaks at boundaries, clear names, no dead code, no premature abstraction.
- Matches existing patterns in the codebase.
