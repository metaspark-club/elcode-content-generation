# Testing standard

**Goal:** the strongest guarantees for the least test code. We check at the places where bugs actually happen in an LLM pipeline: broken invariants, broken contracts, wrong operation behaviour and poor output quality. We do not write tests that restate the code.

Applies to every agent: the orchestrator, Claude subagents and Pi workers.

## The layers, in order of value per cost

| # | Layer | What it protects | Where it lives | When it runs |
|---|---|---|---|---|
| 1 | **Static checks** | Type errors, dead code, style | mypy strict, ruff, Pydantic models at every boundary | Every gate run |
| 2 | **Runtime guards** | Product invariants, in production too | Validators inside the code (`checks.py` next to each agent, `operations/guards.py`) | Every real request |
| 3 | **Contract tests** | Integration with the app (Abdelrahman) | `tests/contract/`: every fixture in `contracts/` validates, and every operation's output validates against its result schema | Every gate run |
| 4 | **Scenario tests** | The behaviour of each operation end to end | `tests/e2e/test_<operation>.py`: one table-driven file per operation, run on fake models | Every gate run |
| 5 | **Focused logic tests** | Tricky deterministic code only | `tests/unit/<area>/`, table-driven, plus `hypothesis` where the input space is large | Every gate run |
| 6 | **Evals** | Output quality (voice, claims, visuals, routing) | `evals/`: doc 12 §12 sets, scored by the harness | Before release and on prompt changes, not per PR |

### 1. Static checks
- Use types and Pydantic models first: if a bug can be made impossible by a type, don't test for it.
- Never weaken a check to pass a gate (`Any`, `type: ignore` or `noqa` without a reason).

### 2. Runtime guards (preferred over tests)
Every product invariant is enforced **in the code**, so it protects real requests and not just test examples. The minimum set:

| Invariant | Guard |
|---|---|
| Model output matches its schema | Validate, one repair retry, then fail the node (never pass invalid output on) |
| Every factual claim cites a confirmed public `fact_id` | Claim-span detector + ledger lookup; a caption with an unsupported claim is never `ready` |
| Poster text adds no new claims, numbers or offers | V0 diff against the approved caption |
| No cross-brand ids in context or output | Brand scope check on input and output |
| IDs referenced by the model exist in the snapshot | Semantic validator after parsing |
| Loop and retry budgets hold | Counters in the graph state; exceeding them is an error, not a test |
| Cancellation is respected | Check between every node |

A guard gets **one** scenario test proving it fires (layer 4). It does not get a unit test for every input variation.

### 3. Contract tests
- These are generated, not hand-written per case: one parametrised test that loads every fixture and validates it against its schema, plus one that runs each operation on its fixture input and validates the output.
- The same fixtures are used by the app's mock AI. A contract change means a fixture change, and then both sides fail loudly.

### 4. Scenario tests (the main behaviour tests)
One file per operation. Each scenario is a row in a table: scenario name, fixture brand, fake-model script, and the expected outcome (status, warnings, key output fields). Standard rows:

| Scenario | Applies to |
|---|---|
| Happy path | all operations |
| Claim trap (request or model output contains an unsupported number or guarantee) | captions, field rewrite, poster copy |
| Injection inside untrusted evidence or comments | captions, visuals, feedback |
| Sparse package (missing voice, facts or hex colours) | captions, visuals |
| Second brand (isolation) | all operations |
| Invalid model output, recovered by repair | all model-backed operations |
| Invalid model output twice, failing cleanly | all model-backed operations |
| Quality loop exhausted (critic keeps failing), returning the best result with a warning | captions, visuals |
| Cancel mid-run | long operations |
| Duplicate `request_id` (same payload / different payload) | API level, once |
| Background fallback | visuals |

Aim for **5–10 rows per operation** (about 50 for the whole service). Add a row only when a real bug or a new decision justifies it.

### 5. Focused logic tests: allowed only here
Write unit tests only for deterministic logic whose edge cases scenarios can't cover cheaply:
- C4 lint rules (one table, one row per rule);
- tone-dial-to-words rendering and the token-budget truncation order;
- prompt block renderers: a golden-file test against the doc 12 §2.8 ElCode example;
- composer geometry, text fit, contrast QA and auto-fix (`hypothesis` for random text lengths and colours);
- idempotency `input_hash` stability;
- C7 rank composite score.

Use table-driven tests. Prefer one test with 12 rows over 12 tests.

### 6. Evals
- Quality is not tested per PR. It is **measured** with the doc 12 §12 sets on real models (P5) and on every prompt-version change.
- The release gates are those in the closed decision "How strict are the quality gates?".
- On fake models, the harness itself is covered by its own scenario test.

## Rules

1. **Every test protects something named.** Its docstring or table row cites the requirement: a decision ticket title, a doc 12 rule (for example "doc 12 C4: numbers not in claims_used"), or a bug. No citation, no test.
2. **Mock only at the ports** (ModelPort, VisionModelPort, ImagePort, ContextPort, DesignSchemaPort), using the fakes in `adapters/fakes/`. Never patch internal functions or private helpers.
3. **Test behaviour, not structure.** Assert on operation results and guard outcomes, never on internal calls, call counts or private state.
4. **The "would it catch a bug?" check.** For each test, ask whether it would fail if the code had a plausible bug. If not, delete it. The reviewer applies this to every new test.
5. **No coverage targets.** Coverage may be looked at to find untested guards, never as a number to hit.
6. **The suite stays fast.** The whole `pytest` run finishes in under **60 seconds**. No sleeps (use controllable clocks) and no network.
7. **Workers don't invent test volume.** The work order lists the exact scenarios or logic tables to cover. A worker adds tests beyond that list only to reproduce a bug it found, and reports it.
8. **Bugs become rows.** A bug found later gets one new scenario row or logic-table row that reproduces it, never a new test file.
9. **Delete freely.** A test made redundant by a type, a guard or a scenario is deleted in the same PR.
10. **Mutation spot-checks.** For critical modules (claim auditor and detector, lint, brand-scope guard, idempotency), occasionally run `mutmut` on that module. Surviving mutants mean the tests are weak there.

## Anti-patterns (rejected in review)

- A test per function or per class "for completeness".
- Mocking internal collaborators, or asserting `called_once_with` on internals.
- Snapshot tests of whole prompts. Only renderer golden files are allowed, and only through the registry version bump.
- Tests that re-implement the code's logic to compute the expected value.
- Tests whose only assertion is "no exception" or `is not None`.
- Huge fixture files duplicated across tests. Fixtures live in `contracts/` and `tests/fixtures/` and are shared.
- Quality judgements ("caption is engaging") as unit tests. Those belong in evals.
