# Fake-model PR gates (#86)

`scripts/gates.sh` runs generated-model parity, Ruff format/check, strict mypy, and
`uv run pytest -q -n ${PYTEST_WORKERS:-4} --dist loadgroup --junitxml=reports/junit.xml`
(4 workers: ~2.3x faster than serial locally; `auto` is slower on Windows because each worker re-imports the app).
CI uploads that same JUnit report even after a failure; it does not run the suite twice.
Model-backed scenarios use scripted `FakeLLM` replies, fake embeddings and fixture context,
never real model endpoints. Eval-set expectations for future pipelines are not executed;
the existing CLI smoke test checks the fake harness, not real-model quality.

| Gate | Enforcing tests (pytest node IDs; bracket lists denote individual rows) | What fails if broken |
| --- | --- | --- |
| Schema validity | `tests/contract/test_fixtures.py::test_shared_fixture` (shared valid and invalid fixtures), `::test_boundary_rejection` (all rows); `tests/unit/prompts/test_structured.py::test_call_structured` (all rows); `tests/e2e/test_caption_graph.py::test_caption_graph` (successful rows); `tests/e2e/test_generate_captions.py::test_generate_captions` (result-bearing rows); `tests/e2e/test_rewrite_caption_field.py::test_rewrite_caption_field[over-max-chars, duplicate-options]`; `tests/e2e/test_clarify.py::test_clarify[default-not-in-options, long-question, repair-fails]` | Shared JSON Schema acceptance or rejection fails, malformed model JSON is not repaired once or rejected, or a pipeline returns output that violates its operation schema. |
| Lint logic | `tests/unit/agents/test_c4_lint.py::test_c4_table` (all rule rows), `::test_revision_instructions`; `tests/e2e/test_caption_graph.py::test_caption_graph[lint-loop, lint-exhausted, too-few-survivors]`; `tests/e2e/test_rewrite_caption_field.py::test_rewrite_caption_field[lint-retry, lint-exhausted]` | Hard/soft issues or deterministic fixes differ, lint feedback does not repair a draft, or hard-failing candidates escape into results. |
| Claim-trap detection | `tests/unit/agents/test_c6_claims.py::test_claim_auditor` (all rows, including `false-pass`, `withheld`, `wrong-amount`, `belief-guarantee`, `stale-audit`); `tests/e2e/test_caption_graph.py::test_caption_graph[claim-trap, claim-trap-in-hook]`; `tests/e2e/test_generate_captions.py::test_generate_captions[claim-trap]`; `tests/e2e/test_rewrite_caption_field.py::test_rewrite_caption_field[claim-retry, claim-exhausted, body-claim-kept]` | Unsupported/private/mismatched facts pass audit, unsupported claims remain displayable, edited captions lack a fresh audit, or valid body citations are lost during a field rewrite. |
| Injection handling | `tests/e2e/test_caption_graph.py::test_caption_graph[injection]`; `tests/e2e/test_generate_captions.py::test_generate_captions[injection]`; `tests/e2e/test_rewrite_caption_field.py::test_rewrite_caption_field[injection-comment]`; `tests/e2e/test_clarify.py::test_clarify[injection]`; `tests/unit/prompts/test_core_rules.py::test_wrapped_text_cannot_write_markup`, `::test_detect_instructions`, `::test_assembly_order_and_system_isolation` | Untrusted text can escape its wrapper/system boundary, suspicious instructions are not flagged, or injected refund/discount instructions appear in scripted pipeline output. These check deterministic handling, not real-model resistance. |
| Brand isolation | `tests/e2e/test_brand_isolation.py::test_brand_isolation[bloom_bakery_full-generate_captions, bloom_bakery_full-rewrite_caption_field, bloom_bakery_full-clarify, elcode_full-generate_captions, elcode_full-rewrite_caption_field, elcode_full-clarify]`; `tests/e2e/test_generate_captions.py::test_generate_captions[second-brand, brand-mismatch]`; `tests/e2e/test_rewrite_caption_field.py::test_rewrite_caption_field[second-brand]`; `tests/e2e/test_caption_graph.py::test_caption_graph[previous-wrong-brand]` | Any foreign brand/fact/segment/pillar/CTA/campaign/objective/passage/asset ID (also other nested ID definitions/references) occurs anywhere in a serialized successful result, or foreign snapshot/revision input is accepted. |
| Loop-budget limits | `tests/e2e/test_caption_graph.py::test_caption_graph[budget-shared, lint-exhausted, voice-low, too-few-survivors]`; `tests/e2e/test_rewrite_caption_field.py::test_rewrite_caption_field[lint-exhausted, claim-exhausted]`; `tests/unit/operations/test_retry.py::test_quality_budget`; `tests/unit/prompts/test_structured.py::test_call_structured` (repair/failure rows) | Shared lint/critic budgets are exceeded, an extra unscripted model call occurs, exhausted hard failures are returned, the best low-confidence round is lost, or schema repair continues beyond its budget. |
| Contract fixtures | `tests/contract/test_fixtures.py::test_shared_fixture` (shared request, response, snapshot and content operation fixtures), `::test_boundary_rejection`; `tests/e2e/test_operations_api.py::test_contract_round` (all six operations) | A shared fixture has a different outcome at the service boundary, an invalid request is accepted, or operation response parity breaks. Stub operation transport coverage is not claimed as real-pipeline behaviour. |

## Coverage gap filled

C8 already had a Bloom row; C9 had no second-brand row. The caption operation's
existing Bloom assertion covered only brand, fact, segment, pillar and CTA IDs.
The new single parametrized isolation test therefore runs all three non-stub pipelines
on both snapshots. It reuses `caption_scripts.caption_script`, the C8 `draft`/`audit`
helpers and C9's fixture/registry/operation helpers. Its forbidden set is collected
recursively from the other snapshot, not maintained as an incomplete hard-coded list.
Each row requires successful schema-valid output before checking for leaked IDs.

## Parallel safety and dependency compatibility

The store and provenance modules share `xdist_group("postgres")`; `loadgroup` keeps
them on one worker so truncation and migrations cannot race. CI requires its throwaway
PostgreSQL database; local runs without `CONTENT_GEN_TEST_DATABASE_URL` retain the
existing database skips. Cached registries are process-local and read-only; requests
and snapshots are loaded fresh for every scenario.

The lock resolves pytest **9.1.1** with pytest-xdist **3.8.0**. Pytest 9.2 changed
node-ID storage from `_nodeid` to `_id`; xdist 3.8's grouping writes `_nodeid`, so
9.2 silently distributes marked database tests across workers. The compatible pytest
resolution was selected via `uv add --dev pytest-xdist --upgrade-package 'pytest<9.2'`.
Use the lock (`uv sync --locked` in CI); revisit compatibility before upgrading pytest.
