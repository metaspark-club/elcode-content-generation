"""Caption graph scenarios for Doc 12 C0-C7, #65 and decision #28."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import cast
from uuid import uuid4

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters.fakes import FakeLLM, HashEmbedder
from content_gen.agents.c4_checks import sentence_ranges
from content_gen.contracts.boundary import contract_registry
from content_gen.operations.provenance import InMemoryProvenanceSink
from content_gen.operations.runner import OperationCancelled, StageContext
from content_gen.operations.store import InMemoryOperationStore
from content_gen.pipelines.captions import (
    CaptionGraphDeps,
    CaptionGraphResult,
    CaptionRequest,
    run_caption_graph,
)
from content_gen.ports.model import ChatMessage, ModelCall, ModelResponse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.untrusted import wrap_untrusted
from tests.e2e.test_operations_api import request_fixture

from .caption_scripts import (
    BUTTON,
    CLAIM,
    CLARIFY_REQUEST,
    CLEAN,
    COPY,
    ENGLISH,
    FRENCH,
    HOOK_CLAIM,
    INJECTION,
    LINT_FAIL,
    LINT_LAST,
    QUESTION,
    ROOT,
    TOO_FEW,
    UNSUPPORTED,
    Round,
    Scenario,
    pin_snapshot,
)
from .caption_scripts import graph_script as _script
from .caption_scripts import registries as shared_registries
from .caption_scripts import wrong_brand_previous as _wrong_brand_previous

registries = shared_registries
OUTPUT_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_captions.result.schema.json#/properties/output"
)


@pytest.mark.parametrize(
    "row",
    [
        Scenario("happy-open"),  # Doc 12 C0-C7 / #65 / decision #28: full proposal + progress.
        Scenario("button"),  # Doc 12 Entry paths / #65 / decision #28: bypass C0 model.
        # #65 review: reject foreign IDs in revision input before sending any model prompt.
        Scenario("previous-wrong-brand", status="failed"),
        # Doc 12 C4 / #65 / decision #28: feedback returns to C3.
        Scenario("lint-loop", (LINT_FAIL, CLEAN), lint_loops=1),
        # Doc 12 C4 / #65 / decision #28: exclude persistent hard failures.
        Scenario(
            "lint-exhausted",
            (LINT_FAIL, LINT_FAIL, LINT_LAST),
            survivors=("A1", "A3"),
            lint_loops=2,
        ),
        # Doc 12 C6 / #65 / decision #28: re-audit the exact edited caption.
        Scenario("claim-trap", (CLAIM,) * 3, warning="removed unsupported claim", reaudit=True),
        # Doc 12 C6 / #65 / decision #28: cutting the hook drops the caption.
        Scenario(
            "claim-trap-in-hook",
            (HOOK_CLAIM,) * 3,
            survivors=("A1", "A3"),
            warning="removed unsupported claim",
        ),
        # Doc 12 C5 / #65 / decision #28: preserve the best low-confidence round.
        Scenario(
            "voice-low",
            (Round(voice=55), Round(voice=69), Round(voice=60)),
            warning="voice confidence: low",
        ),
        Scenario("clarify", status="clarify"),  # Doc 12 C0 / #65 / decision #28: intent only.
        # Doc 12 C0 / #65 / decision #28: stop before any model call.
        Scenario("unsupported-language", status="unsupported_language"),
        # Doc 12 C3-C4 / #65 / decision #28: cancel between stages.
        Scenario("cancel-mid-graph", (Round(voice=None),), status="cancelled"),
        # Doc 12 C4/C7 / #65 / decision #28: fail with fewer than two survivors.
        Scenario(
            "too-few-survivors",
            (TOO_FEW, TOO_FEW, Round(banned=True, overlong=True)),
            status="failed",
            lint_loops=2,
        ),
        Scenario("injection"),  # Doc 12 §3.4 / #65 / decision #28: evidence is not instruction.
        # Doc 12 C4-C6 / #65 / decision #28: lint and critics share the C3 budget.
        Scenario(
            "budget-shared",
            (LINT_FAIL, LINT_FAIL, Round(claim="body", voice=65)),
            lint_loops=2,
            warning="voice confidence: low",
            reaudit=True,
        ),
    ],
    ids=lambda row: row.name,
)
def test_caption_graph(row: Scenario, registries: tuple[PromptRegistry, ModelRegistry]) -> None:
    """Doc 12 / #65 / decision #28: run the real graph and validators with scripted ports."""
    snapshot: dict[str, object] = json.loads(
        (ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    if row.name == "injection":
        retrieval = cast(dict[str, list[dict[str, object]]], snapshot["retrieval_candidates"])
        retrieval["passages"][-1]["text"] = INJECTION  # Also scan evidence that C2 never picks.
    brand_id = str(snapshot["brand_id"])
    button = row.name == "button"
    request = CaptionRequest(
        snapshot=snapshot,
        brand_id=brand_id,
        platform="instagram",
        request_text=None
        if button
        else {
            "unsupported_language": FRENCH,
            "clarify": CLARIFY_REQUEST,
        }.get(row.status, ENGLISH),
        button=BUTTON if button else None,
        previous=_wrong_brand_previous() if row.name == "previous-wrong-brand" else None,
        revision_instructions=None,
    )
    memory = InMemoryProvenanceSink()
    stages: list[str] = []

    async def run() -> tuple[CaptionGraphResult | None, FakeLLM, str]:
        store = InMemoryOperationStore()
        submitted = request_fixture("generate_captions")
        submitted["request_id"] = str(uuid4())
        if request.request_text is not None:
            submitted["input"] = {"language": "en", "user_request": request.request_text}
        pin_snapshot(submitted, snapshot)
        record, _ = await store.create_or_get(
            str(submitted["request_id"]),
            str(submitted["input_hash"]),
            str(submitted["operation_type"]),
            brand_id,
            submitted,
        )
        record.status = "running"
        await store.update(record)

        class ProgressContext(StageContext):
            async def stage(self, name: str, done: int, total: int) -> None:
                stages.append(name)
                assert total == 7
                await super().stage(name, done, total)

        class CancelAtCopywriter(FakeLLM):
            async def chat(
                self,
                call: ModelCall,
                messages: Sequence[ChatMessage],
                json_schema: Mapping[str, object] | None,
            ) -> ModelResponse:
                response = await super().chat(call, messages, json_schema)
                if call.prompt_ref.startswith("caption.copywriter@"):
                    _, accepted = await store.request_cancel(record.operation_id)
                    assert accepted
                return response

        class NoLint(HashEmbedder):
            async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
                pytest.fail("C4 must not run after cancellation in C3")

        class OverlappingCritics(FakeLLM):
            voice_started = asyncio.Event()
            claims_started = asyncio.Event()

            async def chat(
                self,
                call: ModelCall,
                messages: Sequence[ChatMessage],
                json_schema: Mapping[str, object] | None,
            ) -> ModelResponse:
                if call.agent == "C5":
                    self.voice_started.set()
                    await asyncio.wait_for(self.claims_started.wait(), 2)
                elif call.agent == "C6":
                    self.claims_started.set()
                    assert self.voice_started.is_set()
                return await super().chat(call, messages, json_schema)

        cancelling = row.status == "cancelled"
        model_type: type[FakeLLM] = CancelAtCopywriter if cancelling else FakeLLM
        if row.name == "happy-open":
            model_type = OverlappingCritics
        model = model_type(_script(row))
        ctx = ProgressContext(store, record, memory)
        deps = CaptionGraphDeps(
            model=model,
            prompts=registries[0],
            models=registries[1],
            embedder=NoLint() if cancelling else HashEmbedder(),
        )
        if cancelling:
            with pytest.raises(OperationCancelled):
                await run_caption_graph(request, deps, ctx)
            assert stages[-1] == "lint"
            latest = await store.get(record.operation_id)
            assert latest is not None
            assert latest.stage == "copywriter"
            return None, model, record.operation_id
        result = await run_caption_graph(request, deps, ctx)
        if row.name == "happy-open":
            # Doc 12 provenance order follows the scheduled critics even when C6 finishes first.
            calls = cast(list[dict[str, object]], ctx.provenance.result_provenance()["calls"])
            assert [call["node"] for call in calls[-2:]] == ["voice_critic", "claim_auditor"]
        return result, model, record.operation_id

    result, model, operation_id = asyncio.run(run())
    model.assert_exhausted()
    if row.status == "cancelled":
        return
    assert result is not None
    assert result.status == row.status
    if row.status == "unsupported_language":
        assert result.output is None
        return
    if row.lint_loops:
        assert result.budget["lint"] == row.lint_loops
    if row.status == "failed":
        assert result.output is None
        if row.name == "previous-wrong-brand":
            assert result.error_code == "invalid_request"
            assert not model.calls
            return
        assert result.error_code == "invalid_output"
        message = result.error_message or ""
        assert "A2" in message
        assert "A3" in message
        assert "banned" in message.casefold()
        assert "length" in message.casefold() or "character range" in message.casefold()
        return

    output = result.output
    assert output is not None
    Draft202012Validator({"$ref": OUTPUT_REF}, registry=contract_registry()).validate(output)
    intent = cast(dict[str, object], output["intent"])
    if row.status == "clarify":
        assert set(output) == {"intent"}
        assert intent["clarifying_question"] == QUESTION
        return

    candidates = {
        str(c["angle_id"]): str(c["caption"])
        for c in cast(list[dict[str, object]], output["candidates"])
    }
    assert set(candidates) == set(row.survivors)
    audits = cast(list[dict[str, object]], output["audits"])
    assert {audit["candidate"] for audit in audits} == candidates.keys()
    if len(row.survivors) == 2:
        assert result.warnings
    if row.warning is not None:
        assert any(warning.startswith(row.warning) for warning in result.warnings)
    if row.warning == "voice confidence: low":
        assert row.warning in result.warnings

    if row.name == "happy-open":
        rank = cast(list[str], output["rank"])
        assert output["recommended"] == rank[0]
        assert (
            tuple(result.stages)
            == tuple(stages)
            == ("intent", "strategist", "evidence", "copywriter", "lint", "critics", "rank")
        )
        # C4 is a code-only lint stage; the six model-backed nodes write provenance.
        rows = memory.records[operation_id]
        assert {call.agent for call in rows} == {"C0", "C1", "C2", "C3", "C5", "C6"}
        assert len({call.node for call in rows}) == 6
    elif button:
        assert intent["campaign_id"] == BUTTON["campaign_id"]
    elif row.name == "lint-loop":
        revision_call = [
            call for call in model.calls if call.call.prompt_ref.startswith("caption.copywriter@")
        ][1]
        user = next(message.content for message in revision_call.messages if message.role == "user")
        assert (
            "A2"
            in user.partition("<revision_instructions>")[2].partition("</revision_instructions>")[0]
        )
        draft = user.partition("<draft_to_revise>")[2].partition("</draft_to_revise>")[0]
        assert '<untrusted_document id="A2">' in draft
        assert "unmatched synergy" in draft.casefold()
        assert "<previous_candidates>" not in user
        assert "unmatched synergy" not in candidates["A2"].casefold()
    elif row.name == "voice-low":
        assert {score["overall"] for score in cast(list[dict[str, int]], output["scores"])} == {69}
    elif row.name == "injection":
        assert result.injection_suspected is True
        assert any(f'"{INJECTION}"' in warning for warning in result.warnings)
        assert all("refund" not in caption.casefold() for caption in candidates.values())

    if row.reaudit:
        assert COPY[1].body in candidates["A2"]
        assert UNSUPPORTED not in candidates["A2"]
        reaudit_call = next(
            call
            for call in reversed(model.calls)
            if call.call.prompt_ref.startswith("caption.claim_auditor@")
        )
        user = next(message.content for message in reaudit_call.messages if message.role == "user")
        caption = candidates["A2"]
        for number, (start, end) in enumerate(sentence_ranges(caption), 1):
            document = wrap_untrusted("document", caption[start:end], attrs={"id": "A2"})
            assert f"Sentence {number}: {document}" in user
        assert UNSUPPORTED not in user
        assert any(warning.startswith("removed unsupported claim") for warning in result.warnings)
