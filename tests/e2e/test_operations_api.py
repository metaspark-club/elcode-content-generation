"""Operations API contract and scenario coverage for #37 and architecture §7."""

import asyncio
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import cast
from uuid import uuid4

import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen.config import Settings
from content_gen.contracts.shared import operation_schema, validate_shared
from content_gen.main import create_app
from content_gen.operations.caption_result import caption_audit_receipts
from content_gen.operations.executor import Executor, StubExecutor
from content_gen.operations.models import (
    ErrorCode,
    OperationRecord,
    Progress,
    TerminalOutcome,
    failed,
)
from content_gen.operations.store import InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub

SERVICE_SECRET = "fake-operations-test-secret-not-for-production"
AUTH_SETTINGS = Settings(service_secret=SecretStr(SERVICE_SECRET), auth_disabled=False)
AUTH_HEADERS = {"X-Service-Secret": SERVICE_SECRET}

FIXTURES = Path(__file__).resolve().parents[2] / "contracts" / "fixtures"
OPERATION_TYPES = (
    "generate_captions",
    "rewrite_caption_field",
    "clarify",
    "generate_visual_draft",
    "regenerate_background",
    "remove_background",
    "interpret_feedback",
)


def request_fixture(
    operation_type: str = "clarify", scenario: str = "happy_path"
) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads((FIXTURES / operation_type / f"{scenario}.request.json").read_text("utf-8")),
    )


@pytest.mark.parametrize(
    ("operation_type", "scenario"),
    [
        *((name, "happy_path") for name in OPERATION_TYPES),
        pytest.param("generate_visual_draft", "cutout", id="95-stub-cutout"),
    ],
)
def test_contract_round(operation_type: str, scenario: str) -> None:
    """Protects #37 Done when / architecture §7: asynchronous, contract-valid identity echo."""
    payload = request_fixture(operation_type, scenario)
    payload["request_id"] = str(uuid4())
    with TestClient(
        create_app(settings=AUTH_SETTINGS, store=InMemoryOperationStore()), headers=AUTH_HEADERS
    ) as client:
        submitted = client.post("/v1/operations", json=payload)
        assert submitted.status_code == 202
        validate_shared("operation-submission", submitted.json())
        assert submitted.json()["state"] == "queued"
        operation_id = submitted.json()["operation_id"]
        # The runner finishes in the background: poll instead of racing one GET (#86 CI flake).
        deadline = monotonic() + 5
        while True:
            status = client.get(f"/v1/operations/{operation_id}")
            assert status.status_code == 200
            if status.json()["state"] not in {"queued", "running"} or monotonic() > deadline:
                break
        assert status.json()["state"] == "succeeded"
        result = client.get(f"/v1/operations/{operation_id}/result")
        assert result.status_code == 200
        body = result.json()
        validate_shared("operation-result", body)
        validate_shared(operation_schema(str(payload["operation_type"]), "output"), body["output"])
        for key in ("request_id", "brand_id", "input_hash", "operation_type", "snapshot_id"):
            assert body[key] == payload[key]
        assert body["operation_id"] == operation_id
        assert body["provenance"]["pipeline_version"] == "stub-0"
        if scenario == "cutout":
            fixture = json.loads((FIXTURES / operation_type / "cutout.result.json").read_bytes())
            expected = fixture["output"]["generated_assets"]
            assert body["output"]["generated_assets"][-1] == expected[-1]
            assert (
                body["output"]["design_document"]["layers"][1]["props"]["mask_asset_id"]
                == expected[-1]["asset_id"]
            )
            assert body["output"]["generated_assets"][0]["s3_key"] == expected[0]["s3_key"].replace(
                fixture["operation_id"], operation_id
            )


class StoppedExecutor:
    def schedule(self, operation_id: str) -> None:
        """Accept scheduling without ever executing the pipeline."""


class ObservedExecutor:
    def __init__(self, executor: Executor, scheduled: list[str]) -> None:
        self.executor = executor
        self.scheduled = scheduled

    def schedule(self, operation_id: str) -> None:
        self.scheduled.append(operation_id)
        self.executor.schedule(operation_id)


@pytest.mark.parametrize(
    ("operation", "field", "text", "status"),
    [
        pytest.param(
            "generate_captions", "user_request", "Write a\u200b post.", 422, id="zero-width-request"
        ),
        pytest.param(
            "interpret_feedback", "comment", "Adjust the\r headline.", 422, id="control-in-comment"
        ),
        pytest.param(
            "generate_captions",
            "fact",
            "Office hours: \u202e weekdays.",
            422,
            id="bidi-in-inline-fact",
        ),
        pytest.param(
            "generate_captions",
            "user_request",
            "Write a post.\n\tKeep it short.",
            202,
            id="allow-tab-and-newline",
        ),
        pytest.param(
            "generate_captions",
            "user_request",
            "Write a post for our \U0001f469‍\U0001f4bb team.",
            202,
            id="allow-emoji-joiner",
        ),
    ],
)
def test_submit_hidden_characters(operation: str, field: str, text: str, status: int) -> None:
    """#128: reject hidden text before enqueueing so audit receipts match what the model sees."""
    payload = request_fixture(
        operation, "low_voice_confidence" if field == "fact" else "happy_path"
    )
    data = cast(dict[str, object], payload["input"])
    if field == "fact":
        context = cast(dict[str, object], data["snapshot"])
        cast(list[dict[str, object]], context["fact_ledger"])[0]["statement"] = text
    elif field == "user_request":
        payload["input"] = {"language": data["language"], "snapshot": data["snapshot"], field: text}
    else:
        data[field] = text

    store = InMemoryOperationStore()
    corrected = request_fixture(
        operation, "low_voice_confidence" if field == "fact" else "happy_path"
    )
    scheduled: list[str] = []
    with TestClient(
        create_app(
            settings=AUTH_SETTINGS,
            store=store,
            executor_factory=lambda store, tasks: ObservedExecutor(StoppedExecutor(), scheduled),
        ),
        headers=AUTH_HEADERS,
    ) as client:
        response = client.post("/v1/operations", json=payload)
        assert response.status_code == status, response.text
        if status == 422:
            assert response.json()["code"] == "invalid_request"
            assert response.json()["message"] == (
                "Text fields must not contain control or invisible characters"
            )
            assert not scheduled
            created = client.post("/v1/operations", json=corrected)
            assert created.status_code == 202
            assert created.json()["created"] is True
        else:
            assert scheduled == [response.json()["operation_id"]]


class UnvalidatedExecutor:
    """Exercise the outgoing guard using only the Executor and OperationStore ports."""

    def __init__(self, store: OperationStore, tasks: BackgroundTasks) -> None:
        self.store = store
        self.tasks = tasks

    def schedule(self, operation_id: str) -> None:
        self.tasks.add_task(self.run, operation_id)

    async def run(self, operation_id: str) -> None:
        record = await self.store.get(operation_id)
        assert record is not None
        record.outcome = replace(run_stub(record), output=None)
        record.status = "succeeded"
        await self.store.update(record)


class LegacyResultStore(InMemoryOperationStore):
    def seed_missing_result(self, record: OperationRecord) -> None:
        # Seed the state written by the older implementation before loading it through the API.
        self._records[record.operation_id] = replace(record, status="succeeded", outcome=None)


def raising_stub(record: OperationRecord) -> TerminalOutcome:
    raise RuntimeError("Unexpected pipeline failure")


def blocked_stub(record: OperationRecord) -> TerminalOutcome:
    return failed(ErrorCode.NEEDS_INPUT, "Select an audience", {"needs_input": ["s3.segments"]})


def altered_proposal(record: OperationRecord, defect: str) -> TerminalOutcome:
    if defect == "unscoped-citation":
        return run_stub(replace(record, request=request_fixture("generate_captions")))
    if defect == "foreign-generated-run":
        # #150: a valid receipt for another run cannot authorize this design.
        return run_stub(replace(record, operation_id=str(uuid4())))
    outcome = run_stub(record)
    assert outcome.output is not None
    if defect == "uncited-claim":
        candidate = cast(list[dict[str, object]], outcome.output["candidates"])[0]
        text = str(candidate["caption"]).replace("\n\n", "\n\nWe serve 850 clients.\n\n", 1)
        candidate.update(caption=text, char_count=len(text))
    elif defect == "mismatched-caption-citations":
        candidates = cast(list[dict[str, object]], outcome.output["candidates"])
        next(candidate for candidate in candidates if candidate["claims_used"])["claims_used"] = []
        # #87/#91: isolate the boundary's citation check by reissuing the receipt.
        return replace(outcome, receipts=caption_audit_receipts(outcome.output))
    elif defect == "unaudited-caption-edit":
        candidate = cast(list[dict[str, object]], outcome.output["candidates"])[0]
        text = str(candidate["caption"]) + "\n\nWe employ surgeons."
        candidate.update(caption=text, char_count=len(text))
    elif defect == "foreign-plan-fact":
        brief = cast(dict[str, object], outcome.output["brief"])
        angle = cast(list[dict[str, object]], brief["angles"])[0]
        cast(list[str], angle["allowed_fact_ids"]).append("fact_bloom_001")
    elif defect == "foreign-selected-evidence":
        evidence = cast(dict[str, object], outcome.output["evidence_selection"])
        cast(list[dict[str, object]], evidence["selected"])[0]["id"] = "passage_bloom_foreign"
    elif defect == "off-plan-angle":
        for field, key in (
            ("candidates", "angle_id"),
            ("scores", "candidate"),
            ("audits", "candidate"),
        ):
            cast(list[dict[str, object]], outcome.output[field])[0][key] = "A9"
        cast(list[str], outcome.output["rank"])[0] = "A9"
        outcome.output["recommended"] = "A9"
    elif defect == "unpublished-hook":
        cast(list[dict[str, object]], outcome.output["candidates"])[0]["hook"] = (
            "We guarantee success."
        )
    elif defect in ("poster-review", "poster-source", "poster-offer"):
        poster = cast(dict[str, object], outcome.output["poster_copy"])
        slots = cast(dict[str, dict[str, object]], poster["slots"])
        if defect == "poster-review":
            slots["cta"].update(meaning_risk="medium", review_required=False)
        elif defect == "poster-offer":
            original = str(slots["headline"]["text"])
            text = "100% FREE"
            slots["headline"].update(
                text=text, modified=True, meaning_risk="low", review_required=True
            )
            poster["total_words"] = (
                cast(int, poster["total_words"]) - len(original.split()) + len(text.split())
            )
            design = cast(dict[str, object], outcome.output["design_document"])
            layers = cast(list[dict[str, object]], design["layers"])
            headline = next(layer for layer in layers if layer["role"] == "headline")
            cast(dict[str, object], headline["props"])["text"] = text
        else:
            slots["headline"]["source_span"] = "Text absent from the approved caption"
    elif defect in ("foreign-logo", "changed-post"):
        design = cast(dict[str, object], outcome.output["design_document"])
        if defect == "changed-post":
            design["post_id"] = "post_another_draft"
        else:
            layers = cast(list[dict[str, object]], design["layers"])
            logo = next(layer for layer in layers if layer["role"] == "logo")
            cast(dict[str, object], logo["props"])["asset_id"] = "asset_bloom_logo_wordmark_rye"
    elif defect == "mismatched-asset-key":
        receipt = cast(list[dict[str, object]], outcome.output["generated_assets"])[0]
        receipt["s3_key"] = str(receipt["s3_key"]).replace("upscaled.png", "different.png")
    elif defect == "passing-baked-text":
        scores = cast(list[dict[str, object]], outcome.output["vision_scores"])
        score = cast(dict[str, object], scores[0]["score"])
        checks = cast(dict[str, dict[str, object]], score["checks"])
        checks["baked_text"] = {"found": True, "where": "headline"}
    elif defect in ("low-confidence", "remember-mismatch"):
        routing = cast(dict[str, object], outcome.output["routing"])
        if defect == "low-confidence":
            routing["confidence"] = 0.1
        else:
            routing["remember"] = False
    elif defect == "unresolved-patch":
        outcome.output["property_patch"] = {"layer_id": "layer_headline", "set": {"font_size": 65}}
    elif defect == "nul-result":
        outcome.output["question"] = str(outcome.output["question"]).replace("?", "\x00?")
    elif defect == "background-numeric-representation":
        design = cast(dict[str, object], outcome.output["design_document"])
        layers = cast(list[dict[str, object]], design["layers"])
        headline = next(layer for layer in layers if layer["role"] == "headline")
        props = cast(dict[str, object], headline["props"])
        props["font_size"] = float(cast(int, props["font_size"]))
    return outcome


def assert_result_failure(client: TestClient, url: str, expected: str) -> None:
    result = client.get(f"{url}/result")
    assert result.status_code == 409
    body = result.json()
    validate_shared("operation-status", body)
    assert body["state"] == "failed"
    assert body["error"]["code"] == expected
    assert body["error"]["retryable"] is False
    assert client.get(url).json() == body


# #150: a replaced pipeline can return a schema-valid result unrelated to the stored request.
RESULT_DEFECTS = {
    "uncited-claim": "generate_captions",
    "mismatched-caption-citations": "generate_captions",  # #87/#91: reject missing citations.
    "unaudited-caption-edit": "generate_captions",  # #160: bind all caption text to its audit.
    "foreign-plan-fact": "generate_captions",  # #160: scope even unused plan facts.
    "foreign-selected-evidence": "generate_captions",  # #160: evidence must come from candidates.
    "off-plan-angle": "generate_captions",
    "unpublished-hook": "generate_captions",
    "poster-offer": "generate_visual_draft",  # #160: reject the offer in an otherwise valid poster.
    "foreign-logo": "generate_visual_draft",
    "changed-post": "generate_visual_draft",
    "mismatched-asset-key": "regenerate_background",
    "foreign-generated-run": "regenerate_background",
}


SCENARIOS = (
    *(pytest.param(defect, id=f"150-{defect}") for defect in RESULT_DEFECTS),
    pytest.param("duplicate", id="architecture-7-idempotent-replay"),
    pytest.param("conflict", id="23-idempotency-conflict"),
    pytest.param("missing_brand", id="AGENTS-2-invalid-boundary-with-details"),
    pytest.param("unknown_type", id="37-unknown-operation-type"),
    pytest.param("nul_character", id="103-reject-NUL-before-persistence"),
    pytest.param("cancel_before", id="23-cancel-before-execution"),
    pytest.param("cancel_after", id="37-terminal-cancel-is-idempotent"),
    pytest.param("unknown_id", id="37-unknown-id-transport-404"),
    # #147: invalid terminal output must persist as a failed status.
    pytest.param("invalid_result", id="AGENTS-2-invalid-output-guard"),
    pytest.param("conflict_brand", id="37-review-1-replay-brand-isolation"),
    pytest.param("context_brand", id="37-review-3-inline-brand-isolation"),
    pytest.param("trailing_newline", id="37-review-4-pydantic-boundary-error"),
    pytest.param("pipeline_exception", id="37-review-5-unexpected-pipeline-error"),
    pytest.param("snapshot-id-mismatch", id="snapshot-id-mismatch"),
    pytest.param("brand-mismatch-snapshot", id="brand-mismatch-snapshot"),
    pytest.param("system-echo-rejected", id="system-echo-rejected"),
    pytest.param("result-while-running", id="result-while-running"),
    pytest.param("result-after-failure", id="result-after-failure"),
    pytest.param("replay-created-false", id="replay-created-false"),
    pytest.param("bearer-header-rejected", id="bearer-header-rejected"),
    pytest.param("stub-needs-input", id="147-fixture-scenario-and-citation-guard"),
    pytest.param("invalid-visual", id="147-final-poster-and-vision-guards"),
    pytest.param("invalid-route", id="147-final-routing-and-patch-guards"),
    pytest.param("caption-fact", id="147-unsubmitted-visual-fact"),
    pytest.param("rewrite-text", id="147-missing-rewrite-text"),
    pytest.param("feedback-comment", id="147-blank-feedback"),
    pytest.param("design-revision", id="147-contradictory-design-revision"),
    pytest.param("nul-result", id="147-reject-NUL-in-terminal-output"),
    pytest.param("background-numeric-representation", id="147-preserve-json-number-type"),
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_operations_scenario(scenario: str) -> None:
    """Protects the requirement cited by each scenario-table row, through public boundaries."""

    legacy = LegacyResultStore() if scenario == "invalid_result" else None
    store = legacy if legacy is not None else InMemoryOperationStore()
    scheduled: list[str] = []
    executed: list[str] = []
    defect = ""

    def executor_factory(store: OperationStore, tasks: BackgroundTasks) -> Executor:
        if scenario in ("cancel_before", "result-while-running"):
            return StoppedExecutor()
        if scenario == "invalid_result":
            return UnvalidatedExecutor(store, tasks)
        pipeline = {
            "pipeline_exception": raising_stub,
            "result-after-failure": blocked_stub,
        }.get(scenario, run_stub)

        def execute(record: OperationRecord) -> TerminalOutcome:
            executed.append(record.operation_id)
            return altered_proposal(record, defect) if defect else pipeline(record)

        return ObservedExecutor(StubExecutor(store, tasks, pipeline=execute), scheduled)

    payload = {
        "stub-needs-input": lambda: request_fixture("generate_captions", "needs_input"),
        "invalid-visual": lambda: request_fixture("generate_visual_draft"),
        "invalid-route": lambda: request_fixture("interpret_feedback"),
        "caption-fact": lambda: request_fixture("generate_visual_draft"),
        "rewrite-text": lambda: request_fixture("rewrite_caption_field"),
        "feedback-comment": lambda: request_fixture("interpret_feedback"),
        "design-revision": lambda: request_fixture("regenerate_background"),
        "background-numeric-representation": lambda: request_fixture("regenerate_background"),
    }.get(scenario, lambda: request_fixture(RESULT_DEFECTS.get(scenario, "clarify")))()
    headers = (
        {"Authorization": f"Bearer {SERVICE_SECRET}"}
        if scenario == "bearer-header-rejected"
        else AUTH_HEADERS
    )
    with TestClient(
        create_app(settings=AUTH_SETTINGS, store=store, executor_factory=executor_factory),
        headers=headers,
    ) as client:
        if scenario == "bearer-header-rejected":
            rejected = client.post("/v1/operations", json=payload)
            assert rejected.status_code == 401
            assert rejected.json()["code"] == "unauthorized"
            assert not scheduled
            created = client.post("/v1/operations", json=payload, headers=AUTH_HEADERS)
            assert created.status_code == 202
            assert created.json()["created"] is True
            return
        if scenario == "nul_character":
            input_data = cast(dict[str, object], payload["input"])
            original = cast(str, input_data["ambiguity"])
            input_data["ambiguity"] = original + "\u0000"
            response = client.post("/v1/operations", json=payload)
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_request"
            assert response.json()["message"] == (
                "Request contains a NUL character at $.input.ambiguity"
            )
            assert not scheduled
            input_data["ambiguity"] = original
            created = client.post("/v1/operations", json=payload)
            assert created.status_code == 202
            assert created.json()["created"] is True
            assert client.get(f"/v1/operations/{created.json()['operation_id']}").status_code == 200
            return
        if scenario == "unknown_id":
            for method, suffix in (("GET", ""), ("GET", "/result"), ("POST", "/cancel")):
                response = client.request(method, f"/v1/operations/unknown{suffix}")
                assert response.status_code == 404
                assert response.json()["code"] == "not_found"
            return
        if scenario in (
            "missing_brand",
            "unknown_type",
            "context_brand",
            "trailing_newline",
            "snapshot-id-mismatch",
            "brand-mismatch-snapshot",
            "system-echo-rejected",
            "caption-fact",
            "rewrite-text",
            "feedback-comment",
            "design-revision",
        ):
            if scenario in ("context_brand", "snapshot-id-mismatch", "brand-mismatch-snapshot"):
                payload = request_fixture("generate_captions", "low_voice_confidence")
            corrected = deepcopy(payload)
            if scenario == "missing_brand":
                del payload["brand_id"]
            elif scenario == "unknown_type":
                payload["operation_type"] = "unknown"
            elif scenario == "system-echo-rejected":
                payload.update(
                    operation_type="system.echo", input={"message": "echo"}, depends_on=[]
                )
            elif scenario == "trailing_newline":
                payload["request_id"] = f"{payload['request_id']}\n"
            elif scenario == "caption-fact":
                data = cast(dict[str, object], payload["input"])
                caption = cast(dict[str, object], data["approved_caption"])
                cast(list[dict[str, object]], caption["claims_used"])[0]["fact_id"] = "absent_fact"
            elif scenario == "rewrite-text":
                cast(dict[str, object], payload["input"])["current_text"] = (
                    "Absent from the caption"
                )
            elif scenario == "feedback-comment":
                cast(dict[str, object], payload["input"])["comment"] = " \n "
            elif scenario == "design-revision":
                pins = cast(list[dict[str, object]], payload["depends_on"])
                next(pin for pin in pins if pin["record_type"] == "design_revision")["revision"] = (
                    19
                )
            else:
                context = cast(
                    dict[str, object], cast(dict[str, object], payload["input"])["snapshot"]
                )
                field = "snapshot_id" if scenario == "snapshot-id-mismatch" else "brand_id"
                context[field] = str(uuid4())
            response = client.post("/v1/operations", json=payload)
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_request"
            if scenario in ("missing_brand", "trailing_newline"):
                assert 1 <= len(response.json()["details"]["violations"]) <= 10
            assert not scheduled
            created = client.post("/v1/operations", json=corrected)
            assert created.status_code == 202
            assert created.json()["created"] is True
            return

        invalid_proposals = {
            **{defect_name: (defect_name,) for defect_name in RESULT_DEFECTS},
            "invalid-visual": ("poster-review", "poster-source", "passing-baked-text"),
            "invalid-route": ("low-confidence", "remember-mismatch", "unresolved-patch"),
            "stub-needs-input": ("", "unscoped-citation"),
            "nul-result": ("nul-result",),
            "background-numeric-representation": ("background-numeric-representation",),
        }
        if scenario in invalid_proposals:
            for defect in invalid_proposals[scenario]:
                payload["request_id"] = str(uuid4())
                submitted = client.post("/v1/operations", json=payload)
                assert submitted.status_code == 202
                url = f"/v1/operations/{submitted.json()['operation_id']}"
                assert_result_failure(client, url, "invalid_output" if defect else "needs_input")
            return

        submitted = client.post("/v1/operations", json=payload)
        assert submitted.status_code == 202
        operation_id = submitted.json()["operation_id"]
        url = f"/v1/operations/{operation_id}"
        if scenario in ("duplicate", "conflict", "conflict_brand", "replay-created-false"):
            if scenario == "conflict_brand":
                payload["brand_id"] = str(uuid4())
            elif scenario == "conflict":
                input_data = dict(cast(Mapping[str, object], payload["input"]))
                input_data["ambiguity"] = "A different ambiguity."
                payload["input"] = input_data
                payload["input_hash"] = "sha256:" + "a" * 64
            response = client.post("/v1/operations", json=payload)
            if scenario in ("duplicate", "replay-created-false"):
                assert response.status_code == 200
                validate_shared("operation-submission", response.json())
                assert response.json()["operation_id"] == operation_id
                assert response.json()["created"] is False
                assert submitted.json()["created"] is True
                assert scheduled == executed == [operation_id]
            else:
                assert response.status_code == 409
                assert response.json()["code"] == "request_conflict"
        elif scenario in ("cancel_before", "cancel_after"):
            if scenario == "cancel_before":
                pending = client.get(f"{url}/result")
                assert pending.status_code == 202
                assert pending.json()["state"] == "queued"
                validate_shared("operation-status", pending.json())
            response = client.post(f"{url}/cancel")
            assert response.status_code == (202 if scenario == "cancel_before" else 200)
            expected = "cancelled" if scenario == "cancel_before" else "succeeded"
            assert client.get(url).json()["state"] == expected
            validate_shared("operation-status", response.json())
            result = client.get(f"{url}/result")
            if scenario == "cancel_before":
                assert result.status_code == 409
                validate_shared("operation-status", result.json())
                assert response.json()["state"] == "cancelled"
                assert "error" not in result.json()
                assert result.json()["stage"] == "queued"
                assert "progress_percent" not in result.json()
                repeated = client.post(f"{url}/cancel")
                assert repeated.status_code == 200
                assert repeated.json()["state"] == "cancelled"
            else:
                assert result.status_code == 200
                validate_shared("operation-result", result.json())
        elif scenario == "result-while-running":

            async def advance() -> None:
                record = await store.get(operation_id)
                assert record is not None
                record.status = "running"
                record.progress = Progress(1, 4)
                await store.update(record)

            asyncio.run(advance())
            result = client.get(f"{url}/result")
            assert result.status_code == 202
            validate_shared("operation-status", result.json())
            assert result.json()["state"] == "running"
            assert result.json()["progress_percent"] == 25
        elif legacy is not None:
            assert client.get(url).json()["state"] == "failed"
            assert_result_failure(client, url, "invalid_output")
            record = asyncio.run(store.get(operation_id))
            assert record is not None
            legacy.seed_missing_result(record)
            assert client.get(url).json()["state"] == "succeeded"
            assert_result_failure(client, url, "invalid_output")
            assert_result_failure(client, url, "invalid_output")
        else:
            result = client.get(f"{url}/result")
            assert result.status_code == 409
            assert result.json()["state"] == "failed"
            error = result.json()["error"]
            if scenario == "result-after-failure":
                assert error["code"] == "needs_input"
                assert error["retryable"] is False
                assert error["details"] == {"needs_input": ["s3.segments"]}
            else:
                assert error["code"] == "internal"
                assert error["retryable"] is True
                assert error["message"] == "internal pipeline error"
            validate_shared("operation-status", result.json())
            assert client.get(url).json() == result.json()
