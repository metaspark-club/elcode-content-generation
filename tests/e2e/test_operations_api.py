"""Operations API contract and scenario coverage for #37 and architecture §7."""

import asyncio
import json
from collections.abc import Mapping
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
    "interpret_feedback",
)


def request_fixture(
    operation_type: str = "clarify", scenario: str = "happy_path"
) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads((FIXTURES / operation_type / f"{scenario}.request.json").read_text("utf-8")),
    )


@pytest.mark.parametrize("operation_type", OPERATION_TYPES)
def test_contract_round(operation_type: str) -> None:
    """Protects #37 Done when / architecture §7: asynchronous, contract-valid identity echo."""
    payload = request_fixture(operation_type)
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


class StoppedExecutor:
    def schedule(self, operation_id: str) -> None:
        """Accept scheduling without ever executing the pipeline."""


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
    with TestClient(
        create_app(
            settings=AUTH_SETTINGS,
            store=store,
            executor_factory=lambda store, tasks: StoppedExecutor(),
        ),
        headers=AUTH_HEADERS,
    ) as client:
        response = client.post("/v1/operations", json=payload)
        unfinished = asyncio.run(store.list_unfinished())
        assert response.status_code == status, response.text
        if status == 422:
            assert response.json()["code"] == "invalid_request"
            assert response.json()["message"] == (
                "Text fields must not contain control or invisible characters"
            )
            assert not unfinished
        else:
            assert [row.operation_id for row in unfinished] == [response.json()["operation_id"]]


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


def raising_stub(record: OperationRecord) -> TerminalOutcome:
    raise RuntimeError("Unexpected pipeline failure")


def blocked_stub(record: OperationRecord) -> TerminalOutcome:
    return failed(ErrorCode.NEEDS_INPUT, "Select an audience", {"needs_input": ["s3.segments"]})


SCENARIOS = (
    pytest.param("duplicate", id="architecture-7-idempotent-replay"),
    pytest.param("conflict", id="23-idempotency-conflict"),
    pytest.param("missing_brand", id="AGENTS-2-invalid-boundary-with-details"),
    pytest.param("unknown_type", id="37-unknown-operation-type"),
    pytest.param("nul_character", id="103-reject-NUL-before-persistence"),
    pytest.param("cancel_before", id="23-cancel-before-execution"),
    pytest.param("cancel_after", id="37-terminal-cancel-is-idempotent"),
    pytest.param("unknown_id", id="37-unknown-id-transport-404"),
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
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_operations_scenario(scenario: str) -> None:
    """Protects the requirement cited by each scenario-table row, through public boundaries."""

    store = InMemoryOperationStore()

    def executor_factory(store: OperationStore, tasks: BackgroundTasks) -> Executor:
        if scenario in ("cancel_before", "result-while-running"):
            return StoppedExecutor()
        if scenario == "invalid_result":
            return UnvalidatedExecutor(store, tasks)
        pipeline = {
            "pipeline_exception": raising_stub,
            "result-after-failure": blocked_stub,
        }.get(scenario, run_stub)
        return StubExecutor(store, tasks, pipeline=pipeline)

    payload = request_fixture()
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
            assert not asyncio.run(store.list_unfinished())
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
            input_data["ambiguity"] = original
            created = client.post("/v1/operations", json=payload)
            assert created.status_code == 202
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
        ):
            if scenario == "missing_brand":
                del payload["brand_id"]
            elif scenario == "unknown_type":
                payload["operation_type"] = "unknown"
            elif scenario == "system-echo-rejected":
                payload.update(operation_type="system.echo", input={"message": "echo"})
            elif scenario == "trailing_newline":
                payload["request_id"] = f"{payload['request_id']}\n"
            else:
                payload = request_fixture("generate_captions", "low_voice_confidence")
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
            assert not asyncio.run(store.list_unfinished())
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
        elif scenario == "invalid_result":
            result = client.get(f"{url}/result")
            assert result.status_code == 500
            validate_shared("error", result.json())
            assert result.json()["code"] == "invalid_output"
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
