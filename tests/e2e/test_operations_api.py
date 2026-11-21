"""Operations API contract and scenario coverage for #37 and architecture §7."""

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from time import monotonic
from typing import cast
from uuid import uuid4

import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen.config import Settings
from content_gen.contracts import validate_payload
from content_gen.main import create_app
from content_gen.operations.executor import Executor, StubExecutor
from content_gen.operations.models import OperationRecord
from content_gen.operations.store import InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub

SERVICE_SECRET = "fake-operations-test-secret-not-for-production"
AUTH_SETTINGS = Settings(service_secret=SecretStr(SERVICE_SECRET), auth_disabled=False)
AUTH_HEADERS = {"Authorization": f"Bearer {SERVICE_SECRET}"}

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
        assert submitted.json()["status"] == "queued"
        operation_id = submitted.json()["operation_id"]
        # The runner finishes in the background: poll instead of racing one GET (#86 CI flake).
        deadline = monotonic() + 5
        while True:
            status = client.get(f"/v1/operations/{operation_id}")
            assert status.status_code == 200
            if status.json()["status"] not in {"queued", "running"} or monotonic() > deadline:
                break
        assert status.json()["status"] == "succeeded"
        result = client.get(f"/v1/operations/{operation_id}/result")
        assert result.status_code == 200
        body = result.json()
        validate_payload(f"schemas/operations/{operation_type}.result.schema.json", body)
        for key in ("request_id", "brand_id", "input_hash"):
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
        context = cast(dict[str, object], payload["context"])
        cast(list[dict[str, object]], context["fact_ledger"])[0]["statement"] = text
    elif field == "user_request":
        payload["input"] = {"language": data["language"], field: text}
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
            assert response.json()["error"]["code"] == "invalid_input"
            assert response.json()["error"]["message"] == (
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
        result = run_stub(record)
        del result["output"]
        record.result = result
        record.status = "succeeded"
        await self.store.update(record)


def raising_stub(record: OperationRecord) -> dict[str, object]:
    raise RuntimeError("Unexpected pipeline failure")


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
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_operations_scenario(scenario: str) -> None:
    """Protects the requirement cited by each scenario-table row, through public boundaries."""

    def executor_factory(store: OperationStore, tasks: BackgroundTasks) -> Executor:
        if scenario == "cancel_before":
            return StoppedExecutor()
        if scenario == "invalid_result":
            return UnvalidatedExecutor(store, tasks)
        return StubExecutor(
            store, tasks, pipeline=raising_stub if scenario == "pipeline_exception" else run_stub
        )

    payload = request_fixture()
    with TestClient(
        create_app(
            settings=AUTH_SETTINGS,
            store=InMemoryOperationStore(),
            executor_factory=executor_factory,
        ),
        headers=AUTH_HEADERS,
    ) as client:
        if scenario == "nul_character":
            input_data = cast(dict[str, object], payload["input"])
            original = cast(str, input_data["ambiguity"])
            input_data["ambiguity"] = original + "\u0000"
            response = client.post("/v1/operations", json=payload)
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "invalid_input"
            assert response.json()["error"]["message"] == (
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
                assert response.json()["error"]["code"] == "not_found"
            return
        if scenario in ("missing_brand", "unknown_type", "context_brand", "trailing_newline"):
            if scenario == "missing_brand":
                del payload["brand_id"]
            elif scenario == "unknown_type":
                payload["operation_type"] = "unknown"
            elif scenario == "trailing_newline":
                payload["request_id"] = "req1\n"
            else:
                payload = request_fixture("generate_captions", "low_voice_confidence")
                context = cast(dict[str, object], payload["context"])
                context["brand_id"] = "brand_other"
            response = client.post("/v1/operations", json=payload)
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "invalid_input"
            if scenario in ("missing_brand", "trailing_newline"):
                assert 1 <= len(response.json()["error"]["details"]) <= 10
            return

        submitted = client.post("/v1/operations", json=payload)
        assert submitted.status_code == 202
        operation_id = submitted.json()["operation_id"]
        url = f"/v1/operations/{operation_id}"
        if scenario in ("duplicate", "conflict", "conflict_brand"):
            if scenario == "conflict_brand":
                payload["brand_id"] = "brand_other"
            elif scenario == "conflict":
                input_data = dict(cast(Mapping[str, object], payload["input"]))
                input_data["ambiguity"] = "A different ambiguity."
                payload["input"] = input_data
                payload["input_hash"] = "a" * 64
            response = client.post("/v1/operations", json=payload)
            if scenario == "duplicate":
                assert response.status_code == 200
                assert response.json()["operation_id"] == operation_id
            else:
                assert response.status_code == 409
                assert response.json()["error"]["code"] == "idempotency_conflict"
        elif scenario in ("cancel_before", "cancel_after"):
            if scenario == "cancel_before":
                pending = client.get(f"{url}/result")
                assert pending.status_code == 202
                assert pending.json()["status"] == "queued"
            response = client.post(f"{url}/cancel")
            assert response.status_code == (202 if scenario == "cancel_before" else 200)
            expected = "cancelled" if scenario == "cancel_before" else "succeeded"
            assert client.get(url).json()["status"] == expected
            result = client.get(f"{url}/result")
            assert result.status_code == 200
            assert result.json()["status"] == expected
            validate_payload("schemas/operations/clarify.result.schema.json", result.json())
            if scenario == "cancel_before":
                assert response.json()["status"] == "cancelled"
                assert result.json()["error"]["code"] == "cancelled"
                assert result.json()["stage"] == "queued"
                assert result.json()["progress"] == {"done": 0, "total": 0}
                repeated = client.post(f"{url}/cancel")
                assert repeated.status_code == 200
                assert repeated.json()["status"] == "cancelled"
        else:
            result = client.get(f"{url}/result")
            assert result.status_code == 200
            assert result.json()["status"] == "failed"
            expected_code = (
                "model_unavailable" if scenario == "pipeline_exception" else "output_invalid"
            )
            assert result.json()["error"]["code"] == expected_code
            if scenario == "pipeline_exception":
                assert result.json()["error"]["retryable"] is True
                assert result.json()["error"]["message"] == "internal pipeline error"
            validate_payload("schemas/operations/clarify.result.schema.json", result.json())
            assert client.get(url).json()["status"] == "failed"
