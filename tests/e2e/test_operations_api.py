"""Operations API contract and scenario coverage for #37 and architecture §7."""

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

from content_gen.contracts import validate_payload
from content_gen.main import create_app
from content_gen.operations.executor import StubExecutor
from content_gen.operations.models import OperationRecord
from content_gen.operations.store import InMemoryOperationStore, OperationStore
from content_gen.operations.stubs import run_stub

FIXTURES = Path(__file__).resolve().parents[2] / "contracts" / "fixtures"
OPERATION_TYPES = (
    "generate_captions",
    "rewrite_caption_field",
    "clarify",
    "generate_visual_draft",
    "regenerate_background",
    "interpret_feedback",
)


def request_fixture(operation_type: str = "clarify") -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads((FIXTURES / operation_type / "happy_path.request.json").read_text("utf-8")),
    )


@pytest.mark.parametrize("operation_type", OPERATION_TYPES)
def test_contract_round(operation_type: str) -> None:
    """Protects #37 Done when / architecture §7: asynchronous, contract-valid identity echo."""
    payload = request_fixture(operation_type)
    with TestClient(create_app(store=InMemoryOperationStore())) as client:
        submitted = client.post("/v1/operations", json=payload)
        assert submitted.status_code == 202
        assert submitted.json()["status"] == "queued"
        operation_id = submitted.json()["operation_id"]
        status = client.get(f"/v1/operations/{operation_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "succeeded"
        result = client.get(f"/v1/operations/{operation_id}/result")
        assert result.status_code == 200
        body = result.json()
        validate_payload(f"schemas/operations/{operation_type}.result.schema.json", body)
        for key in ("request_id", "brand_id", "input_hash"):
            assert body[key] == payload[key]
        assert body["operation_id"] == operation_id
        assert body["provenance"]["pipeline_version"] == "stub-0"


def invalid_stub(record: OperationRecord) -> dict[str, object]:
    result = run_stub(record)
    del result["output"]
    return result


SCENARIOS = (
    pytest.param("duplicate", id="architecture-7-idempotent-replay"),
    pytest.param("conflict", id="23-idempotency-conflict"),
    pytest.param("missing_brand", id="AGENTS-2-invalid-boundary-with-details"),
    pytest.param("unknown_type", id="37-unknown-operation-type"),
    pytest.param("cancel_before", id="23-cancel-before-execution"),
    pytest.param("cancel_after", id="37-terminal-cancel-is-idempotent"),
    pytest.param("unknown_id", id="37-unknown-id-transport-404"),
    pytest.param("invalid_result", id="AGENTS-2-invalid-output-guard"),
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_operations_scenario(scenario: str) -> None:
    """Protects the requirement cited by each scenario-table row, through public boundaries."""
    held_tasks = BackgroundTasks()

    def executor_factory(store: OperationStore, tasks: BackgroundTasks) -> StubExecutor:
        return StubExecutor(
            store,
            held_tasks if scenario == "cancel_before" else tasks,
            pipeline=invalid_stub if scenario == "invalid_result" else run_stub,
        )

    payload = request_fixture()
    with TestClient(
        create_app(store=InMemoryOperationStore(), executor_factory=executor_factory)
    ) as client:
        if scenario == "unknown_id":
            for method, suffix in (("GET", ""), ("GET", "/result"), ("POST", "/cancel")):
                response = client.request(method, f"/v1/operations/unknown{suffix}")
                assert response.status_code == 404
                assert response.json()["error"]["code"] == "not_found"
            return
        if scenario in ("missing_brand", "unknown_type"):
            if scenario == "missing_brand":
                del payload["brand_id"]
            else:
                payload["operation_type"] = "unknown"
            response = client.post("/v1/operations", json=payload)
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "invalid_input"
            if scenario == "missing_brand":
                assert 1 <= len(response.json()["error"]["details"]) <= 10
            return

        submitted = client.post("/v1/operations", json=payload)
        assert submitted.status_code == 202
        operation_id = submitted.json()["operation_id"]
        url = f"/v1/operations/{operation_id}"
        if scenario in ("duplicate", "conflict"):
            if scenario == "conflict":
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
            if scenario == "cancel_before":
                asyncio.run(held_tasks())
            expected = "cancelled" if scenario == "cancel_before" else "succeeded"
            assert client.get(url).json()["status"] == expected
            result = client.get(f"{url}/result")
            assert result.status_code == 200
            assert result.json()["status"] == expected
            validate_payload("schemas/operations/clarify.result.schema.json", result.json())
            if scenario == "cancel_before":
                assert result.json()["error"]["code"] == "cancelled"
        else:
            result = client.get(f"{url}/result")
            assert result.status_code == 200
            assert result.json()["status"] == "failed"
            assert result.json()["error"]["code"] == "output_invalid"
            validate_payload("schemas/operations/clarify.result.schema.json", result.json())
            assert client.get(url).json()["status"] == "failed"
