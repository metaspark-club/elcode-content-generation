"""Fixture-only pipelines. Never relabel another brand's fixture output."""

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import cast

from content_gen.api.errors import RETRYABLE, ErrorCode
from content_gen.contracts import validate_payload
from content_gen.operations.models import (
    TERMINAL_STATUSES,
    OperationRecord,
    OperationStatus,
    Progress,
    utc_now,
)

FIXTURES = Path(__file__).resolve().parents[3] / "contracts" / "fixtures"
IDENTITY_FIELDS = (
    "schema_version",
    "request_id",
    "operation_type",
    "brand_id",
    "input_hash",
    "package_version_id",
    "brief_revision_id",
    "caption_revision_id",
    "design_revision_id",
    "snapshot_id",
)


class StubError(ValueError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


def result_schema(operation_type: str) -> str:
    return f"schemas/operations/{operation_type}.result.schema.json"


def _fixture(operation_type: str) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads((FIXTURES / operation_type / "happy_path.result.json").read_text("utf-8")),
    )


def result_envelope(
    record: OperationRecord,
    status: OperationStatus,
    provenance: Mapping[str, object],
) -> dict[str, object]:
    request = record.request
    result = {key: deepcopy(request[key]) for key in IDENTITY_FIELDS if key in request}
    input_data = cast(Mapping[str, object], request["input"])
    if "snapshot_id" not in request:
        context = cast(Mapping[str, object], request["context"])
        result["snapshot_content_hash"] = context["content_hash"]
    result.update(
        operation_id=record.operation_id,
        language=input_data["language"],
        status=status,
        stage=record.stage,
        progress={"done": record.progress.done, "total": record.progress.total},
        warnings=deepcopy(record.warnings),
        needs_input=deepcopy(record.needs_input),
        provenance=deepcopy(dict(provenance)),
    )
    return result


def _envelope(
    record: OperationRecord,
    status: OperationStatus,
    provenance: Mapping[str, object] | None = None,
) -> dict[str, object]:
    # Failure/cancellation provenance must not depend on fixture I/O succeeding.
    result = result_envelope(
        record,
        status,
        {
            "nodes": [],
            "models": [],
            "seeds": [],
            "bundle_version": 1,
            "content_hash": sha256(b"stub-0").hexdigest(),
            **(provenance or {}),
            "pipeline_version": "stub-0",
        },
    )
    if status == "succeeded":
        result.update(stage="stub", progress={"done": 1, "total": 1})
    return result


def failure_result(
    record: OperationRecord,
    code: ErrorCode,
    message: str,
    *,
    status: OperationStatus = "failed",
) -> dict[str, object]:
    result = _envelope(record, status)
    result["error"] = {"code": code.value, "message": message, "retryable": RETRYABLE[code]}
    validate_payload(result_schema(record.operation_type), result)
    return result


def finalize_result(record: OperationRecord, result: dict[str, object] | None) -> bool:
    """Validate terminal output; return whether it needed replacement with a failure."""
    replaced = False
    try:
        validate_payload(result_schema(record.operation_type), result)
        if result is None or result["brand_id"] != record.brand_id:
            raise StubError(ErrorCode.OUTPUT_INVALID, "Result brand_id does not match request")
        if result["status"] not in TERMINAL_STATUSES:
            raise StubError(ErrorCode.OUTPUT_INVALID, "Executor returned a nonterminal result")
        progress = cast(Mapping[str, int], result["progress"])
        Progress(done=progress["done"], total=progress["total"])
    except ValueError:
        result = failure_result(record, ErrorCode.OUTPUT_INVALID, "Result failed output validation")
        replaced = True
    record.result = result
    record.status = cast(OperationStatus, result["status"])
    record.stage = cast(str, result["stage"])
    progress = cast(Mapping[str, int], result["progress"])
    record.progress = Progress(done=progress["done"], total=progress["total"])
    record.error = cast(dict[str, object] | None, result.get("error"))
    record.warnings = cast(list[str], result["warnings"])
    record.needs_input = cast(list[str], result["needs_input"])
    record.completed_at = record.completed_at or utc_now()
    return replaced


def _check_brand(value: object, brand_id: str) -> None:
    if isinstance(value, dict):
        if "brand_id" in value and value["brand_id"] != brand_id:
            raise StubError(ErrorCode.OUTPUT_INVALID, "Stub result has a different brand_id")
        for child in value.values():
            _check_brand(child, brand_id)
    elif isinstance(value, list):
        for child in value:
            _check_brand(child, brand_id)


def _fixture_result(record: OperationRecord, operation_type: str) -> dict[str, object]:
    fixture = _fixture(operation_type)
    if record.brand_id != fixture["brand_id"]:
        raise StubError(ErrorCode.INVALID_INPUT, "stub has no fixture for brand")
    result = _envelope(record, "succeeded", cast(Mapping[str, object], fixture["provenance"]))
    result["output"] = deepcopy(fixture["output"])
    _check_brand(result, record.brand_id)
    return result


def generate_captions(record: OperationRecord) -> dict[str, object]:
    return _fixture_result(record, "generate_captions")


def rewrite_caption_field(record: OperationRecord) -> dict[str, object]:
    return _fixture_result(record, "rewrite_caption_field")


def clarify(record: OperationRecord) -> dict[str, object]:
    return _fixture_result(record, "clarify")


def generate_visual_draft(record: OperationRecord) -> dict[str, object]:
    return _fixture_result(record, "generate_visual_draft")


def regenerate_background(record: OperationRecord) -> dict[str, object]:
    return _fixture_result(record, "regenerate_background")


def interpret_feedback(record: OperationRecord) -> dict[str, object]:
    return _fixture_result(record, "interpret_feedback")


STUB_PIPELINES: dict[str, Callable[[OperationRecord], dict[str, object]]] = {
    "generate_captions": generate_captions,
    "rewrite_caption_field": rewrite_caption_field,
    "clarify": clarify,
    "generate_visual_draft": generate_visual_draft,
    "regenerate_background": regenerate_background,
    "interpret_feedback": interpret_feedback,
}


def run_stub(record: OperationRecord) -> dict[str, object]:
    return STUB_PIPELINES[record.operation_type](record)
