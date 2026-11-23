"""Encode and validate the shared wire responses from operation state."""

import json
import re
from collections.abc import Mapping
from dataclasses import replace

from content_gen.agents.c9_checks import clarification_errors
from content_gen.agents.r1_checks import PatchError, fallback_routing, resolve_patch, routing_errors
from content_gen.agents.r1_feedback import FeedbackInput
from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import operation_schema, validate_shared
from content_gen.operations.caption_result import (
    CAPTION_AUDIT_RECEIPTS,
    caption_audit_receipts,
    caption_result_errors,
    carried_audit_receipts,
)
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.snapshot import (
    SnapshotInputError,
    load_pinned_snapshot,
    snapshot_provenance,
)
from content_gen.operations.stubs import FIXTURES, run_stub
from content_gen.pipelines.visuals.result_checks import validate_visual_result
from content_gen.prompts.blocks.core import mapping, records

STAGE_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _identity(record: OperationRecord) -> dict[str, object]:
    return {
        "schema_version": 2,
        "operation_id": record.operation_id,
        "request_id": record.request_id,
    }


def submission_body(record: OperationRecord, *, created: bool) -> dict[str, object]:
    body = {**_identity(record), "state": record.status, "created": created}
    validate_shared("operation-submission", body)
    return body


def status_body(record: OperationRecord) -> dict[str, object]:
    body = {**_identity(record), "state": record.status}
    if STAGE_NAME.fullmatch(record.stage):
        body["stage"] = record.stage
    if record.status == "failed":
        body["error"] = record.error
    elif record.progress.total:
        body["progress_percent"] = 100 * record.progress.done // record.progress.total
    validate_shared("operation-status", body)
    return body


def _stub_audit_receipts(record: OperationRecord) -> dict[str, str]:
    output = run_stub(record).output
    if output is not None:
        return caption_audit_receipts(output)

    # A fixture-backed pipeline may decorate the stored snapshot for a provenance run.
    # A unique fixture pinned by the submission can still supply the original audit.
    keys = ("brand_id", "snapshot_id", "input_hash", "depends_on")
    matches = []
    for path in (FIXTURES / "generate_captions").glob("*.request.json"):
        fixture = mapping(json.loads(path.read_text(encoding="utf-8")))
        if all(fixture.get(key) == record.request.get(key) for key in keys):
            matches.append(dict(fixture))
    if len(matches) == 1:
        return caption_audit_receipts(mapping(run_stub(replace(record, request=matches[0])).output))
    return {}


def result_body(
    record: OperationRecord, outcome: TerminalOutcome | None = None
) -> dict[str, object]:
    outcome = outcome if outcome is not None else record.outcome
    if (
        outcome is None
        or outcome.state != "succeeded"
        or outcome.error is not None
        or any(
            getattr(record, key) != record.request.get(key)
            for key in ("request_id", "brand_id", "operation_type", "input_hash")
        )
    ):
        raise ContractViolation(
            "operation-result", [("$", "Result state or identity does not match the submission")]
        )
    wire_output = outcome.output
    receipts = None
    if record.operation_type == "content.generate_captions" and wire_output is not None:
        wire_output = dict(wire_output)
        receipts = wire_output.pop(CAPTION_AUDIT_RECEIPTS, None)
    body = {
        **_identity(record),
        "brand_id": record.brand_id,
        "operation_type": record.operation_type,
        "snapshot_id": record.request.get("snapshot_id"),
        "input_hash": record.input_hash,
        "output": wire_output,
        "provenance": outcome.provenance,
    }
    validate_shared("operation-result", body)
    validate_shared(operation_schema(record.operation_type, "output"), wire_output)
    output = mapping(wire_output)
    data = mapping(record.request["input"])
    if outcome.provenance.get("snapshot") != snapshot_provenance(mapping(data.get("snapshot"))):
        raise ContractViolation(
            "operation-result",
            [("$.provenance.snapshot", "Snapshot provenance must match the submitted snapshot")],
        )
    if record.operation_type in (
        "content.generate_captions",
        "content.rewrite_caption_field",
        "content.generate_visual_draft",
        "content.regenerate_background",
    ):
        try:
            # The pipeline logs dropped items once. Polling a result repeats only the guard.
            data = {**data, "snapshot": load_pinned_snapshot(record.request, log_drops=False)}
        except SnapshotInputError as exc:
            raise ContractViolation("operation-result", [("$.input.snapshot", str(exc))]) from exc
    _check_output_semantics(record, data, output)
    if record.operation_type == "content.generate_captions" and "candidates" in output:
        if outcome.provenance.get("pipeline_version") == "stub-0":
            # The offline pipeline uses already audited, service-owned fixtures.
            receipts = _stub_audit_receipts(record)
        elif receipts is None:
            receipts = carried_audit_receipts(output)
        if receipts != caption_audit_receipts(output):
            raise ContractViolation(
                "operation-result",
                [("$.output.candidates", "Captions must match their audit receipts")],
            )
    _check_output_brand(output, record.brand_id)
    return body


def _check_output_semantics(
    record: OperationRecord, data: Mapping[str, object], output: Mapping[str, object]
) -> None:
    operation = record.operation_type
    problems: list[str] = []
    if operation == "content.clarify":
        problems.extend(clarification_errors(output))
    elif operation == "content.interpret_feedback":
        _check_feedback_output(data, output)
    elif operation in ("content.generate_visual_draft", "content.regenerate_background"):
        validate_visual_result(
            operation, data, output, mapping(data["snapshot"]), record.operation_id
        )
    elif operation in ("content.generate_captions", "content.rewrite_caption_field"):
        problems.extend(caption_result_errors(operation, data, output))
    if not output["warnings"] and (
        len(records(output.get("candidates"))) == 2
        or output.get("background_fallback_used") is True
    ):
        problems.append("Warnings are required for a reduced caption set or a background fallback")
    if problems:
        raise ContractViolation(
            operation_schema(operation, "output"), [("$", item) for item in problems]
        )


def _check_feedback_output(data: Mapping[str, object], output: Mapping[str, object]) -> None:
    inp = FeedbackInput.from_request(data)
    routing = mapping(output["routing"])
    remember = routing["scope"] == "remember"
    # The known clarification fallback is also valid when a remember request cannot be routed.
    errors = routing_errors(routing, inp) if routing != fallback_routing(inp.comment) else []
    if routing["remember"] is not remember or (remember and not inp.allows_remember()):
        errors.append("Remember must agree with the scope and the submitted feedback")
    patch = None
    if routing["target"] == "parameter" and not errors:
        try:
            patch = resolve_patch(routing, inp.design_summary)
        except PatchError as exc:
            errors.append(str(exc))
    if output["property_patch"] != patch:
        errors.append("Property patch must match the resolved route")
    if errors:
        raise ContractViolation(
            "content-interpret-feedback-output", [("$", message) for message in errors]
        )


def _check_output_brand(value: object, brand_id: str) -> None:
    if isinstance(value, dict):
        if "brand_id" in value and value["brand_id"] != brand_id:
            raise ContractViolation(
                "operation-result", [("$.output", "Output belongs to another brand")]
            )
        for child in value.values():
            _check_output_brand(child, brand_id)
    elif isinstance(value, list):
        for child in value:
            _check_output_brand(child, brand_id)
