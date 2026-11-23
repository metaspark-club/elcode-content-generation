"""Encode and validate the shared wire responses from operation state."""

import re
from collections.abc import Mapping

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import operation_schema, validate_shared
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.pipelines.visuals.design import validate_background_update, validate_design
from content_gen.prompts.blocks.core import mapping, records, strings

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


def result_body(record: OperationRecord, outcome: TerminalOutcome) -> dict[str, object]:
    if outcome.state != "succeeded" or any(
        getattr(record, key) != record.request.get(key)
        for key in ("request_id", "brand_id", "operation_type", "input_hash")
    ):
        raise ContractViolation(
            "operation-result", [("$", "Result state or identity does not match the submission")]
        )
    body = {
        **_identity(record),
        "brand_id": record.brand_id,
        "operation_type": record.operation_type,
        "snapshot_id": record.request.get("snapshot_id"),
        "input_hash": record.input_hash,
        "output": outcome.output,
        "provenance": outcome.provenance,
    }
    validate_shared("operation-result", body)
    validate_shared(operation_schema(record.operation_type, "output"), outcome.output)
    output = mapping(outcome.output)
    if "design_document" in output:
        design = output["design_document"]
        validate_design(design)
        if record.operation_type == "content.regenerate_background":
            before = mapping(mapping(record.request["input"])["design_document"])
            validate_background_update(before, mapping(design))
    _check_output_semantics(record.operation_type, output)
    _check_output_brand(output, record.brand_id)
    return body


def _check_output_semantics(operation: str, output: Mapping[str, object]) -> None:
    problem = None
    if operation == "content.clarify" and output["default"] not in strings(output["options"]):
        problem = "The clarification default must be one of the options"
    elif operation == "content.interpret_feedback":
        has_patch = output["property_patch"] is not None
        if has_patch != (mapping(output["routing"])["target"] == "parameter"):
            problem = "A property patch is required for parameter edits only"
    elif operation == "content.rewrite_caption_field" and (
        [row["option_index"] for row in records(output["lint"])] != [1, 2, 3]
        or [row["candidate"] for row in records(output["audits"])] != ["1", "2", "3"]
    ):
        problem = "Rewrite options must have matching ordered lint and audit results"
    if not output["warnings"] and (
        len(records(output.get("candidates"))) == 2
        or output.get("background_fallback_used") is True
    ):
        problem = "Warnings are required for a reduced caption set or a background fallback"
    if problem is not None:
        raise ContractViolation(operation_schema(operation, "output"), [("$", problem)])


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
