"""Encode and validate the shared wire responses from operation state."""

import re
from collections.abc import Mapping, Set
from typing import cast

from content_gen.agents.c8_checks import field_errors
from content_gen.agents.c9_checks import clarification_errors
from content_gen.agents.r1_checks import PatchError, fallback_routing, resolve_patch, routing_errors
from content_gen.agents.r1_feedback import FeedbackInput
from content_gen.agents.v0_checks import source_span_matches
from content_gen.contracts import ContractViolation, validate_payload
from content_gen.contracts.shared import operation_schema, validate_shared
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.snapshot import snapshot_provenance
from content_gen.pipelines.visuals.design import (
    VISUAL_RESULT_SCHEMA,
    validate_background_update,
    validate_design,
)
from content_gen.prompts.blocks.core import eligible, mapping, records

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
    data = mapping(record.request["input"])
    if outcome.provenance.get("snapshot") != snapshot_provenance(mapping(data.get("snapshot"))):
        raise ContractViolation(
            "operation-result",
            [("$.provenance.snapshot", "Snapshot provenance must match the submitted snapshot")],
        )
    if "design_document" in output:
        design = output["design_document"]
        validate_design(design)
        if record.operation_type == "content.regenerate_background":
            validate_background_update(mapping(data["design_document"]), mapping(design))
    _check_output_semantics(record.operation_type, data, output)
    _check_output_brand(output, record.brand_id)
    return body


def _check_output_semantics(
    operation: str, data: Mapping[str, object], output: Mapping[str, object]
) -> None:
    problems: list[str] = []
    if operation == "content.clarify":
        problems.extend(clarification_errors(output))
    elif operation == "content.interpret_feedback":
        _check_feedback_output(data, output)
    elif operation == "content.generate_visual_draft":
        _check_visual_output(data, output)
    if operation in ("content.generate_captions", "content.rewrite_caption_field"):
        snapshot = mapping(data.get("snapshot"))
        ledger = {
            str(row["fact_id"]) for row in records(snapshot.get("fact_ledger")) if eligible(row)
        }
        _check_caption_citations(operation, ledger, output)
        if operation == "content.rewrite_caption_field":
            problems.extend(
                field_errors(
                    output, str(data["current_text"]), cast(int, data["max_chars"]), ledger
                )
            )
            if [row["option_index"] for row in records(output["lint"])] != [1, 2, 3] or [
                row["candidate"] for row in records(output["audits"])
            ] != ["1", "2", "3"]:
                problems.append("Rewrite options must have matching ordered lint and audit results")
    if not output["warnings"] and (
        len(records(output.get("candidates"))) == 2
        or output.get("background_fallback_used") is True
    ):
        problems.append("Warnings are required for a reduced caption set or a background fallback")
    if problems:
        raise ContractViolation(
            operation_schema(operation, "output"), [("$", item) for item in problems]
        )


def _check_caption_citations(
    operation: str, ledger: Set[str], output: Mapping[str, object]
) -> None:
    proposals = records(output.get("candidates", output.get("options")))
    audits = records(output.get("audits"))
    citations = {
        claim["fact_id"]
        for rows, key in ((proposals, "claims_used"), (audits, "claims"))
        for row in rows
        for claim in records(row[key])
        if claim.get("fact_id") is not None
    }
    if citations - ledger:
        raise ContractViolation(
            operation_schema(operation, "output"),
            [("$", "Caption citations must come from the submitted public fact ledger")],
        )


def _check_visual_output(data: Mapping[str, object], output: Mapping[str, object]) -> None:
    poster = mapping(output["poster_copy"])
    validate_payload(VISUAL_RESULT_SCHEMA, poster, definition="v0_poster_copy")
    caption = str(mapping(data["approved_caption"])["caption"])
    for role, slot in mapping(poster["slots"]).items():
        if slot is not None and not source_span_matches(str(mapping(slot)["source_span"]), caption):
            raise ContractViolation(
                "content-generate-visual-draft-output",
                [
                    (
                        f"$.poster_copy.slots.{role}.source_span",
                        "Source span must come from the approved caption",
                    )
                ],
            )
    for item in records(output["vision_scores"]):
        validate_payload(VISUAL_RESULT_SCHEMA, item["score"], definition="v3_vision_score")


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
