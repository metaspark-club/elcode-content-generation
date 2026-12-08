"""Fixture-backed content proposals used by the default offline dispatcher."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

from content_gen.operations.caption_result import caption_audit_receipts
from content_gen.operations.models import ErrorCode, OperationRecord, TerminalOutcome, failed
from content_gen.operations.provenance import InMemoryProvenanceSink, ProvenanceRecorder
from content_gen.pipelines.visuals.design import asset_id, cutout_prefix, is_cutout_mask_key
from content_gen.prompts.blocks.core import mapping, records

FIXTURES = Path(__file__).resolve().parents[3] / "contracts" / "fixtures"


def _pins(value: object) -> set[tuple[object, object, object]]:
    return {(pin["record_type"], pin["record_id"], pin["revision"]) for pin in records(value)}


def _bind_image_receipts(
    output: dict[str, object], fixture_operation_id: str, record: OperationRecord
) -> None:
    """Rebind the fixture's image-worker outputs to this submitted operation."""
    old_prefix = f"generated/{record.brand_id}/{fixture_operation_id}/"
    new_prefix = f"generated/{record.brand_id}/{record.operation_id}/"
    mask_prefix = cutout_prefix(record.brand_id)
    ids: dict[str, str] = {}
    for receipt in cast(list[dict[str, object]], output["generated_assets"]):
        old_key = str(receipt["s3_key"])
        if record.operation_type == "content.generate_visual_draft" and is_cutout_mask_key(
            old_key, mask_prefix
        ):
            if receipt["asset_id"] != asset_id(old_key) or receipt["seed"] != 0:
                raise ValueError("Visual fixture contains an invalid cut-out receipt")
            continue
        if not old_key.startswith(old_prefix):
            raise ValueError("Visual fixture contains an image from a different operation")
        key = new_prefix + old_key[len(old_prefix) :]
        identifier = asset_id(key)
        ids[str(receipt["asset_id"])] = identifier
        receipt.update(s3_key=key, asset_id=identifier)
    for score in cast(list[dict[str, object]], output.get("vision_scores", [])):
        score["asset_id"] = ids[str(score["asset_id"])]
    output["background_candidates"] = [
        ids[identifier] for identifier in cast(list[str], output["background_candidates"])
    ]
    design = cast(dict[str, object], output["design_document"])
    for layer in cast(list[dict[str, object]], design["layers"]):
        props = cast(dict[str, object], layer["props"])
        if str(props.get("asset_id")) in ids:
            props["asset_id"] = ids[str(props["asset_id"])]


def run_stub(record: OperationRecord) -> TerminalOutcome:
    name = record.operation_type.removeprefix("content.")
    directory = FIXTURES / name
    pins = _pins(record.request.get("depends_on"))
    data = mapping(record.request["input"])
    if name == "generate_visual_draft":
        # Storage lookups do not affect fixture matching.
        data = {key: value for key, value in data.items() if key != "photo_sources"}
    matched = None
    for path in sorted(directory.glob("*.request.json")):
        request = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.brand_id != request["brand_id"]
            or data != request["input"]
            or pins != _pins(request["depends_on"])
        ):
            continue
        if record.request_id == request["request_id"]:
            matched = path
            break
        if matched is None or path.name == "happy_path.request.json":
            matched = path
    if matched is None:
        return failed(ErrorCode.INVALID_REQUEST, "Stub has no fixture for the submitted input")
    result_path = matched.with_suffix("").with_suffix(".result.json")
    fixture = json.loads(result_path.read_text(encoding="utf-8"))
    if fixture.get("state") == "failed":
        return TerminalOutcome("failed", error=fixture["error"])
    if fixture.get("state") == "cancelled":
        return TerminalOutcome("cancelled")
    output = cast(dict[str, object], fixture["output"])
    if "generated_assets" in output:
        _bind_image_receipts(output, fixture["operation_id"], record)
    return TerminalOutcome(
        "succeeded",
        output=output,
        provenance={"pipeline_version": "stub-0"},
        receipts=caption_audit_receipts(output) if name == "generate_captions" else {},
    )


def with_stub_provenance(record: OperationRecord, outcome: TerminalOutcome) -> TerminalOutcome:
    recorder = ProvenanceRecorder(record.operation_id, record.request, InMemoryProvenanceSink())
    return replace(
        outcome, provenance=recorder.result_provenance(outcome.provenance, output=outcome.output)
    )
