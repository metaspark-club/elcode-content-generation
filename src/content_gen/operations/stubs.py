"""Fixture-backed content proposals used by the default offline dispatcher."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

from content_gen.operations.models import ErrorCode, OperationRecord, TerminalOutcome, failed
from content_gen.operations.provenance import InMemoryProvenanceSink, ProvenanceRecorder
from content_gen.prompts.blocks.core import records

FIXTURES = Path(__file__).resolve().parents[3] / "contracts" / "fixtures"


def _pins(value: object) -> set[tuple[object, object, object]]:
    return {(pin["record_type"], pin["record_id"], pin["revision"]) for pin in records(value)}


def run_stub(record: OperationRecord) -> TerminalOutcome:
    name = record.operation_type.removeprefix("content.")
    directory = FIXTURES / name
    pins = _pins(record.request.get("depends_on"))
    matched = None
    for path in sorted(directory.glob("*.request.json")):
        request = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.brand_id != request["brand_id"]
            or record.request["input"] != request["input"]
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
    return TerminalOutcome(
        "succeeded",
        output=cast(dict[str, object], fixture["output"]),
        provenance={"pipeline_version": "stub-0", "seeds": fixture["provenance"]["seeds"]},
    )


def with_stub_provenance(record: OperationRecord, outcome: TerminalOutcome) -> TerminalOutcome:
    recorder = ProvenanceRecorder(record.operation_id, record.request, InMemoryProvenanceSink())
    return replace(outcome, provenance=recorder.result_provenance(outcome.provenance))
