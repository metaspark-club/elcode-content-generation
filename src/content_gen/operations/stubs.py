"""Fixture-backed content proposals used by the default offline dispatcher."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

from content_gen.operations.models import ErrorCode, OperationRecord, TerminalOutcome, failed
from content_gen.operations.provenance import InMemoryProvenanceSink, ProvenanceRecorder
from content_gen.prompts.blocks.core import mapping, records

FIXTURES = Path(__file__).resolve().parents[3] / "contracts" / "fixtures"


def run_stub(record: OperationRecord) -> TerminalOutcome:
    name = record.operation_type.removeprefix("content.")
    with (FIXTURES / name / "happy_path.result.json").open(encoding="utf8") as file:
        fixture = json.load(file)
    if record.brand_id != fixture["brand_id"]:
        return failed(ErrorCode.INVALID_REQUEST, "Stub has no fixture for brand")
    output = cast(dict[str, object], fixture["output"])
    if record.operation_type == "content.regenerate_background":
        document = mapping(mapping(record.request["input"])["design_document"])
        layers = records(document["layers"])
        canvas = mapping(document["canvas"])
        background = records(mapping(output["design_document"])["layers"])[0]
        output["design_document"] = {
            **document,
            "layers": [
                {
                    **background,
                    "id": layers[0]["id"],
                    "bbox": {"x": 0, "y": 0, "w": canvas["w"], "h": canvas["h"]},
                },
                *layers[1:],
            ],
        }
    return TerminalOutcome(
        "succeeded",
        output=output,
        provenance={"pipeline_version": "stub-0", "seeds": fixture["provenance"]["seeds"]},
    )


def with_stub_provenance(record: OperationRecord, outcome: TerminalOutcome) -> TerminalOutcome:
    recorder = ProvenanceRecorder(record.operation_id, record.request, InMemoryProvenanceSink())
    return replace(outcome, provenance=recorder.result_provenance(outcome.provenance))
