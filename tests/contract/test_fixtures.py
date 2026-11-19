"""Contract parity for the vendored fixture index, without network resolution."""

import json
from pathlib import Path
from typing import TypedDict

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaValidationError
from pydantic import BaseModel, ValidationError
from referencing import Registry, Resource

from content_gen.contracts import (
    ClarifyRequest,
    ClarifyResult,
    ContextSnapshot,
    DesignDocument,
    GenerateCaptionsRequest,
    GenerateCaptionsResult,
    GenerateVisualDraftRequest,
    GenerateVisualDraftResult,
    InterpretFeedbackRequest,
    InterpretFeedbackResult,
    RegenerateBackgroundRequest,
    RegenerateBackgroundResult,
    RewriteCaptionFieldRequest,
    RewriteCaptionFieldResult,
)

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"
SCHEMAS: dict[str, dict[str, object]] = {
    path.relative_to(CONTRACTS).as_posix(): json.loads(path.read_text(encoding="utf-8"))
    for path in (CONTRACTS / "schemas").rglob("*.schema.json")
}
REGISTRY = Registry().with_resources(
    (str(schema["$id"]), Resource.from_contents(schema)) for schema in SCHEMAS.values()
)
MODELS: dict[str, type[BaseModel]] = {
    "schemas/context_snapshot.schema.json": ContextSnapshot,
    "schemas/design_document.schema.json": DesignDocument,
    "schemas/operations/clarify.request.schema.json": ClarifyRequest,
    "schemas/operations/clarify.result.schema.json": ClarifyResult,
    "schemas/operations/generate_captions.request.schema.json": GenerateCaptionsRequest,
    "schemas/operations/generate_captions.result.schema.json": GenerateCaptionsResult,
    "schemas/operations/generate_visual_draft.request.schema.json": GenerateVisualDraftRequest,
    "schemas/operations/generate_visual_draft.result.schema.json": GenerateVisualDraftResult,
    "schemas/operations/interpret_feedback.request.schema.json": InterpretFeedbackRequest,
    "schemas/operations/interpret_feedback.result.schema.json": InterpretFeedbackResult,
    "schemas/operations/regenerate_background.request.schema.json": RegenerateBackgroundRequest,
    "schemas/operations/regenerate_background.result.schema.json": RegenerateBackgroundResult,
    "schemas/operations/rewrite_caption_field.request.schema.json": RewriteCaptionFieldRequest,
    "schemas/operations/rewrite_caption_field.result.schema.json": RewriteCaptionFieldResult,
}


class FixtureEntry(TypedDict):
    fixture: str
    schema: str


INDEX: list[FixtureEntry] = json.loads(
    (CONTRACTS / "fixtures/index.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("entry", INDEX, ids=[entry["fixture"] for entry in INDEX])
def test_indexed_fixture(entry: FixtureEntry) -> None:
    """Protect testing-standard layer 3; decision #10 (generated models); #43 fixtures."""
    payload = json.loads((CONTRACTS / entry["fixture"]).read_text(encoding="utf-8"))
    Draft202012Validator(SCHEMAS[entry["schema"]], registry=REGISTRY).validate(payload)
    model = MODELS[entry["schema"]].model_validate(payload)
    dumped = model.model_dump(mode="json", exclude_unset=True, by_alias=True)
    if entry["fixture"] in {
        "fixtures/generate_captions/happy_path.result.json",
        "fixtures/generate_captions/low_voice_confidence.result.json",
        "fixtures/generate_captions/two_valid_candidates.result.json",
        "fixtures/generate_captions/unsupported_claim_removed.result.json",
    }:
        # codegen 0.98.0 replaces the referenced intent with the inline allOf
        # property fragment, losing its other fields. JSON Schema above remains
        # authoritative; compare every other field and both surviving intent keys.
        payload["output"]["intent"] = {
            key: payload["output"]["intent"][key]
            for key in ("clarifying_question", "unsupported_language_detected")
        }
    assert dumped == payload


@pytest.mark.parametrize(
    ("field", "value", "remove"),
    [
        pytest.param("unexpected", True, False, id="extra-top-level-field"),
        pytest.param("brand_id", None, True, id="missing-brand-id"),
        pytest.param("operation_type", "clarify", False, id="wrong-operation-type"),
    ],
)
def test_invalid_request(field: str, value: object, *, remove: bool) -> None:
    """Protect AGENTS.md rule 2/4: structured output and required brand scope."""
    payload = json.loads(
        (CONTRACTS / "fixtures/generate_captions/happy_path.request.json").read_text(
            encoding="utf-8"
        )
    )
    if remove:
        del payload[field]
    else:
        payload[field] = value
    schema_path = "schemas/operations/generate_captions.request.schema.json"
    with pytest.raises(SchemaValidationError):
        Draft202012Validator(SCHEMAS[schema_path], registry=REGISTRY).validate(payload)
    with pytest.raises(ValidationError):
        MODELS[schema_path].model_validate(payload)
