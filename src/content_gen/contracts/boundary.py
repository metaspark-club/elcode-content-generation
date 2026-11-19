"""Validate JSON Schema before constructing the generated typed view."""

import json
from functools import cache
from itertools import islice
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import BaseModel
from referencing import Registry, Resource
from referencing.jsonschema import Schema

from .generated.context_snapshot_schema import StructuredContentContextSnapshot
from .generated.design_document_schema import DesignDocument
from .generated.operations.clarify_request_schema import ClarifyRequest
from .generated.operations.clarify_result_schema import ClarifyResult
from .generated.operations.generate_captions_request_schema import GenerateCaptionsRequest
from .generated.operations.generate_captions_result_schema import GenerateCaptionsResult
from .generated.operations.generate_visual_draft_request_schema import GenerateVisualDraftRequest
from .generated.operations.generate_visual_draft_result_schema import GenerateVisualDraftResult
from .generated.operations.interpret_feedback_request_schema import InterpretFeedbackRequest
from .generated.operations.interpret_feedback_result_schema import InterpretFeedbackResult
from .generated.operations.regenerate_background_request_schema import RegenerateBackgroundRequest
from .generated.operations.regenerate_background_result_schema import RegenerateBackgroundResult
from .generated.operations.rewrite_caption_field_request_schema import RewriteCaptionFieldRequest
from .generated.operations.rewrite_caption_field_result_schema import RewriteCaptionFieldResult

MODEL_SCHEMAS: dict[type[BaseModel], str] = {
    StructuredContentContextSnapshot: "schemas/context_snapshot.schema.json",
    DesignDocument: "schemas/design_document.schema.json",
    ClarifyRequest: "schemas/operations/clarify.request.schema.json",
    ClarifyResult: "schemas/operations/clarify.result.schema.json",
    GenerateCaptionsRequest: "schemas/operations/generate_captions.request.schema.json",
    GenerateCaptionsResult: "schemas/operations/generate_captions.result.schema.json",
    GenerateVisualDraftRequest: "schemas/operations/generate_visual_draft.request.schema.json",
    GenerateVisualDraftResult: "schemas/operations/generate_visual_draft.result.schema.json",
    InterpretFeedbackRequest: "schemas/operations/interpret_feedback.request.schema.json",
    InterpretFeedbackResult: "schemas/operations/interpret_feedback.result.schema.json",
    RegenerateBackgroundRequest: "schemas/operations/regenerate_background.request.schema.json",
    RegenerateBackgroundResult: "schemas/operations/regenerate_background.result.schema.json",
    RewriteCaptionFieldRequest: "schemas/operations/rewrite_caption_field.request.schema.json",
    RewriteCaptionFieldResult: "schemas/operations/rewrite_caption_field.result.schema.json",
}


# The public exception name is fixed by the contracts boundary API.
class ContractViolation(ValueError):  # noqa: N818
    """A schema violation with at most ten JSON-path/message pairs."""

    def __init__(self, schema: str, errors: list[tuple[str, str]]) -> None:
        self.schema = schema
        self.errors = errors[:10]
        details = "; ".join(f"{path}: {message}" for path, message in self.errors)
        super().__init__(f"Contract violation in {schema}: {details}")


@cache
def _contract_schemas() -> dict[str, dict[str, object]]:
    # The vendored contracts live beside src/, independent of the caller's CWD.
    root = Path(__file__).resolve().parents[3] / "contracts"
    schemas: dict[str, dict[str, object]] = {
        path.relative_to(root).as_posix(): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "schemas").rglob("*.schema.json"))
    }
    return schemas


@cache
def contract_registry() -> Registry[Schema]:
    """Return the shared offline registry of vendored contracts, indexed by $id."""
    # No retrieve callback: references resolve locally by $id, never over the network.
    return Registry[Schema]().with_resources(
        (str(schema["$id"]), Resource.from_contents(schema))
        for schema in _contract_schemas().values()
    )


@cache
def _validators() -> dict[str, Draft202012Validator]:
    return {
        path: Draft202012Validator(schema, registry=contract_registry())
        for path, schema in _contract_schemas().items()
    }


def validate_payload(schema: str, payload: object) -> None:
    """Validate against a vendored schema path relative to contracts/."""
    validators = _validators()
    if schema not in validators:
        raise KeyError(f"Unknown contract schema: {schema!r}")
    errors = [
        (error.json_path, error.message)
        for error in islice(validators[schema].iter_errors(payload), 10)
    ]
    if errors:
        raise ContractViolation(schema, errors)


def parse[M: BaseModel](model: type[M], payload: object) -> M:
    """Return a typed view only after authoritative JSON Schema validation."""
    if model not in MODEL_SCHEMAS:
        raise KeyError(f"Unsupported contract model {model.__module__}.{model.__qualname__}")
    validate_payload(MODEL_SCHEMAS[model], payload)
    return model.model_validate(payload)
