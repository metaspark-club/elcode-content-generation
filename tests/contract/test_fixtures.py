"""Contract parity and schema-authoritative rejection, without network resolution."""

import json
from pathlib import Path
from typing import TypedDict

import pytest
from pydantic import BaseModel

from content_gen.contracts import (
    ContextSnapshot,
    ContractViolation,
    GenerateCaptionsRequest,
    GenerateCaptionsResult,
    GenerateVisualDraftResult,
    RewriteCaptionFieldRequest,
    parse,
    validate_payload,
)
from content_gen.contracts.boundary import MODEL_SCHEMAS

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"
SCHEMA_MODELS = {schema: model for model, schema in MODEL_SCHEMAS.items()}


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
    model = parse(SCHEMA_MODELS[entry["schema"]], payload)
    dumped = model.model_dump(mode="json", exclude_unset=True, by_alias=True)
    validate_payload(entry["schema"], dumped)  # Finding 12: serialization preserves the contract.
    assert _canonical(dumped) == _canonical(payload)


def _canonical(value: object) -> str:
    """JSON text with one number type (80 == 80.0, as in JSON) but bools kept distinct.

    Codegen types JSON `number` as float, so integral numbers dump as 80.0; that is not a
    contract change. Booleans are never folded into numbers (Finding 12: false must not become 0).
    """

    def norm(v: object) -> object:
        if isinstance(v, bool):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v

    return json.dumps(norm(value), sort_keys=True)


@pytest.mark.parametrize(
    ("fixture", "pointer", "value", "remove", "model"),
    [
        # AGENTS.md rule 2: request envelope additionalProperties: false.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/unexpected",
            True,
            False,
            GenerateCaptionsRequest,
            id="extra-top-level-field",
        ),
        # AGENTS.md rule 4: request envelope requires brand_id.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/brand_id",
            None,
            True,
            GenerateCaptionsRequest,
            id="missing-brand-id",
        ),
        # Operation schema narrows operation_type with const.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/operation_type",
            "clarify",
            False,
            GenerateCaptionsRequest,
            id="wrong-operation-type",
        ),
        # Finding 1, decision #27: layer props are closed according to layer type.
        pytest.param(
            "generate_visual_draft/happy_path.result.json",
            "/output/design_document/layers/0/props/unexpected",
            True,
            False,
            GenerateVisualDraftResult,
            id="closed-layer-props",
        ),
        # Finding 3, AGENTS.md rule 3: a passing audit cannot contain unsupported claims.
        pytest.param(
            "generate_captions/happy_path.result.json",
            "/output/audits/0/claims/0/verdict",
            "unsupported",
            False,
            GenerateCaptionsResult,
            id="unsupported-passing-claim",
        ),
        # Finding 4: caption input oneOf permits brief or user_request, never both.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/input/user_request",
            "Write a caption.",
            False,
            GenerateCaptionsRequest,
            id="exclusive-caption-input",
        ),
        # Finding 5, architecture section 7: succeeded results require output.
        pytest.param(
            "generate_captions/happy_path.result.json",
            "/output",
            None,
            True,
            GenerateCaptionsResult,
            id="succeeded-without-output",
        ),
        # Finding 6: intent-only clarification requires a non-null question.
        pytest.param(
            "generate_captions/clarifying_question.result.json",
            "/output/intent/clarifying_question",
            None,
            False,
            GenerateCaptionsResult,
            id="clarification-without-question",
        ),
        # Finding 8: conditional public facts require a condition (if/then).
        pytest.param(
            "context_snapshot/elcode_minimal.json",
            "/fact_ledger/0/public_use",
            "conditional",
            False,
            ContextSnapshot,
            id="conditional-fact-without-condition",
        ),
        # Finding 9: layer rewrites require layer_id and design_revision_id.
        pytest.param(
            "rewrite_caption_field/happy_path.request.json",
            "/input/target_kind",
            "layer",
            False,
            RewriteCaptionFieldRequest,
            id="layer-rewrite-without-pins",
        ),
    ],
)
def test_boundary_rejection(
    fixture: str, pointer: str, value: object, *, remove: bool, model: type[BaseModel]
) -> None:
    """Protect the schema rule cited by each boundary-rejection row."""
    payload = json.loads((CONTRACTS / "fixtures" / fixture).read_text(encoding="utf-8"))
    segments = pointer.lstrip("/").split("/")
    parent = payload
    for segment in segments[:-1]:
        parent = parent[int(segment)] if isinstance(parent, list) else parent[segment]
    if remove:
        del parent[segments[-1]]
    else:
        parent[segments[-1]] = value
    with pytest.raises(ContractViolation):
        parse(model, payload)
