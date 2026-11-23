"""Contract parity and schema-authoritative rejection, without network resolution."""

import json
from pathlib import Path

import pytest

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import (
    CONTENT_OPERATIONS,
    SHARED_CONTRACTS,
    operation_schema,
    validate_shared,
)
from content_gen.operations.requests import parse_content_request

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"
SHARED_SCHEMAS = {
    "operation-request",
    "operation-submission",
    "operation-status",
    "operation-result",
    "error",
    "context-snapshot",
    *(operation_schema(name, "input") for name in CONTENT_OPERATIONS),
    *(operation_schema(name, "output") for name in CONTENT_OPERATIONS),
}
SHARED_FIXTURES = SHARED_CONTRACTS / "fixtures"


@pytest.mark.parametrize(
    "fixture",
    [
        pytest.param(path, id=path.relative_to(SHARED_FIXTURES).as_posix())
        for schema in sorted(SHARED_SCHEMAS)
        for path in sorted((SHARED_FIXTURES / schema).glob("*/*.json"))
    ],
)
def test_shared_fixture(fixture: Path) -> None:
    """Protect #147: shared fixture acceptance and rejection at the service boundary."""
    schema, disposition, _ = fixture.relative_to(SHARED_FIXTURES).parts
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    if disposition == "valid":
        validate_shared(schema, payload)
    else:
        with pytest.raises(ContractViolation):
            validate_shared(schema, payload)


@pytest.mark.parametrize(
    ("fixture", "pointer", "value", "remove", "schema"),
    [
        # AGENTS.md rule 2: request envelope additionalProperties: false.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/unexpected",
            True,
            False,
            "operation-request",
            id="extra-top-level-field",
        ),
        # AGENTS.md rule 4: request envelope requires brand_id.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/brand_id",
            None,
            True,
            "operation-request",
            id="missing-brand-id",
        ),
        # Operation schema narrows operation_type with const.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/operation_type",
            "content.clarify",
            False,
            "operation-request",
            id="wrong-operation-type",
        ),
        # Finding 1, decision #27: layer props are closed according to layer type.
        pytest.param(
            "generate_visual_draft/happy_path.result.json",
            "/output/design_document/layers/0/props/unexpected",
            True,
            False,
            "operation-result",
            id="closed-layer-props",
        ),
        # Finding 3, AGENTS.md rule 3: a passing audit cannot contain unsupported claims.
        pytest.param(
            "generate_captions/happy_path.result.json",
            "/output/audits/0/claims/0/verdict",
            "unsupported",
            False,
            "operation-result",
            id="unsupported-passing-claim",
        ),
        # Finding 4: caption input oneOf permits brief or user_request, never both.
        pytest.param(
            "generate_captions/happy_path.request.json",
            "/input/user_request",
            "Write a caption.",
            False,
            "operation-request",
            id="exclusive-caption-input",
        ),
        # Finding 5, architecture section 7: succeeded results require output.
        pytest.param(
            "generate_captions/happy_path.result.json",
            "/output",
            None,
            True,
            "operation-result",
            id="succeeded-without-output",
        ),
        # Finding 6: intent-only clarification requires a non-null question.
        pytest.param(
            "generate_captions/clarifying_question.result.json",
            "/output/intent/clarifying_question",
            None,
            False,
            "operation-result",
            id="clarification-without-question",
        ),
        # Finding 8: conditional public facts require a condition (if/then).
        pytest.param(
            "context_snapshot/elcode_minimal.json",
            "/fact_ledger/0/public_use",
            "conditional",
            False,
            "context-snapshot",
            id="conditional-fact-without-condition",
        ),
        # Finding 9: layer rewrites require layer_id and a design_revision pin.
        pytest.param(
            "rewrite_caption_field/happy_path.request.json",
            "/input/target_kind",
            "layer",
            False,
            "operation-request",
            id="layer-rewrite-without-pins",
        ),
    ],
)
def test_boundary_rejection(
    fixture: str, pointer: str, value: object, *, remove: bool, schema: str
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
        _validate_fixture(schema, payload)


@pytest.mark.parametrize(
    ("suffix", "schema"), [("request", "operation-request"), ("result", "operation-result")]
)
def test_cutout_fixture(suffix: str, schema: str) -> None:
    """#95: the cut-out fixture pair conforms to the existing app contract."""
    path = CONTRACTS / "fixtures" / "generate_visual_draft" / f"cutout.{suffix}.json"
    _validate_fixture(schema, json.loads(path.read_bytes()))


def _validate_fixture(schema: str, payload: dict[str, object]) -> None:
    if schema == "operation-request":
        parse_content_request(payload)
        return
    validate_shared(schema, payload)
    if schema == "operation-result":
        validate_shared(
            operation_schema(str(payload["operation_type"]), "output"), payload["output"]
        )
