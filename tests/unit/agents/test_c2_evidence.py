"""C2 reranks only the supplied candidates (doc 12 C2 / decision #24)."""

import asyncio
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.agents.c2_evidence import select_evidence
from content_gen.contracts.boundary import contract_registry
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, PromptRegistry
from content_gen.prompts.structured import StructuredOutputError

_ROOT = Path(__file__).resolve().parents[3]
_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_captions.result.schema.json#/$defs/evidence_selection"
)
_PASSAGE = "passage_elcode_02"
_PHOTO = "asset_elcode_photo_08"
_FACT = "fact_elcode_002"


def pick(item_id: str, role: str = "detail") -> dict[str, str]:
    return {"id": item_id, "role": role, "reason": "Adds context."}


def selection(
    *items: dict[str, str], rejected: str = "F-005", gap: str | None = None
) -> dict[str, object]:
    return {
        "selected": list(items),
        "rejected": [{"id": rejected, "reason": "Tangential."}],
        "gap": gap,
    }


_THREE = (pick("F-002", "proof"), pick(_PASSAGE), pick(_PHOTO, "visual"))
_FIVE = (*_THREE, pick("F-001"), pick("passage_elcode_04"))
_GOOD = selection(*_THREE)
_UNKNOWN = selection(pick("passage_elcode_18"))  # supplied but beyond the displayed five
_EMPTY = selection(gap="No relevant material.")


@pytest.mark.parametrize(
    ("script", "expected_facts", "expected_passages"),
    [
        pytest.param([_GOOD], (_FACT,), (_PASSAGE,), id="valid-mixed-selection"),
        pytest.param(
            [selection(*_FIVE, pick("F-009"), pick("F-008")), selection(*_FIVE)],
            (_FACT, "fact_elcode_001"),
            (_PASSAGE, "passage_elcode_04"),
            id="seven-then-five",
        ),
        pytest.param([_UNKNOWN, _GOOD], (_FACT,), (_PASSAGE,), id="unknown-id"),
        pytest.param([selection(pick("F-002", "visual")), _GOOD], (_FACT,), (_PASSAGE,), id="role"),
        pytest.param(
            [selection(pick("asset_elcode_photo_08_d15", "visual")), _GOOD],
            (_FACT,),
            (_PASSAGE,),
            id="minors-possible-even-with-consent",
        ),
        pytest.param(
            [selection(*_THREE, rejected="F-002"), _GOOD],
            (_FACT,),
            (_PASSAGE,),
            id="duplicate",
        ),
        pytest.param([_EMPTY], (), (), id="empty-with-gap"),
        pytest.param([_UNKNOWN, _UNKNOWN], None, (), id="invalid-twice"),
    ],
)
def test_select_evidence(
    script: list[dict[str, object]],
    expected_facts: tuple[str, ...] | None,
    expected_passages: tuple[str, ...],
) -> None:
    """Doc 12 C2 / decision #24: trim displayed candidates safely, with one repair."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    fixture = json.loads(
        (_ROOT / "tests/fixtures/retrieval/elcode_full/modular_software.json").read_bytes()
    )
    snapshot["retrieval_candidates"] = fixture["retrieval_candidates"]
    brief = {
        "central_message": fixture["brief"],
        "pillar_id": "pillar_elcode_p1",
        "pillar_reason": "Introduces the network.",
        "segment_id": "seg_elcode_a",
        "objective_id": "awareness",
        "message_id": "modular",
        "cta_id": None,
        "angles": [
            {
                "id": f"A{i}",
                "name": name,
                "hook_style": "question",
                "emotional_lever": "curiosity",
                "approach": "Introduce the software.",
                "allowed_fact_ids": [_FACT],
                "must_avoid": [],
            }
            for i, name in enumerate(("Workflow", "Modularity", "Client needs"), 1)
        ],
        "avoid_repeating": [],
        "warnings": [],
        "needs_input": [],
    }
    invocation = select_evidence(
        brief,
        snapshot,
        platform="linkedin",
        model=FakeLLM({"caption.evidence_selector": [Reply.json(value) for value in script]}),
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if expected_facts is None:
        with pytest.raises(StructuredOutputError) as error:
            asyncio.run(invocation)
        assert error.value.attempts == 2
        return
    result = asyncio.run(invocation)
    assert result.attempts == len(script)
    assert result.fact_ids == expected_facts
    assert result.passage_ids == expected_passages
    assert result.asset_ids == ((_PHOTO,) if expected_facts else ())
    expected = (
        [pick(_FACT, "proof"), pick(_PASSAGE), pick(_PHOTO, "visual")] if expected_facts else []
    )
    if len(expected_facts) == 2:
        expected.extend([pick("fact_elcode_001"), pick("passage_elcode_04")])
    assert result.selection == selection(
        *expected, rejected="fact_elcode_005", gap=None if expected else "No relevant material."
    )
    Draft202012Validator({"$ref": _REF}, registry=contract_registry()).validate(result.selection)
