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
_PRIVATE = "Internal bonuses depend on quarterly margins."


@pytest.mark.parametrize(
    ("case", "script", "expected_facts", "expected_passages"),
    [
        ("valid-mixed-selection", [_GOOD], (_FACT,), (_PASSAGE,)),
        ("canonical-pillar-id", [_GOOD], (_FACT,), (_PASSAGE,)),  # #178
        ("withheld-brief", [_GOOD], (_FACT,), (_PASSAGE,)),
        ("pinned-not-retrieved", [selection(pick("F-013")), _GOOD], (_FACT,), (_PASSAGE,)),
        (
            "duplicate-passage",
            [selection(pick("F-002", "proof"), pick("passage_elcode_01"), pick(_PHOTO, "visual"))],
            (_FACT,),
            ("passage_elcode_01",),
        ),
        ("hidden-id-in-prose", [_UNKNOWN, _GOOD], (_FACT,), (_PASSAGE,)),
        ("rendered-id-collision", [_GOOD], (_FACT,), (_PASSAGE + "\u0001",)),
        (
            "consent-not-recorded",
            [selection(pick("asset_elcode_photo_08_d16", "visual")), _GOOD],
            (_FACT,),
            (_PASSAGE,),
        ),
        (
            "seven-then-five",
            [selection(*_FIVE, pick("F-009"), pick("F-008")), selection(*_FIVE)],
            (_FACT, "fact_elcode_001"),
            (_PASSAGE, "passage_elcode_04"),
        ),
        ("unknown-id", [_UNKNOWN, _GOOD], (_FACT,), (_PASSAGE,)),
        ("role", [selection(pick("F-002", "visual")), _GOOD], (_FACT,), (_PASSAGE,)),
        (
            "minors-possible-even-with-consent",
            [selection(pick("asset_elcode_photo_08_d15", "visual")), _GOOD],
            (_FACT,),
            (_PASSAGE,),
        ),
        ("duplicate", [selection(*_THREE, rejected="F-002"), _GOOD], (_FACT,), (_PASSAGE,)),
        ("empty-with-gap", [_EMPTY], (), ()),
        ("invalid-twice", [_UNKNOWN, _UNKNOWN], None, ()),
    ],
)
def test_select_evidence(
    case: str,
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
    candidates = snapshot["retrieval_candidates"] = fixture["retrieval_candidates"]
    passages = candidates["passages"]
    if case == "withheld-brief":
        snapshot["fact_ledger"].append(
            {
                **snapshot["fact_ledger"][0],
                "fact_id": "fact_private",
                "statement": _PRIVATE,
                "public_use": "no",
            }
        )
        fixture["brief"] = _PRIVATE
    elif case == "pinned-not-retrieved":
        fact = next(f for f in snapshot["fact_ledger"] if f["fact_id"] == "fact_elcode_013")
        fact["linked_fields"].append("p.constraints.legal.disclaimers")
        candidates["facts"] = [f for f in candidates["facts"] if f["fact_id"] != fact["fact_id"]]
    elif case == "duplicate-passage":
        passages.insert(1, dict(passages[0]))  # must not displace the fifth distinct passage
    elif case == "hidden-id-in-prose":
        passages[0]["text"] += " See passage_elcode_18."
    elif case == "rendered-id-collision":
        passages[0]["passage_id"] += "\u0001"
        passages[5]["passage_id"] = _PASSAGE
    elif case == "consent-not-recorded":
        candidates["photos"][1]["people_consent"] = "not_applicable"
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
    if case == "canonical-pillar-id":
        snapshot["fields"]["s7.pillars"][0]["id"] = brief["pillar_id"] = "M901"
    model = FakeLLM({"caption.evidence_selector": [Reply.json(value) for value in script]})
    invocation = select_evidence(
        brief,
        snapshot,
        platform="linkedin",
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if expected_facts is None:
        with pytest.raises(StructuredOutputError) as error:
            asyncio.run(invocation)
        assert error.value.attempts == 2
        return
    result = asyncio.run(invocation)
    message = model.calls[0].messages[1].content
    if case == "withheld-brief":
        assert _PRIVATE not in message
        assert "<brief>\n<untrusted_note>" in message
    elif case == "canonical-pillar-id":
        assert "Pillar M901:" in message
    elif case == "pinned-not-retrieved":
        assert "F-013 [offer]" in message
    elif case == "hidden-id-in-prose":
        assert "See passage_elcode_18." in message
    assert result.attempts == len(script)
    assert result.fact_ids == expected_facts
    assert result.passage_ids == expected_passages
    assert result.asset_ids == ((_PHOTO,) if expected_facts else ())
    expected = (
        [pick(_FACT, "proof"), pick(expected_passages[0]), pick(_PHOTO, "visual")]
        if expected_facts
        else []
    )
    if len(expected_facts) == 2:
        expected.extend([pick("fact_elcode_001"), pick("passage_elcode_04")])
    assert result.selection == selection(
        *expected, rejected="fact_elcode_005", gap=None if expected else "No relevant material."
    )
    Draft202012Validator({"$ref": _REF}, registry=contract_registry()).validate(result.selection)
