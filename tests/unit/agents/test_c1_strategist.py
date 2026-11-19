"""Doc 12 C1 / #58: one-post plans, rotation and the single repair budget."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters.fakes.llm import FakeLLM, Reply
from content_gen.agents.c1_strategist import plan_post, rotation_ranking
from content_gen.contracts.boundary import contract_registry
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import (
    DEFAULT_LIBRARY_DIR,
    DEFAULT_LOCK_PATH,
    DEFAULT_SCHEMAS_DIR,
    PromptRegistry,
)
from content_gen.prompts.structured import StructuredOutputError

P1, P2, P3, P4, P5 = (f"pillar_elcode_p{i}" for i in range(1, 6))


@pytest.mark.parametrize(
    ("case", "attempts"),
    [
        ("valid", 1),
        ("repeated_pair", 2),
        ("repeated_pair_twice", 2),
        ("unknown_fact", 2),
        ("fixed_pillar", 2),
        ("forbidden_style", 2),
        ("rotation_warning", 1),
        ("ranking", 0),
        ("no_cta", 1),
    ],
)
def test_plan_post(case: str, attempts: int) -> None:
    """Doc 12 C1 / #58: return a valid mapped plan or reject it after one repair."""
    snapshot: dict[str, object] = json.loads(
        Path("contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    if case == "ranking":
        snapshot["recent_posts"] = [{"pillar_id": p} for p in (P1, P1, P4, P5)]
        assert rotation_ranking(snapshot) == [P3, P2, P4, P5, P1]
        return
    intent: dict[str, object] = {
        "platform": "linkedin",
        "format": "post",
        "language": "en",
        "unsupported_language_detected": False,
        "segment_id": "seg_elcode_a",
        "pillar_id": None if case == "rotation_warning" else P1,
        "campaign_id": None,
        "objective_id": "obj_elcode_o1",
        "cta_id": None if case == "no_cta" else "cta_elcode_cta1",
        "topic": "Build tools around people",
        "explicit_facts_mentioned": [],
        "constraints_in_request": [],
        "tone_overrides": [],
        "requested_claims": [],
        "ambiguities": [],
        "clarifying_question": None,
        "assumptions": [],
    }
    angles: list[dict[str, object]] = [
        {
            "id": f"A{i}",
            "name": lever,
            "hook_style": style,
            "emotional_lever": lever,
            "approach": "Start with the problem.",
            "allowed_fact_ids": ["F-002"],
            "must_avoid": [],
        }
        for i, (style, lever) in enumerate(
            [("question", "relief"), ("question", "curiosity"), ("story", "curiosity")], 1
        )
    ]
    good = {
        "pillar_id": P2 if case == "rotation_warning" else P1,
        "pillar_reason": "Topic fit.",
        "segment_id": "seg_elcode_a",
        "objective_id": "obj_elcode_o1",
        "message_id": "M2",
        "cta_id": None if case == "no_cta" else "CTA1",
        "central_message": "Tools should fit.",
        "angles": angles,
        "avoid_repeating": [],
        "warnings": [],
        "needs_input": [],
    }
    first = deepcopy(good)
    angle = cast(list[dict[str, object]], first["angles"])[1]
    if case.startswith("repeated_pair"):
        angle["emotional_lever"] = "relief"
    elif case == "unknown_fact":
        angle["allowed_fact_ids"] = ["F-099"]
    elif case == "fixed_pillar":
        first["pillar_id"] = P2
    elif case == "forbidden_style":
        angle["hook_style"] = "bold_claim"
    replies = [Reply.json(first)]
    if attempts == 2:
        replies.append(Reply.json(first if case == "repeated_pair_twice" else good))
    plan = plan_post(
        intent,
        snapshot,
        model=FakeLLM({"caption.strategist": replies}),
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, DEFAULT_LOCK_PATH),
        models=ModelRegistry.from_toml(Path("config/models.example.toml")),
        selection_fact_ids=["fact_elcode_002"],
    )
    if case == "repeated_pair_twice":
        with pytest.raises(StructuredOutputError, match="after 2 attempts"):
            asyncio.run(plan)
        return
    result = asyncio.run(plan)
    assert result.attempts == attempts
    assert result.status == "ready"
    assert result.brief["pillar_id"] == good["pillar_id"]
    assert result.brief["message_id"] == "msg_elcode_m2"
    assert result.brief["cta_id"] == intent["cta_id"]
    if case == "valid":
        assert result.aliases_used == {
            "M2": "msg_elcode_m2",
            "CTA1": "cta_elcode_cta1",
            "F-002": "fact_elcode_002",
        }
    assert all(
        a["allowed_fact_ids"] == ["fact_elcode_002"]
        for a in cast(list[dict[str, object]], result.brief["angles"])
    )
    assert result.warnings == (
        [f"pillar {P2} chosen over under-used {P1}"] if case == "rotation_warning" else []
    )
    Draft202012Validator(
        {
            "$ref": "https://elcode.dev/contracts/content/0.1.0/operations/"
            "generate_captions.result.schema.json#/$defs/brief"
        },
        registry=contract_registry(),
    ).validate(result.brief)
