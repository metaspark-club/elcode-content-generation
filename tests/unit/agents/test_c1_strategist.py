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
        ("withheld_topic", 1),
        ("mentioned_not_selectable", 2),
        ("no_style_policy", 1),
        ("lever_newline", 2),
        ("fractional_tie", 0),
        ("fixed_campaign_wrong_pillar", 2),
        ("fixed_segment", 2),
        ("intent-cta-rendered-as-alias", 1),  # #178
        ("repair-names-cta-error", 2),  # #178
        ("canonical-strategy-ids", 1),  # #178
    ],
)
def test_plan_post(case: str, attempts: int) -> None:
    """Doc 12 C1 / #58: return a valid mapped plan or reject it after one repair."""
    snapshot: dict[str, object] = json.loads(
        Path("contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    fields = cast(dict[str, object], snapshot["fields"])
    if case == "fractional_tie":
        pillars = cast(list[dict[str, object]], fields["s7.pillars"])[:3]
        for pillar, weight in zip(pillars, (23.34, 33.34, 43.32), strict=True):
            pillar["weight"] = weight
        fields["s7.pillars"] = pillars
        snapshot["recent_posts"] = [{"pillar_id": p} for p in [P2] + [P3] * 9]
        assert rotation_ranking(snapshot) == [P1, P2, P3]
        return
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
        "campaign_id": "campaign_elcode_start_with_work"
        if case == "fixed_campaign_wrong_pillar"
        else None,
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
    good: dict[str, object] = {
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
    if case == "fixed_campaign_wrong_pillar":
        good["campaign_id"] = intent["campaign_id"]
    if case == "withheld_topic":
        fact = cast(list[dict[str, object]], snapshot["fact_ledger"])[2]
        fact["public_use"] = "no"
        intent["topic"] = fact["statement"]
    if case == "mentioned_not_selectable":
        messages = cast(list[dict[str, object]], fields["s4.key_messages"])
        messages[0]["message"] = "An alternative to M2."
        messages[1]["linked_proof"] = ["fact_elcode_005"]
        good["message_id"] = "M1"
    if case == "no_style_policy":
        fields.pop("s5.hooks.styles")
        angles[0]["hook_style"] = "bold_claim"
    first = deepcopy(good)
    angle = cast(list[dict[str, object]], first["angles"])[1]
    if case.startswith("repeated_pair"):
        angle["emotional_lever"] = "relief"
    elif case == "unknown_fact":
        angle["allowed_fact_ids"] = ["F-099"]
    elif case == "lever_newline":
        angle["emotional_lever"] = "relief\n"
    elif case == "mentioned_not_selectable":
        first["message_id"] = "M2"
    elif case == "fixed_segment":
        first["segment_id"] = "seg_elcode_b"
    elif case in ("fixed_pillar", "fixed_campaign_wrong_pillar"):
        first["pillar_id"] = P2
    elif case == "forbidden_style":
        angle["hook_style"] = "bold_claim"
    elif case == "repair-names-cta-error":
        first["cta_id"] = intent["cta_id"]
    replies = [Reply.json(first)]
    if attempts == 2:
        replies.append(Reply.json(first if case == "repeated_pair_twice" else good))
    model = FakeLLM({"caption.strategist": replies})
    plan = plan_post(
        intent,
        snapshot,
        model=model,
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
    assert result.brief["segment_id"] == intent["segment_id"]
    assert "campaign_id" not in result.brief
    assert result.brief["message_id"] == (
        "msg_elcode_m1" if case == "mentioned_not_selectable" else "msg_elcode_m2"
    )
    if case == "withheld_topic":
        assert all(str(intent["topic"]) not in m.content for c in model.calls for m in c.messages)
    if case in ("valid", "no_style_policy"):
        user = model.calls[0].messages[-1].content
        voice = user.partition("<voice>")[2].partition("</voice>")[0]
        if case == "no_style_policy":
            assert (
                "Hook styles: any of question, story, direct, contrarian, number, bold_claim"
                in voice
            )
        else:
            assert "Allowed hook styles: direct (proposed), question (proposed)" in voice
            assert "Avoid: bold_claim (proposed), number (proposed)" in voice
    assert result.brief["cta_id"] == intent["cta_id"]
    if case == "intent-cta-rendered-as-alias":
        user = model.calls[0].messages[-1].content
        rendered_intent = user.partition("<intent>")[2].partition("</intent>")[0]
        positioning = user.partition("<positioning>")[2].partition("</positioning>")[0]
        assert "CTA1 Bring us a problem." in positioning
        assert '"cta_id": "CTA1"' in rendered_intent
        assert str(intent["cta_id"]) not in rendered_intent
    elif case == "repair-names-cta-error":
        repair = model.calls[1].messages[-1].content
        assert "cta_id must be a rendered CTA alias" in repair
    elif case == "canonical-strategy-ids":
        user = model.calls[0].messages[-1].content
        assert f"Pillar {P1}:" in user
        assert "Segment seg_elcode_a," in user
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
