"""Doc 12 C5 / #62: validate grounded scores and apply the voice decision rule."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters.fakes.llm import FakeLLM, Reply
from content_gen.agents.c5_checks import model_score_schema
from content_gen.agents.c5_voice import C5Result, best_effort, critique_voice
from content_gen.agents.c7_rank import VoiceScore
from content_gen.agents.caption_types import CaptionSet
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import (
    DEFAULT_LIBRARY_DIR,
    DEFAULT_LOCK_PATH,
    DEFAULT_SCHEMAS_DIR,
    PromptRegistry,
)
from content_gen.prompts.structured import StructuredOutputError


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "missing_dimension",
        "null_dial",
        "foreign_evidence_id",
        "unknown_evidence_id",
        "absent_dial",
        "no_dials_repair",
        "no_dials_valid",
        "banned",
        "banned_lookalike",
        "instagram_501",
        "linkedin_599",
        "clean_70",
        "sparse",
        "rank",
        "rounds",
        "passing_round",
        "invalid_twice",
    ],
)
def test_critique_voice(case: str) -> None:
    """Doc 12 C5 / #62 and #91: apply voice gates and repair sparse scores or bad IDs."""
    fixtures = Path("contracts/fixtures")
    brand = "elcode_sparse" if case == "sparse" else "elcode_full"
    snapshot = json.loads((fixtures / f"context_snapshot/{brand}.json").read_bytes())
    output = json.loads((fixtures / "generate_captions/happy_path.result.json").read_bytes())[
        "output"
    ]
    brief = output["brief"]
    brief.update(segment_id="seg_elcode_a", pillar_id="pillar_elcode_p3")
    candidates = output["candidates"]
    platform = "linkedin" if case == "linkedin_599" else "instagram"
    if case == "valid":
        candidates[0]["caption"] = candidates[0]["caption"].replace(
            "Need different", "Need  different"
        )
    elif case in ("banned", "banned_lookalike"):
        candidates[0]["caption"] += (
            " Unmatched synergy." if case == "banned" else " Unmatched\u2011synergy."
        )
    elif case in ("instagram_501", "linkedin_599"):
        candidates[0]["caption"] = candidates[0]["caption"].ljust(
            501 if case == "instagram_501" else 599, "!"
        )
    captions = CaptionSet.from_dict({"candidates": candidates, "warnings": [], "needs_input": []})
    scores = output["scores"]
    for score in scores:
        for dimension in score["dimensions"].values():
            del dimension["evidence"]
            dimension["evidence_id"] = f"{score['candidate']}-E1"
    if case == "valid":
        scores[0]["dimensions"]["cta_fit"]["evidence_id"] = "A1-E2"
    scores[1].update(overall=65, fix=["Shorten the opening."])
    scores[2].update(overall=90, hard_fail=["wrong point of view"], fix=["Use we, not I."])
    first = deepcopy(scores)
    if case == "missing_dimension":
        del first[0]["dimensions"]["tone_dials"]
    elif case == "null_dial":
        first[0]["dimensions"]["tone_dials"]["off_by"]["humor"] = None
    elif case in ("foreign_evidence_id", "unknown_evidence_id"):
        first[0]["dimensions"]["hook_strength"]["evidence_id"] = (
            "A2-E1" if case == "foreign_evidence_id" else "A1-E999"
        )
    elif case == "absent_dial":
        del snapshot["fields"]["s5.tone.dials"]["humor"]
        for score in scores:
            score["dimensions"]["tone_dials"]["off_by"] = {}
    elif case in ("no_dials_repair", "no_dials_valid"):
        del snapshot["fields"]["s5.tone.dials"]
        snapshot["fields"].pop("s5.tone.extra_dials", None)
        snapshot["recent_posts"] = []
        for score in scores:
            score["dimensions"]["tone_dials"]["off_by"] = {}
        first = deepcopy(scores)
        first[0]["dimensions"]["tone_dials"]["off_by"] = {"humor": "+10"}
    elif case == "invalid_twice":
        first[1] = deepcopy(first[0])
    prompts = PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, DEFAULT_LOCK_PATH)
    models = ModelRegistry.from_toml(Path("config/models.example.toml"))
    invocations: list[FakeLLM] = []

    def run(*answers: object) -> C5Result:
        model = FakeLLM(
            {"caption.voice_critic": [Reply.json({"scores": answer}) for answer in answers]}
        )
        invocations.append(model)
        return asyncio.run(
            critique_voice(
                captions,
                brief,
                snapshot,
                platform=platform,
                model=model,
                prompts=prompts,
                models=models,
            )
        )

    if case in ("invalid_twice", "unknown_evidence_id"):
        with pytest.raises(StructuredOutputError, match="after 2 attempts"):
            run(first, first)
        if case == "unknown_evidence_id":
            repair = invocations[0].calls[1].messages[-1].content
            assert "A1 hook_strength: evidence_id 'A1-E999' is invalid." in repair
            assert "Valid IDs: A1-E1 to A1-E2." in repair
    elif case == "null_dial":
        # Live C5 regression: guided decoding used to permit what the contract rejects.
        validator = Draft202012Validator(model_score_schema())
        assert not validator.is_valid({"scores": first})
        assert validator.is_valid({"scores": scores})
        assert run(first, scores).attempts == 2
    elif case in ("missing_dimension", "foreign_evidence_id", "absent_dial", "no_dials_repair"):
        assert run(first, scores).attempts == 2
        repair = invocations[0].calls[1].messages[-1].content
        if case == "foreign_evidence_id":
            assert "A1 hook_strength: evidence_id 'A2-E1' is invalid." in repair
            assert "Valid IDs: A1-E1 to A1-E2." in repair
        elif case == "missing_dimension":
            assert "$.scores[0].dimensions: missing required property 'tone_dials'" in repair
        else:
            assert "A1: off_by has no target for humor." in repair
            allowed = "enthusiasm, formality, respect" if case == "absent_dial" else "none: use {}"
            assert f"Allowed dial keys: {allowed}." in repair
    elif case == "no_dials_valid":
        result = run(scores)
        assert result.attempts == 1
        assert result.passed["A1"]
        prompt = invocations[0].calls[0].messages[-1].content
        assert "no numeric targets for the four dials above, still score tone_dials" in prompt
        assert "set off_by to {}." in prompt
        assert "If there are no recent posts, still score originality_vs_recent" in prompt
    elif case in ("rounds", "passing_round"):
        scores[0]["overall"] = 69
        scores[1]["overall"] = 30
        scores[2]["overall"] = 95
        worse = run(scores)
        scores[0]["overall"] = 82 if case == "passing_round" else 69
        scores[1]["overall"] = 65
        scores[2]["overall"] = 90
        better = run(scores)
        assert best_effort([worse, better]) == (
            better,
            [] if case == "passing_round" else ["voice confidence: low"],
        )
    elif case == "rank":
        ranked = [VoiceScore.from_dict(score) for score in run(scores).scores]
        assert [(s.candidate, s.overall) for s in ranked] == [("A1", 82), ("A2", 65), ("A3", 90)]
    elif case in ("banned", "banned_lookalike"):
        result = run(scores)
        assert result.scores[0]["hard_fail"] == ["banned item: unmatched synergy"]
        assert not result.passed["A1"]
        assert result.revision_lines["A1"] == ['A1: remove banned phrase "unmatched synergy"']
    elif case in ("instagram_501", "linkedin_599"):
        result = run(scores)
        assert not result.passed["A1"]
        assert result.scores[0]["hard_fail"] == ["length outside range"]
        assert result.revision_lines["A1"] == [
            "A1: shorten to at most 500 characters"
            if case == "instagram_501"
            else "A1: expand to at least 600 characters"
        ]
    elif case == "clean_70":
        scores[0]["overall"] = 70
        assert run(scores).passed["A1"]
    elif case == "sparse":
        result = run(scores)
        assert result.passed["A1"]
        assert result.warnings == ("voice confidence: low (no voice anchors)",)
    else:
        result = run(scores)
        assert result.passed == {"A1": True, "A2": False, "A3": False}
        assert result.warnings == ()
        assert result.revision_lines == {
            "A2": ["A2: Shorten the opening."],
            "A3": ["A3: Use we, not I."],
        }
        if case == "valid":
            # #91: select distinct excerpts and return exact source text, including whitespace.
            first_score = result.scores[0]["dimensions"]
            assert isinstance(first_score, dict)
            hook = first_score["hook_strength"]
            cta = first_score["cta_fit"]
            assert (
                hook["evidence"] == "Need  different skills for the project?\n\n"
                "We assemble and coordinate a multidisciplinary"
            )
            assert cta["evidence"] == "team for you.\n\nTell us what you're trying to build."
            assert "evidence_id" not in hook
            messages = invocations[0].calls[0].messages
            actual = messages[-1].content.partition('<untrusted_document id="A1">')[2]
            excerpts = actual.partition("</untrusted_document>")[0].strip().splitlines()
            assert [line.split(": ", 1)[0] for line in excerpts] == ["A1-E1", "A1-E2"]
            assert "<original_formatting>" in messages[-1].content
