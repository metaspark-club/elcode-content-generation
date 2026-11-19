"""Doc 12 C5 / #62: validate grounded scores and apply the voice decision rule."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest

from content_gen.adapters.fakes.llm import FakeLLM, Reply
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
        "wrong_quote",
        "absent_dial",
        "banned",
        "rank",
        "rounds",
        "invalid_twice",
    ],
)
def test_critique_voice(case: str) -> None:
    """Doc 12 C5 / #62: code owns repair, passing, revision lines and fallback selection."""
    fixtures = Path("contracts/fixtures")
    snapshot = json.loads((fixtures / "context_snapshot/elcode_full.json").read_bytes())
    output = json.loads((fixtures / "generate_captions/happy_path.result.json").read_bytes())[
        "output"
    ]
    brief = output["brief"]
    brief.update(segment_id="seg_elcode_a", pillar_id="pillar_elcode_p3")
    candidates = output["candidates"]
    if case == "banned":
        candidates[0]["caption"] += " Unmatched synergy."
    captions = CaptionSet.from_dict({"candidates": candidates, "warnings": [], "needs_input": []})
    scores = output["scores"]
    scores[1].update(overall=65, fix=["Shorten the opening."])
    scores[2].update(overall=90, hard_fail=["wrong point of view"], fix=["Use we, not I."])
    first = deepcopy(scores)
    if case == "missing_dimension":
        del first[0]["dimensions"]["specificity"]
    elif case == "wrong_quote":
        first[0]["dimensions"]["hook_strength"]["evidence"] = candidates[1]["hook"]
    elif case == "absent_dial":
        del snapshot["fields"]["s5.tone.dials"]["humor"]
        for score in scores:
            score["dimensions"]["tone_dials"]["off_by"] = {}
    elif case == "invalid_twice":
        first[1] = deepcopy(first[0])
    prompts = PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, DEFAULT_LOCK_PATH)
    models = ModelRegistry.from_toml(Path("config/models.example.toml"))

    def run(*answers: object) -> C5Result:
        return asyncio.run(
            critique_voice(
                captions,
                brief,
                snapshot,
                platform="instagram",
                model=FakeLLM(
                    {"caption.voice_critic": [Reply.json({"scores": answer}) for answer in answers]}
                ),
                prompts=prompts,
                models=models,
            )
        )

    if case == "invalid_twice":
        with pytest.raises(StructuredOutputError, match="after 2 attempts"):
            run(first, first)
    elif case in ("missing_dimension", "wrong_quote", "absent_dial"):
        assert run(first, scores).attempts == 2
    elif case == "rounds":
        scores[0]["overall"] = 69
        better = run(scores)
        scores[1]["overall"] = 30
        scores[2]["overall"] = 95
        worse = run(scores)
        assert best_effort([better, worse]) == (better, ["voice confidence: low"])
    elif case == "rank":
        ranked = [VoiceScore.from_dict(score) for score in run(scores).scores]
        assert [(s.candidate, s.overall) for s in ranked] == [("A1", 82), ("A2", 65), ("A3", 90)]
    elif case == "banned":
        result = run(scores)
        assert result.scores[0]["hard_fail"] == ["banned item: unmatched synergy"]
        assert not result.passed["A1"]
    else:
        result = run(scores)
        assert result.passed == {"A1": True, "A2": False, "A3": False}
        assert result.revision_lines == {
            "A2": ["A2: Shorten the opening."],
            "A3": ["A3: Use we, not I."],
        }
