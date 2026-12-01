"""#92 paired calculation and combined caption validation through model ports."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from content_gen.adapters.fakes import FakeLLM, HashEmbedder, Reply
from content_gen.evals.copywriter import _Models, compare_copywriters
from content_gen.evals.sets import load_set
from content_gen.ports.model import ChatMessage, ModelCall, ModelResponse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping
from content_gen.wiring import load_default_prompts
from tests.e2e.caption_scripts import CLEAN, caption_script


class _ConcurrentAngles(FakeLLM):
    def __init__(self, replies: dict[str, list[Reply]]) -> None:
        super().__init__(replies)
        self.started = 0
        self.all_started = asyncio.Event()

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        response = await super().chat(call, messages, json_schema)
        if call.prompt_ref == "caption.copywriter.angle@1.0.0":
            self.started += 1
            if self.started == 3:
                self.all_started.set()
            async with asyncio.timeout(3):
                await self.all_started.wait()
        return response


@pytest.mark.parametrize("duplicate_opening", [False, True])
def test_copywriter_paired_arms(duplicate_opening: bool) -> None:
    """Share inputs and scoring while enforcing cross-angle checks on the split replies."""
    case = next(
        case for case in load_set("multi_brand").cases if case.id == "brand-bloom-weekday-toast"
    )
    snapshot = mapping(mapping(case.payload()["input"])["snapshot"])
    script = caption_script(snapshot, rounds=(CLEAN,) if duplicate_opening else (CLEAN, CLEAN))
    draft = script.pop("caption.copywriter")[0]
    variants = json.loads(draft.content)["candidates"]
    if duplicate_opening:
        variants[1].update(hook=variants[0]["hook"], caption=variants[0]["caption"])
    baseline = FakeLLM(
        {key: replies for key, replies in script.items() if key != "caption.claim_auditor"}
    )
    candidate = _ConcurrentAngles(
        {
            "caption.copywriter": [draft],
            "caption.copywriter.angle": [
                Reply.json({"candidates": [variant], "warnings": [], "needs_input": []})
                for variant in variants
            ],
        }
    )
    registry = ModelRegistry.from_toml(Path("config/models.example.toml"))
    raw_report = asyncio.run(
        compare_copywriters(
            [case],
            {"demo": _Models(candidate, registry)},
            _Models(baseline, registry),
            load_default_prompts(),
            HashEmbedder(),
        )
    )
    baseline.assert_exhausted()
    candidate.assert_exhausted()
    assert [call.call.agent for call in baseline.calls[:3]] == ["C0", "C1", "C2"]
    control, *angles = candidate.calls
    context = control.messages[-1].content.split("</selected_evidence>")[0]
    for angle in angles:
        assert angle.messages[-1].content.startswith(context)
    assert all(
        any(f"Write only angle A{i}." in angle.messages[-1].content for angle in angles)
        for i in range(1, 4)
    )
    report = json.loads(json.dumps(raw_report))
    row = report["cases"][0]
    assert row["one_call"]["c3_attempts"] == 1
    assert row["three_calls"]["c3_attempts"] == 3
    metrics = report["results"]["demo"]
    assert metrics["pairs_complete"] == int(not duplicate_opening)
    if duplicate_opening:
        assert row["three_calls"]["failure"] == "C3/ValueError"
        assert metrics["metrics"]["diversity"]["three_minus_one"] == {"n": 0, "mean": None}
    else:
        one, three = row["one_call"], row["three_calls"]
        assert len(one["pairwise_distances"]) == len(three["pairwise_distances"]) == 3
        assert one["voice_n"] == three["voice_n"] == 3
        for metric in ("diversity", "voice", "first_pass_lint"):
            assert metrics["metrics"][metric]["three_minus_one"] == {"n": 1, "mean": 0.0}
