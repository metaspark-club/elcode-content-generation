"""#92 paired calculation and combined caption validation through model ports."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from content_gen.adapters.fakes import FakeLLM, HashEmbedder, Reply
from content_gen.evals.compare import Budget
from content_gen.evals.copywriter import _Models, compare_copywriters, run_copywriter
from content_gen.evals.sets import ROOT, EvalCase, load_set
from content_gen.ports.model import ChatMessage, ModelCall, ModelPort, ModelResponse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping
from content_gen.wiring import load_default_prompts
from tests.e2e.caption_scripts import CLEAN, caption_script


@pytest.fixture(scope="module")
def bloom_case() -> EvalCase:
    return next(
        case for case in load_set("multi_brand").cases if case.id == "brand-bloom-weekday-toast"
    )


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
        if call.prompt_ref.startswith("caption.copywriter@"):
            return replace(
                response,
                usage=replace(response.usage, prompt_tokens=0, prompt_tokens_reported=False),
            )
        if call.prompt_ref == "caption.copywriter.angle@1.0.0":
            self.started += 1
            if self.started == 3:
                self.all_started.set()
            async with asyncio.timeout(3):
                await self.all_started.wait()
        return response


@pytest.mark.parametrize("duplicate_opening", [False, True])
def test_copywriter_paired_arms(duplicate_opening: bool, bloom_case: EvalCase) -> None:
    """Share inputs and scoring while enforcing cross-angle checks on the split replies."""
    snapshot = mapping(mapping(bloom_case.payload()["input"])["snapshot"])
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
            [bloom_case],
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
    calls = report["call_records"][row["trace_id"]]
    assert [call["agent"] for call in calls[:3]] == ["C0", "C1", "C2"]
    c3_calls = [call for call in calls if call["agent"] == "C3"]
    assert [call["node"] for call in c3_calls] == ["one_call:C3"] + ["three_calls:C3"] * 3
    assert c3_calls[0]["input_tokens"] is None
    assert c3_calls[0]["cost_egp"] is None
    assert all("messages" not in call and "content" not in call for call in calls)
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
        assert metrics["metrics"]["prompt_tokens"]["one_call"]["n"] == 0
        assert metrics["metrics"]["prompt_tokens"]["three_minus_one"]["n"] == 0
        assert metrics["metrics"]["completion_tokens"]["three_minus_one"]["n"] == 1
        caps = metrics["initial_output_caps"]
        assert caps["three_calls"]["max_tokens_total"] == 3 * caps["one_call"]["max_tokens_total"]


def test_copywriter_reports_structured_failure_attempts(bloom_case: EvalCase) -> None:
    """#91: retain first-draft C4 codes and safe details from each C5 attempt."""
    payload = json.loads(json.dumps(bloom_case.payload()))
    snapshot = payload["input"]["snapshot"]
    del snapshot["fields"]["s5.tone.dials"]
    case = bloom_case.model_copy(update={"request": payload})
    script = caption_script(snapshot, rounds=(replace(CLEAN, overlong=True),))
    draft = script.pop("caption.copywriter")[0]
    draft_data = json.loads(draft.content)
    last = draft_data["candidates"][2]
    last["caption"] = last["caption"].replace("\n\n", "\n\nPrivate draft text \U0001f642. ", 1)
    last["char_count"] = len(last["caption"])
    draft = Reply.json(draft_data)
    script.pop("caption.claim_auditor")
    clean_voice = script["caption.voice_critic"][0]
    no_target = json.loads(clean_voice.content)
    no_target["scores"][0]["dimensions"]["tone_dials"]["off_by"] = {"humor": "+10"}
    missing_dimension = json.loads(clean_voice.content)
    del missing_dimension["scores"][0]["dimensions"]["originality_vs_recent"]
    missing_dimension["scores"][0]["fix"] = ["Private draft text"]
    script["caption.voice_critic"] = [
        Reply.json(no_target),
        Reply.json(missing_dimension),
        clean_voice,
    ]
    candidate = FakeLLM(
        {
            "caption.copywriter": [draft],
            "caption.copywriter.angle": [
                Reply.json({"candidates": [variant], "warnings": [], "needs_input": []})
                for variant in json.loads(draft.content)["candidates"]
            ],
        }
    )
    registry = ModelRegistry.from_toml(Path("config/models.example.toml"))
    raw_report = asyncio.run(
        compare_copywriters(
            [case],
            {"demo": _Models(candidate, registry)},
            _Models(FakeLLM(script), registry),
            load_default_prompts(),
            HashEmbedder(),
        )
    )
    serialized = json.dumps(raw_report)
    report = json.loads(serialized)
    case_row = report["cases"][0]
    row = case_row["one_call"]
    assert row["failure"] == "C5/StructuredOutputError"
    assert row["failure_detail"] == [
        "semantic:tone_dial_without_target@$.scores[0].dimensions.tone_dials.off_by.humor",
        "schema:required@$.scores[0].dimensions.originality_vs_recent",
    ]
    assert "Private draft text" not in serialized
    for arm in ("one_call", "three_calls"):
        assert case_row[arm]["first_pass_issues"] == [
            {"angle": "A1", "hard": [], "soft": ["hashtags"]},
            {"angle": "A2", "hard": [], "soft": ["hashtags"]},
            {"angle": "A3", "hard": ["length"], "soft": ["hashtags", "emoji"]},
        ]
    assert report["results"]["demo"]["first_pass_issue_counts"] == {
        "one_call": {"length": 1},
        "three_calls": {"length": 1},
    }


@dataclass(frozen=True)
class _BudgetedFake:
    inner: ModelPort
    budget: Budget

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        self.budget.reserve()
        self.budget.settle(0)
        return await self.inner.chat(call, messages, json_schema)


def test_budget_stop_retains_completed_arm(bloom_case: EvalCase) -> None:
    """A denied request preserves measured results and stops the remaining experiment."""
    snapshot = mapping(mapping(bloom_case.payload()["input"])["snapshot"])
    script = caption_script(snapshot)
    candidate = FakeLLM({"caption.copywriter": script.pop("caption.copywriter")})
    script.pop("caption.claim_auditor")
    baseline = FakeLLM(script)
    registry = ModelRegistry.from_toml(Path("config/models.example.toml"))
    budget = Budget(max_requests=5, max_cost=1)
    models = _Models(_BudgetedFake(candidate, budget), registry)
    report = json.loads(
        json.dumps(
            asyncio.run(
                compare_copywriters(
                    [bloom_case, bloom_case],
                    {"demo": models, "later": models},
                    _Models(_BudgetedFake(baseline, budget), registry),
                    load_default_prompts(),
                    HashEmbedder(),
                    budget=budget,
                )
            )
        )
    )
    baseline.assert_exhausted()
    candidate.assert_exhausted()
    assert report["cases_requested"] == 2
    assert report["cases_started"] == 1
    assert len(report["cases"]) == 1
    assert "three_calls" not in report["cases"][0]
    assert report["interrupted"] == {
        "case": bloom_case.id,
        "arm": "three_calls",
        "model": "demo",
        "stage": "arm",
        "started": True,
        "reason": "max_requests",
    }
    for result in report["results"].values():
        assert result["pairs_with_both_arms"] == 0
        assert result["metrics"]["fresh_c3_ms"]["three_minus_one"]["n"] == 0


@pytest.mark.parametrize(
    ("attested", "runs_dir", "error"),
    [
        (False, None, "attest --approved-external-data"),
        (True, None, "explicit private --runs-dir"),
        (True, ROOT / "src", "under evals/private or outside Git"),
    ],
)
def test_external_storage_guard(
    tmp_path: Path, attested: bool, runs_dir: Path | None, error: str
) -> None:
    """Reject external inputs before opening the source, the cache, or the provider."""
    budget = Budget(max_requests=1, max_cost=1)
    with pytest.raises(ValueError, match=error):
        run_copywriter(
            str(tmp_path / "missing.jsonl"),
            case_ids=[],
            model_names=["Qwen3.8-27B-FP8"],
            matrix_path=Path("evals/matrix.sovereign.toml"),
            env={},
            budget=budget,
            cache_dir=tmp_path,
            approved_external_data=attested,
            started_at=datetime.now(UTC),
            runs_dir=runs_dir,
        )
    assert budget.requests == 0
