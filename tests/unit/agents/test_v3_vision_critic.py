"""Doc 12 V3 / #74: one validated judgement per seed, without sending rejected images."""

import asyncio
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters import fakes
from content_gen.adapters.fakes import FakeVisionLLM, Reply
from content_gen.adapters.fakes.image import FakeImageWorker, ImageKnobs
from content_gen.contracts.boundary import contract_registry
from content_gen.ports.image import GenerateImageRequest, ImageOutput
from content_gen.ports.model import ImageInput
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping
from content_gen.prompts.registry import DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, PromptRegistry
from tests.unit.agents.test_v1_art_director import PROMPT, T1, elcode_snapshot

_ROOT = Path(__file__).resolve().parents[3]
SCORE_SCHEMA = Draft202012Validator(
    {
        "$ref": "https://elcode.dev/contracts/content/0.1.0/operations/"
        "generate_visual_draft.result.schema.json#/$defs/v3_vision_score"
    },
    registry=contract_registry(),
)
_PALETTE = ("#D9D9D9", "#F26A1B")
_ART_DIRECTION = {
    "template_id": T1,
    "layout_intent": {
        "focal_point": {"x": 0.5, "y": 0.55},
        "subject_box": None,
        "text_regions": [
            {"slot": "headline", "bbox": {"x": 0.0741, "y": 0.1111, "w": 0.8519, "h": 0.1926}},
        ],
        "calm_regions": [
            {"bbox": {"x": 0.0741, "y": 0.0593, "w": 0.8519, "h": 0.363}},
            {"bbox": {"x": 0.0741, "y": 0.8519, "w": 0.8519, "h": 0.0889}},
        ],
        "logo_zone": "bottom_end",
    },
    "background": {
        "prompt": PROMPT,
        "palette": list(_PALETTE),
        "aspect": "4:5",
        "seeds": 2,
        "composition_note": "Folded paper in the open middle.",
    },
    "cutout": {"needed": False, "asset_id": None, "reason": "No cutout needed."},
    "scrim": {"needed": False, "colour": "#161616", "opacity": 0},
    "alt_text_draft": "Folded paper modules.",
    "rationale": "Plain space for the headline.",
    "warnings": [],
    "needs_input": [],
}


def score(
    overall: int, *, motif: bool = False, passed: bool = True, advice: str | None = None
) -> dict[str, object]:
    return {
        "checks": {
            "baked_text": {"found": False, "where": None},
            "calm_regions_clear": {"clear": True, "issues": []},
            "palette_adherence": 5,
            "mood_match": 4,
            "clutter": 0,
            "artifacts": {"found": False, "where": None},
            "forbidden_motif": {"found": motif, "which": "friendly robot" if motif else None},
            "subject_clash": {"found": False},
        },
        "overall": overall,
        "pass": passed,
        "retry_advice": advice,
    }


async def _outputs(worker: FakeImageWorker, case: str) -> tuple[ImageOutput, ...]:
    async def batch(key: str, seeds: tuple[int, int]) -> tuple[ImageOutput, ...]:
        request = GenerateImageRequest(key, PROMPT, seeds, _PALETTE, "png")
        return (await worker.job(await worker.generate(request))).outputs

    first = await batch("first", (101, 102))
    if case == "busy-prefilter":
        # Render B in its own clean job; knobs apply per request, not per seed.
        second = await batch("second", (103, 104))
        return first[0], second[0]
    return first if case in {"happy", "ocr-prefilter", "all-fail"} else first[:1]


@pytest.mark.parametrize(
    ("case", "replies"),
    [
        ("happy", [Reply.json(score(82)), Reply.json(score(77))]),
        ("ocr-prefilter", [Reply.json(score(77))]),
        ("busy-prefilter", [Reply.json(score(77))]),
        ("vlm-says-pass-but-motif", [Reply.json(score(88, motif=True))]),
        ("vlm-low-overall", [Reply.json(score(60))]),
        (
            "all-fail",
            [
                Reply.json(score(45, passed=False, advice="Use simpler textures.")),
                Reply.json(score(68, passed=False, advice="Keep the middle open.")),
            ],
        ),
        ("repair", [Reply.raw("nope"), Reply.json(score(82))]),
        ("exhausted", [Reply.raw("nope"), Reply.raw("still invalid")]),
        ("user-message", [Reply.json(score(82))]),
        ("unsupported-language", []),
    ],
    ids=lambda v: v if isinstance(v, str) else "script",
)
def test_critique_backgrounds(case: str, replies: list[Reply]) -> None:
    """Doc 12 V3 / #74: enforce prefilter, vision attachment, repair and selection at ports."""
    from content_gen.agents.v3_vision_critic import CritiqueInput, V3Error, critique_backgrounds

    worker = FakeImageWorker(
        knobs_by_request={"first": ImageKnobs(busy_region="top")}
        if case == "busy-prefilter"
        else {}
    )
    outputs = asyncio.run(_outputs(worker, case))
    first = outputs[0]
    ocr = fakes.FakeOcr({first.s3_key: "SALE 50%"} if case == "ocr-prefilter" else {})
    vision = FakeVisionLLM({"visual.vision_critic": replies})
    unsupported = case == "unsupported-language"
    if unsupported:
        worker.objects.clear()  # Any premature storage read would fail.
    invoke = critique_backgrounds(
        CritiqueInput(_ART_DIRECTION, outputs, "ar" if unsupported else "en"),
        elcode_snapshot(),
        vision=vision,
        ocr=ocr,
        store=worker,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if unsupported or case == "exhausted":
        with pytest.raises(V3Error) as exc:
            asyncio.run(invoke)
        vision.assert_exhausted()
        assert exc.value.code == ("unsupported_language" if unsupported else "output_invalid")
        if unsupported:
            assert not ocr.calls
            assert not vision.calls
        return

    result = asyncio.run(invoke)
    vision.assert_exhausted()
    assert [(v.seed, v.s3_key) for v in result.verdicts] == [(o.seed, o.s3_key) for o in outputs]
    for verdict in result.verdicts:
        SCORE_SCHEMA.validate(verdict.score)
    a = result.verdicts[0]
    checks = mapping(a.score["checks"])
    if case == "happy":
        assert result.best == a
        assert result.retry_advice is None
        assert [v.score["overall"] for v in result.verdicts] == [82, 77]
        assert all(v.judged_by == "vlm" and v.score["pass"] is True for v in result.verdicts)
        assert [c.images for c in vision.calls] == [
            (ImageInput(f"seed_{o.seed}", o.s3_key),) for o in outputs
        ]
    elif case in {"ocr-prefilter", "busy-prefilter"}:
        assert a.judged_by == "code"
        assert a.score["pass"] is False
        b = result.verdicts[1]
        assert b == result.best
        assert b.judged_by == "vlm"
        assert [c.images for c in vision.calls] == [(ImageInput(f"seed_{b.seed}", b.s3_key),)]
        if case == "ocr-prefilter":
            assert a.signals.ocr_chars_found == 7
            assert mapping(checks["baked_text"])["found"] is True
        else:
            calm = mapping(checks["calm_regions_clear"])
            assert calm["clear"] is False
            issues = calm["issues"]
            assert isinstance(issues, list)
            assert any("calm 1" in issue for issue in issues)
    elif case in {"vlm-says-pass-but-motif", "vlm-low-overall"}:
        assert a.judged_by == "vlm"
        assert a.score["pass"] is False
        assert result.best is None
        if case == "vlm-says-pass-but-motif":
            assert mapping(checks["forbidden_motif"])["found"] is True
            assert a.score["retry_advice"]
    elif case == "all-fail":
        assert result.best is None
        assert all(v.score["pass"] is False for v in result.verdicts)
        assert result.retry_advice == "Keep the middle open."
        assert len(result.retry_advice.split()) <= 40
    elif case == "repair":
        assert result.best == a
        assert a.score["pass"] is True
        assert all(c.images == (ImageInput(f"seed_{a.seed}", a.s3_key),) for c in vision.calls)
    else:
        user = vision.calls[0].messages[-1].content
        assert "ocr_chars_found: 0" in user
        assert re.search(r"palette_distance:\s*\d", user)
        layout = user.split("<layout>", 1)[1].split("</layout>", 1)[0]
        assert "headline" in layout
        coords = [float(n) for n in re.findall(r"\b0\.\d+", layout)]
        assert any(
            coords[i : i + 4] == pytest.approx([0.0741, 0.1111, 0.8519, 0.1926], abs=0.005)
            for i in range(len(coords) - 3)
        )
