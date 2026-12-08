"""#77 / doc 12 V4: alt text describes the composed poster without inventing claims."""

import asyncio
from pathlib import Path

import pytest

from content_gen.adapters.fakes import FakeVisionLLM, Reply
from content_gen.pipelines.visuals.composer import (
    ComposeInput,
    GeneratedBackground,
    SolidBackground,
    compose,
)
from content_gen.pipelines.visuals.templates import default_catalogue
from content_gen.ports.model import ImageInput
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, PromptRegistry
from tests.unit.agents.test_v1_art_director import T1, elcode_snapshot
from tests.unit.visuals.test_composer import _art_direction, _poster_copy

_ROOT = Path(__file__).resolve().parents[3]
_HEADLINE = "Many skills, one project."
_CTA = "Tell us"
_DRAFT = "Folded paper modules on a grey table."
_VALID = "Folded paper modules on a grey table with the headline Many skills, one project."
_WITH_HEADLINE = 'Folded paper modules on a grey table. Text: "Many skills, one project."'
_HEADLINE_ONLY = 'Poster with the text "Many skills, one project."'
_LONG_DESCRIPTION = _DRAFT + " A lime logo appears at the top beside a stack of papers and a cup."
_IMAGE = ImageInput("background", "elcode/chosen.png")


@pytest.mark.parametrize(
    ("case", "script"),
    [
        ("happy", (_VALID,)),
        ("add-headline", (_DRAFT,)),
        ("fit-headline", (_LONG_DESCRIPTION,)),
        ("new-number", (f"{_LONG_DESCRIPTION} 50% off.",) * 2),
        ("bad-opener", (f"Image of folded paper. {_HEADLINE}",) * 2),
        ("too-long", (_VALID.ljust(140, "x"), _DRAFT)),
        ("no-image", (_VALID,)),
        ("non-english", ()),
        ("no-headline", ()),
    ],
    ids=lambda v: v if isinstance(v, str) else "script",
)
def test_write_alt_text(case: str, script: tuple[str, ...]) -> None:
    """#77 / doc 12 V4: validate, repair once, then return reviewable fallback copy."""
    from content_gen.agents.v4_alt_text import AltTextInput, V4Error, write_alt_text

    snapshot = elcode_snapshot()
    template = default_catalogue().get(T1)
    art = _art_direction(T1, template.logo_zone.anchor, "#D9D9D9", scrim=False)
    art["alt_text_draft"] = _DRAFT
    poster = _poster_copy(_HEADLINE, _CTA)
    image = None if case == "no-image" else _IMAGE
    document = compose(
        ComposeInput(
            post_id="post_elcode_demo",
            version=1,
            template=template,
            poster_copy=poster,
            art_direction=art,
            assets={"logo_choice": "asset_elcode_logo", "ranked": []},
            background=SolidBackground()
            if image is None
            else GeneratedBackground(
                "asset_elcode_bg_01", "fixture-image", 41, "visual.art_director@1.0.0"
            ),
            language="en",
        ),
        snapshot,
    ).document
    if case == "no-headline":
        slots = poster["slots"]
        assert isinstance(slots, dict)
        slots["headline"] = None
    vision = FakeVisionLLM(
        {"visual.alt_text_writer": [Reply.json({"alt_text": s}) for s in script]}
    )
    invoke = write_alt_text(
        AltTextInput(poster, art, document, image, "fr" if case == "non-english" else "en"),
        snapshot,
        vision=vision,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if case in {"non-english", "no-headline"}:
        with pytest.raises(V4Error) as exc:
            asyncio.run(invoke)
        assert exc.value.code == (
            "unsupported_language" if case == "non-english" else "invalid_request"
        )
        assert not vision.calls
        return

    result = asyncio.run(invoke)
    vision.assert_exhausted()
    assert result.attempts == len(script)
    if case in {"new-number", "bad-opener"}:
        assert result.fallback_used
        assert result.alt_text == _WITH_HEADLINE
        assert "Alt text was written from the poster text; please review it." in result.warnings
    else:
        expected = {
            "add-headline": _WITH_HEADLINE,
            "fit-headline": _HEADLINE_ONLY,
            "too-long": _WITH_HEADLINE,
        }
        assert result.alt_text == expected.get(case, _VALID)
        assert not result.fallback_used
        if case == "happy":
            call = vision.calls[0]
            assert call.images == (_IMAGE,)
            assert f"headline: {_HEADLINE}" in call.messages[-1].content
            assert "<visual_draft>" in call.messages[-1].content
        elif case == "no-image":
            assert vision.calls[0].images == ()


@pytest.mark.parametrize(
    ("alt", "cta", "invalid"),
    [
        ("Many skills one project", _CTA, True),
        (f"{_HEADLINE} Join 3 teams.", "Join 3 teams", False),
        (f"{_HEADLINE} Paper on #D9D9D9.", _CTA, True),
        (f"{_HEADLINE} Free paper.", _CTA, True),
    ],
    ids=["missing-comma", "approved-number", "hex-colour", "novel-offer"],
)
def test_alt_text_errors(alt: str, cta: str, invalid: bool) -> None:
    """#77 / doc 12 V4: preserve headline punctuation and reject hex codes and new claims."""
    from content_gen.agents.v4_checks import alt_text_errors

    assert bool(alt_text_errors(alt, (_HEADLINE, cta), _DRAFT, ("ElCode",))) is invalid


@pytest.mark.parametrize(
    ("headline", "draft", "expected"),
    [
        (
            _HEADLINE,
            _DRAFT,
            'Folded paper modules on a grey table. Text: "Many skills, one project."',
        ),
        (_HEADLINE, "x" * 120, 'Poster with the text "Many skills, one project."'),
        ("x" * 130, _DRAFT, None),
    ],
    ids=["draft-fits", "headline-only", "single-long-word"],
)
def test_fallback_alt_text(headline: str, draft: str, expected: str | None) -> None:
    """#77 / doc 12 V4: keep the deterministic fallback within 125 characters."""
    from content_gen.agents.v4_checks import fallback_alt_text

    text = fallback_alt_text(headline, draft)
    assert 1 <= len(text) <= 125
    if expected is None:
        assert text.endswith('…".')
    else:
        assert text == expected
