"""Doc 12 V1 / #71: isolated image-prompt violations, inclusive limits and colour naming."""

import pytest

from content_gen.contracts.generated.internal.v1_art_director_output_schema import (
    V1ArtDirectorModelOutput,
)
from content_gen.pipelines.visuals.templates import default_catalogue
from tests.unit.agents.test_v1_art_director import PROMPT, T1, draft, elcode_snapshot


def _at_length(words: int) -> V1ArtDirectorModelOutput:
    # Both named hexes occur in the first 40 words of the shared example.
    tokens = PROMPT.split()
    return draft(" ".join((tokens + ["soft"] * words)[:words]))


def _faint_scrim() -> V1ArtDirectorModelOutput:
    out = draft()
    out.scrim.needed = True
    out.scrim.opacity = 0.19
    return out


@pytest.mark.parametrize(
    ("out", "rule"),
    [
        pytest.param(draft(template="template_x_v1"), "template", id="01-not-offered"),
        pytest.param(_at_length(91), "words", id="02-over-word-limit"),
        pytest.param(draft(PROMPT + " A text-free surface."), "negation", id="03-hyphen-free"),
        pytest.param(draft(scrim_colour="#00FF00"), "palette", id="04-foreign-scrim-colour"),
        pytest.param(draft(PROMPT + " White (#FFFFFF)."), "hex in prompt", id="05-unlisted-hex"),
        pytest.param(
            draft(PROMPT.replace("orange (", "accent (")), "named colour", id="06-unnamed"
        ),
        pytest.param(draft(PROMPT + " A Nike sneaker."), "brand names", id="07-trademark"),
        pytest.param(draft(PROMPT + " Inspired by watercolours."), "artist style", id="08-style"),
        pytest.param(draft(PROMPT + " Two hands reach across."), "people", id="09-hands"),
        pytest.param(draft(PROMPT + " Subtle typography."), "baked text", id="10-typography"),
        pytest.param(draft(PROMPT + " A split-screen composition."), "one concept", id="11-split"),
        pytest.param(draft(PROMPT + " A circuit on the board."), "forbidden motif", id="12-motif"),
        pytest.param(
            draft(subject_box={"x": 0.75, "y": 0.88, "w": 0.1, "h": 0.04}),
            "subject clear",
            id="13-subject-over-logo",
        ),
        pytest.param(_faint_scrim(), "scrim", id="14-faint-scrim"),
        pytest.param(_at_length(40), None, id="exactly-40-words"),
        pytest.param(_at_length(90), None, id="exactly-90-words"),
        pytest.param(draft(PROMPT + " A friendly robot."), "forbidden motif", id="singular-robot"),
        pytest.param(draft(PROMPT + " A wooden board."), None, id="partial-motif-allowed"),
    ],
)
def test_prompt_errors(out: V1ArtDirectorModelOutput, rule: str | None) -> None:
    """Doc 12 V1 / #71: name the offending rule on otherwise valid plans; #32 requires names."""
    from content_gen.agents.v1_checks import brand_visual, prompt_errors

    errors = prompt_errors(
        out,
        offered_ids=frozenset({T1}),
        template=default_catalogue().get(T1),
        brand=brand_visual(elcode_snapshot()),
    )
    if rule is None:
        assert errors == []
    else:
        assert any(rule in msg.lower().replace("_", " ").replace("-", " ") for msg in errors), (
            errors
        )


@pytest.mark.parametrize(
    ("colour", "name"), [("#D9D9D9", "grey"), ("#F26A1B", "orange"), ("#161616", "black")]
)
def test_nearest_colour_name(colour: str, name: str) -> None:
    """Doc 12 V1 / #71, decision #32: supply a common name for hex-only palette entries."""
    from content_gen.agents.v1_checks import nearest_colour_name

    assert nearest_colour_name(colour) == name
