"""Doc 12 V2 / #72: ranking diagnostics, mandatory rejection and final hero ordering."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import pytest

from content_gen.contracts.generated.internal.v2_asset_selector_output_schema import (
    RankedItem,
    V2AssetSelectorModelOutput,
)
from content_gen.prompts.blocks.core import records

_A = "asset_photo_a"
_B = "asset_photo_b"
_C = "asset_photo_c"
_D = "asset_photo_d"
_E = "asset_photo_e"
_F = "asset_photo_f"
_LOGO = "asset_logo"
_MAX_REASON = (
    "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."
)


def _ranked(
    asset_id: str,
    use: Literal["hero", "supporting", "reject"] = "supporting",
    fit: float = 0.5,
    reason: str = "Fits the message.",
) -> RankedItem:
    return RankedItem(id=asset_id, use=use, reason=reason, fit=fit)


_HERO = _ranked(_A, "hero")
_SUPPORTING = _ranked(_B, reason=_MAX_REASON)


@pytest.mark.parametrize(
    ("ranked", "logo_choice", "rule"),
    [
        pytest.param([_HERO, _SUPPORTING, _ranked(_LOGO)], _LOGO, "unknown id", id="unknown-id"),
        pytest.param([_HERO, _SUPPORTING, _SUPPORTING], _LOGO, "duplicate", id="duplicate"),
        pytest.param([_HERO], _LOGO, "missing", id="missing"),
        pytest.param([_HERO, _ranked(_B, "hero")], _LOGO, "hero count", id="hero-count"),
        pytest.param(
            [_HERO, _ranked(_B, reason=f"{_MAX_REASON} More.")],
            _LOGO,
            "reason length",
            id="reason-length",
        ),
        pytest.param([_HERO, _SUPPORTING], _A, "logo", id="logo-choice"),
        pytest.param([_HERO, _SUPPORTING], _LOGO, None, id="valid"),
    ],
)
def test_ranking_errors(ranked: list[RankedItem], logo_choice: str, rule: str | None) -> None:
    """Doc 12 V2 / #72: report the violated rule before the single repair attempt."""
    from content_gen.agents.v2_checks import ranking_errors

    out = V2AssetSelectorModelOutput(ranked=ranked, logo_choice=logo_choice)
    errors = ranking_errors(out, frozenset({_A, _B}), frozenset({_LOGO}))
    if rule is None:
        assert errors == []
    else:
        assert any(
            rule in message.casefold().replace("_", " ").replace("-", " ") for message in errors
        )


def _photo(
    asset_id: str, flags: tuple[str, ...] = (), consent: str = "not_applicable"
) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "kind": "photo",
        "source_revision_id": "src_photo_r1",
        "description": "A photograph considered for the post.",
        "flags": list(flags),
        "people_consent": consent,
    }


@pytest.mark.parametrize(
    ("flags", "consent", "reason"),
    [
        pytest.param(("consent_needed",), "yes", "Consent is not recorded.", id="consent"),
        pytest.param(
            ("minors_possible",),
            "not_applicable",
            "Possible minors without recorded consent.",
            id="minors",
        ),
        pytest.param(("low_quality",), "yes", "Image quality is too low.", id="quality"),
        pytest.param(
            ("people",), "not_applicable", "People without recorded consent.", id="people"
        ),
        pytest.param(("Consent-Needed",), "yes", "Consent is not recorded.", id="normalised-flag"),
        pytest.param((), "not_applicable", None, id="clean"),
    ],
)
def test_hard_reject(flags: tuple[str, ...], consent: str, reason: str | None) -> None:
    """Doc 12 V2 / #72: consent, minors and quality are mandatory code-side checks."""
    from content_gen.agents.v2_checks import hard_reject

    assert hard_reject(_photo(_A, flags, consent)) == reason


@dataclass(frozen=True)
class FinalizeRow:
    name: str
    ranked: tuple[RankedItem, ...]
    expected: tuple[tuple[str, str], ...]
    mode: Literal["generate", "asset"] = "generate"
    selected: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


_NO_HERO = (_ranked(_B, fit=0.3), _ranked(_A, fit=0.9))


@pytest.mark.parametrize(
    "row",
    [
        FinalizeRow("asset-promotion", _NO_HERO, ((_A, "hero"), (_B, "supporting")), mode="asset"),
        FinalizeRow("generate-no-promotion", _NO_HERO, ((_A, "supporting"), (_B, "supporting"))),
        FinalizeRow(
            "user-pick-wins",
            (_HERO, _ranked(_B, fit=0.2), _ranked(_C, fit=0.9)),
            ((_B, "hero"), (_C, "supporting"), (_A, "supporting")),
            selected=(_B, _C),
        ),
        FinalizeRow(
            "rejected-pick-warns",
            (_HERO, _ranked(_B, "reject", reason="Wrong mood.")),
            ((_A, "hero"), (_B, "reject")),
            selected=(_B,),
            warnings=(f"{_B} cannot be used: Wrong mood.",),
        ),
        FinalizeRow(
            "ordering",
            (
                _ranked(_F, "reject", fit=0.1),
                _ranked(_D, fit=0.3),
                _ranked(_B, fit=0.3),
                _ranked(_C, fit=0.9),
                _ranked(_E, "reject", fit=0.8),
                _HERO,
            ),
            (
                (_A, "hero"),
                (_C, "supporting"),
                (_D, "supporting"),
                (_B, "supporting"),
                (_F, "reject"),
                (_E, "reject"),
            ),
        ),
    ],
    ids=lambda row: row.name,
)
def test_finalize(row: FinalizeRow) -> None:
    """Doc 12 V2 / #72: hero selection respects mode, ties, user precedence and rejections."""
    from content_gen.agents.v2_checks import finalize

    out = V2AssetSelectorModelOutput(ranked=list(row.ranked), logo_choice=_LOGO)
    photos: dict[str, Mapping[str, object]] = {item.id: _photo(item.id) for item in row.ranked}
    output, warnings = finalize(
        out, photos, background_mode=row.mode, selected_asset_ids=row.selected
    )
    assert tuple((item["id"], item["use"]) for item in records(output["ranked"])) == row.expected
    assert warnings == row.warnings
