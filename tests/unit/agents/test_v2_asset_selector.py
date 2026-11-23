"""Doc 12 V2 / #72: scoped photo ranking, deterministic safety and logo selection."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.contracts.boundary import contract_registry
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, PromptRegistry
from tests.unit.agents.test_v1_art_director import PROMPT, T1, elcode_snapshot

_ROOT = Path(__file__).resolve().parents[3]
_REF = (
    "https://elcode.dev/contracts/content/0.1.0/operations/"
    "generate_visual_draft.result.schema.json#/$defs/v2_asset_selection"
)
_CAPTION = "From sketch to prototype <together>."
_COMPOSITION = "Keep the orange connector centered and the lower third calm."
_DIRECTION: dict[str, object] = {
    "template_id": T1,
    "layout_intent": {
        "focal_point": {"x": 0.5, "y": 0.55},
        "subject_box": None,
        "text_regions": [],
        "calm_regions": [],
        "logo_zone": "bottom_end",
    },
    "cutout": {"needed": False, "asset_id": None, "reason": "Unavailable in this release."},
    "background": {
        "prompt": PROMPT,
        "palette": ["#D9D9D9", "#F26A1B"],
        "aspect": "4:5",
        "composition_note": _COMPOSITION,
        "seeds": 2,
    },
    "scrim": {"needed": True, "colour": "#161616", "opacity": 0.3},
    "alt_text_draft": "An orange connector links folded paper modules.",
    "rationale": "The central sculpture leaves space for the approved headline.",
    "warnings": [],
    "needs_input": [],
}
_PHOTO_IDS = tuple(f"asset_elcode_photo_{i:02d}" for i in range(1, 21))
_P1, _P2, _P3, _P4, _P5 = _PHOTO_IDS[:5]
_FOREIGN = "asset_bloom_photo_01"
_PRIMARY = "asset_elcode_logo"
_REVERSED = "asset_elcode_logo_reversed"


def _snapshot(scenario: str) -> dict[str, object]:
    snapshot = elcode_snapshot()
    candidates = dict(mapping(snapshot["retrieval_candidates"]))
    photos = [dict(photo) for photo in records(candidates["photos"])]
    by_id = {photo["asset_id"]: photo for photo in photos}
    if scenario == "consent-override":
        by_id[_P3]["flags"] = ["consent_needed"]
    elif scenario == "people-no-consent":
        by_id[_P2]["people_consent"] = "not_applicable"
    if scenario == "no-photos":
        candidates["photos"] = []
        # Test that the primary logo wins even when it is not the first candidate.
        candidates["logos"] = list(reversed(records(candidates["logos"])))
    else:
        candidates["photos"] = photos
    if scenario == "no-logos":
        candidates["logos"] = []
    return {**snapshot, "retrieval_candidates": candidates}


def _reply(kind: str) -> Reply:
    hero = _P3 if kind == "consent-override" else _P1
    ranked: list[dict[str, object]] = [
        {
            "id": asset_id,
            "use": "hero" if asset_id == hero else "supporting",
            "reason": "Echoes the process in the brief.",
            "fit": {_P1: 0.85, _P3: 0.7, _P4: 0.9, _P5: 0.6}.get(asset_id, 0.5),
        }
        for asset_id in (*_PHOTO_IDS[1:], _P1)
    ]
    if kind == "unknown-id":
        ranked.append({**ranked[0], "id": _FOREIGN})
    elif kind == "missing":
        ranked.pop(0)
    elif kind == "two-heroes":
        ranked[0]["use"] = "hero"
    elif kind == "duplicate":
        ranked.append({**ranked[0]})
    return Reply.json({"ranked": ranked, "logo_choice": _P1 if kind == "bad-logo" else _REVERSED})


@dataclass(frozen=True)
class Row:
    name: str
    replies: tuple[str, ...] = ("good",)
    mode: Literal["generate", "asset"] = "generate"
    selected: tuple[str, ...] = ()
    hero: str | None = _P1
    error: str | None = None
    rejection: tuple[str, str] | None = None


@pytest.mark.parametrize(
    "row",
    [
        Row("happy"),
        Row(
            "consent-override",
            ("consent-override",),
            mode="asset",
            hero=_P4,
            rejection=(_P3, "Consent is not recorded."),
        ),
        Row("people-no-consent", rejection=(_P2, "People without recorded consent.")),
        Row("unknown-id", ("unknown-id", "good")),
        Row("missing", ("missing", "good")),
        Row("two-heroes", ("two-heroes", "good")),
        Row("bad-logo", ("bad-logo", "good")),
        Row("exhausted", ("duplicate", "duplicate"), error="invalid_output"),
        Row("user-pick", selected=(_P5,), hero=_P5),
        Row("user-pick-foreign", (), selected=(_FOREIGN,), error="invalid_request"),
        Row("no-photos", (), mode="asset", hero=None),
        Row("no-logos", (), error="needs_input"),
        Row("unsupported-language", (), error="unsupported_language"),
        Row("brief"),
    ],
    ids=lambda row: row.name,
)
def test_select_assets(row: Row) -> None:
    """Doc 12 V2 / #72: safe, in-snapshot picks and one repair on invalid ranking."""
    from content_gen.agents.v2_asset_selector import AssetSelectionInput, V2Error, select_assets

    model = FakeLLM({"visual.asset_selector": [_reply(kind) for kind in row.replies]})
    inp = AssetSelectionInput(
        caption=_CAPTION,
        art_direction=_DIRECTION,
        pillar_id=None,
        background_mode=row.mode,
        selected_asset_ids=row.selected,
        language="ar" if row.name == "unsupported-language" else "en",
    )
    invoke = select_assets(
        inp,
        _snapshot(row.name),
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if row.error:
        with pytest.raises(V2Error) as exc:
            asyncio.run(invoke)
        model.assert_exhausted()
        assert exc.value.code == row.error
        if not row.replies:
            assert not model.calls
        if row.name == "no-logos":
            assert exc.value.message == "s6.logos"
        return

    result = asyncio.run(invoke)
    model.assert_exhausted()
    Draft202012Validator({"$ref": _REF}, registry=contract_registry()).validate(result.output)
    assert result.attempts == len(row.replies)
    assert result.hero_asset_id == row.hero
    if row.name == "no-photos":
        assert not model.calls
        assert result.output == {"ranked": [], "logo_choice": _PRIMARY}
        assert "No approved photos are available; use a generated background." in result.warnings
        return

    assert result.output["logo_choice"] == _REVERSED
    ranked = records(result.output["ranked"])
    assert len(ranked) == 20
    assert {item["id"] for item in ranked} == set(_PHOTO_IDS)
    assert [item["id"] for item in ranked if item["use"] == "hero"] == [row.hero]
    assert ranked[0]["id"] == row.hero
    if row.name == "happy":
        assert all(item["use"] == "supporting" for item in ranked[1:])
        assert [item["fit"] for item in ranked[1:]] == [0.9, 0.7, 0.6, *([0.5] * 16)]
    if row.rejection:
        asset_id, reason = row.rejection
        rejected = next(item for item in ranked if item["id"] == asset_id)
        assert rejected == {"id": asset_id, "use": "reject", "fit": 0, "reason": reason}
        assert f"{asset_id}: {reason}" in result.warnings
    if row.name == "user-pick":
        assert next(item for item in ranked if item["id"] == _P1)["use"] == "supporting"
        user = model.calls[0].messages[-1].content
        assert f"<user_selected>{_P5}</user_selected>" in user
    if row.name == "brief":
        user = model.calls[0].messages[-1].content
        brief = user.split("<brief>", 1)[1].split("</brief>", 1)[0].strip()
        assert brief.startswith("<untrusted_document>")
        assert brief.endswith("</untrusted_document>")
        assert "From sketch to prototype &lt;together&gt;." in brief
        assert _COMPOSITION in brief
        assert all(value in brief for value in ("#D9D9D9", "#F26A1B", "bottom_end"))
