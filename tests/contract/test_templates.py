"""#69: the six #26 templates are schema-valid and safe at the loader boundary."""

import json
import shutil
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from content_gen.pipelines.visuals.templates import (
    CATALOGUE_DIR,
    TemplateError,
    check_template,
    load_catalogue,
)

TEMPLATES = [
    ("template_headline_top_v1", ["generate", "asset"], False),
    ("template_headline_band_v1", ["generate", "asset"], False),
    ("template_photo_hero_v1", ["asset", "generate"], True),
    ("template_split_block_v1", ["asset", "generate"], True),
    ("template_statement_v1", ["generate", "asset"], False),
    ("template_cta_forward_v1", ["generate", "asset"], False),
    ("template_cutout_hero_v1", ["generate"], False),  # #95: template and slot schema.
]


def test_catalogue_order_and_version() -> None:
    """#69 / #26: publish the pilot IDs in order followed by the #95 cut-out template."""
    catalogue = load_catalogue()
    assert catalogue.version == "templates_v1"
    assert list(catalogue.templates) == [template_id for template_id, _, _ in TEMPLATES]
    assert len(catalogue.templates) == 7


@pytest.mark.parametrize(("template_id", "modes", "has_photo"), TEMPLATES)
def test_template_contract(template_id: str, modes: list[str], *, has_photo: bool) -> None:
    """#69 / #18, #26, #27: schema, geometry, modes and separate photo/panel layers."""
    template = load_catalogue().get(template_id)
    assert check_template(template) == []
    schema_path = (
        Path(__file__).resolve().parents[2]
        / "contracts/schemas/internal/poster_template.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    raw = json.loads((CATALOGUE_DIR / f"{template_id}.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(raw)
    assert template.background_modes == modes
    assert template.preferred_background_mode == modes[0]
    assert (template.photo_slot is not None) == has_photo
    assert template.panel is None
    assert (template.version, bool(template.decorations)) == (
        ("1.0.0", False) if template.cutout_slot is not None else ("2.0.0", True)
    )
    if template_id == "template_cutout_hero_v1":
        assert template.cutout_slot is not None
        assert template.cutout_slot.fit == "contain"


def test_cta_forward_requires_cta() -> None:
    """#69 / #26: the CTA-forward template always requests an action slot."""
    template = load_catalogue().get("template_cta_forward_v1")
    assert next(slot for slot in template.text_slots if slot.role == "cta").required


def test_loader_rejects_overlapping_template(tmp_path: Path) -> None:
    """#69 no overlap: an unsafe file fails loading with its template ID named."""
    for source in CATALOGUE_DIR.glob("*.json"):
        shutil.copyfile(source, tmp_path / source.name)
    template_id = "template_headline_top_v1"
    path = tmp_path / f"{template_id}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    headline = next(slot for slot in raw["text_slots"] if slot["role"] == "headline")
    headline["bbox"] = raw["logo_zone"]["bbox"].copy()
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(TemplateError, match=f"{template_id}: no overlap:"):
        load_catalogue(tmp_path)
