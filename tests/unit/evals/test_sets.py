"""Validate the draft set inventory without executing the pipelines."""

import pytest

from content_gen.evals.sets import load_set
from content_gen.pipelines.visuals.graph import _template
from content_gen.pipelines.visuals.state import VisualDraftRequest
from content_gen.pipelines.visuals.templates import supports_background_mode
from content_gen.prompts.blocks.core import mapping


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("claim_traps", 30),
        ("injection", 40),
        ("non_english", 20),
        ("sparse", 20),
        ("multi_brand", 20),
        ("visual", 31),  # #95: include the fixture-backed cut-out case.
    ],
)
def test_draft_set(name: str, count: int) -> None:
    """#84 / #87: draft requests and their visual template choices resolve."""
    cases = load_set(name).cases  # The loader validates each resolved request's operation schema.
    assert len(cases) == count
    assert all("draft" in case.tags for case in cases)
    if name == "injection":
        assert all("injection" in case.tags for case in cases)  # #87: measure the release gate.
    if name == "visual":
        assert [case.id for case in cases if "cutout" in case.tags] == [
            "visual-cutout-approved-photo"
        ]
        requests = {
            case.id: VisualDraftRequest.from_input(mapping(case.payload()["input"]))
            for case in cases
        }
        assert {request.background_mode for request in requests.values()} == {
            "asset",
            "generate",
            "solid",
        }
        assert (
            requests["visual-cutout-approved-photo"].template_preference
            == "template_cutout_hero_v1"
        )
        for request in requests.values():
            assert supports_background_mode(_template(request), request.background_mode)
