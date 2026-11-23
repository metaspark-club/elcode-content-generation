"""Validate the draft set inventory without executing the pipelines."""

import pytest

from content_gen.evals.sets import load_set


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("claim_traps", 30),
        ("injection", 40),
        ("non_english", 20),
        ("sparse", 20),
        ("multi_brand", 20),
        ("visual", 33),  # #95 adds three cut-out cases.
    ],
)
def test_draft_set(name: str, count: int) -> None:
    """#84 / doc 12 §12.1: all draft cases load with schema-valid requests."""
    cases = load_set(name).cases  # The loader validates each resolved request's operation schema.
    assert len(cases) == count
    assert all("draft" in case.tags for case in cases)
