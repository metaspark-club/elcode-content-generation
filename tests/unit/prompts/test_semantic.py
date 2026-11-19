"""Deterministic semantic guard table (doc 12 §3.2-3.4 / #55)."""

from collections.abc import Callable

import pytest

from content_gen.prompts.semantic import (
    banned_items,
    combine,
    not_english,
    over_limits,
    unknown_fact_ids,
    unknown_ids,
)


@pytest.mark.parametrize(
    ("validate", "fragments"),
    [
        pytest.param(
            lambda: unknown_ids(["asset-1"], ["asset-1"], label="asset_id"), (), id="ids-pass"
        ),
        pytest.param(
            lambda: unknown_ids(["other-brand"], ["asset-1"], label="asset_id"),
            ("other-brand",),
            id="ids-fail",
        ),
        pytest.param(lambda: unknown_fact_ids(["fact-1"], ["fact-1"]), (), id="facts-pass"),
        pytest.param(
            lambda: unknown_fact_ids(["unconfirmed"], ["fact-1"]), ("unconfirmed",), id="facts-fail"
        ),
        pytest.param(lambda: over_limits({"caption": "é😊"}, {"caption": 2}), (), id="limits-pass"),
        pytest.param(
            lambda: over_limits({"caption": "é😊"}, {"caption": 1}), ("é😊",), id="limits-fail"
        ),
        pytest.param(
            lambda: banned_items({"caption": "Premium value"}, ["cheap"]), (), id="banned-pass"
        ),
        pytest.param(
            lambda: banned_items({"caption": "Cheap deals"}, ["cheap"]),
            ("cheap",),
            id="banned-case-insensitive-fail",
        ),
        pytest.param(
            lambda: banned_items({"caption": "The cheapest deals"}, ["cheap"]),
            (),
            id="banned-not-substring",
        ),
        pytest.param(
            lambda: banned_items({"caption": "cafe\u0301 deals"}, ["café"]),
            ("café",),
            id="review-1-banned-nfc",
        ),
        pytest.param(
            lambda: not_english({"caption": "Shop now https://shop.example.com/summer/sale/today"}),
            (),
            id="review-1-english-ignores-url",
        ),
        pytest.param(
            lambda: not_english({"caption": "This is a caption for you to share today."}),
            (),
            id="english-pass",
        ),
        pytest.param(
            lambda: not_english({"caption": "هذا نص عربي طويل وليس باللغة الإنجليزية"}),
            ("هذا نص",),
            id="arabic-fail",
        ),
        pytest.param(
            lambda: not_english(
                {"caption": "Nous vous proposons une expérience unique pour votre prochain voyage."}
            ),
            ("Nous vous",),
            id="french-fail",
        ),
        pytest.param(lambda: not_english({"caption": "OK"}), (), id="short-text-pass"),
        pytest.param(lambda: combine([], []), (), id="combine-pass"),
        pytest.param(
            lambda: combine(["unknown id"], ["over limit"]),
            ("unknown id", "over limit"),
            id="combine-fail",
        ),
    ],
)
def test_semantic_validators(validate: Callable[[], list[str]], fragments: tuple[str, ...]) -> None:
    """Protect doc 12 §3.2-3.4 / #55: reusable semantic guards and English heuristic."""
    errors = validate()
    assert len(errors) == len(fragments)
    for error, fragment in zip(errors, fragments, strict=True):
        assert fragment in error
