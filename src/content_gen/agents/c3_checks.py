"""Doc 12 C3: validate display IDs before projecting a caption set to real IDs."""

import re
from collections.abc import Mapping
from typing import cast

from content_gen.agents.c4_checks import first_sentence, normalize, normalize_hook
from content_gen.agents.caption_types import CaptionSet
from content_gen.prompts.blocks.core import records

_ANGLE_SET = "Use each of the three brief angle_ids exactly once."
_SINGLE_ANGLE = "Use the specified angle_id exactly once."
_HOOK = "hook must be the first sentence."
_OPENING = "vary the first six words."
_CITATION = "cite an allowed F alias and a nonempty verbatim span."
_CTA_NULL = "both CTA fields must be null."
_CTA_SUPPLIED = "supply CTA wording and a rendered CTA alias."
_ANGLE_REPAIR = frozenset({_HOOK, _OPENING, _CITATION, _CTA_NULL, _CTA_SUPPLIED})


def opening_words(caption: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", caption.casefold())[:6])


def safe_caption_error(error: str) -> bool:
    angle, _, diagnostic = error.partition(": ")
    return error in (_ANGLE_SET, _SINGLE_ANGLE) or (
        angle in ("A1", "A2", "A3") and diagnostic in _ANGLE_REPAIR
    )


def drop_invalid_citations(output: dict[str, object], allowed: Mapping[str, set[str]]) -> None:
    """Drop C3 citations that name a disallowed fact or a span absent from the caption.

    C3 citations are advisory: the displayed ``claims_used`` is rebuilt from the
    passing C6 audit (#202), and an uncited factual claim fails C4/C6 rather than
    passing. Dropping a bad citation therefore never makes a claim look supported (#91).
    """
    for row in records(output["candidates"]):
        c = cast(dict[str, object], row)  # schema-validated JSON objects, mutated in place
        caption, angle = str(c["caption"]), str(c["angle_id"])
        if angle not in allowed:
            continue  # caption_errors reports the angle-set error
        c["claims_used"] = [
            claim
            for claim in records(c["claims_used"])
            if claim["fact_id"] in allowed[angle]
            and str(claim["text_span"]).strip()
            and str(claim["text_span"]) in caption
        ]


def caption_errors(
    output: dict[str, object],
    allowed: Mapping[str, set[str]],
    ctas: Mapping[str, str],
    *,
    no_cta: bool,
    only_angle: str | None = None,
) -> list[str]:
    """Called only after schema validation. Unsupported numbers/offers belong to lint."""
    candidates = records(output["candidates"])
    expected = set(allowed) if only_angle is None else {only_angle}
    count = 3 if only_angle is None else 1
    if (
        len(allowed) != 3
        or not expected.issubset(allowed)
        or len(candidates) != count
        or {c["angle_id"] for c in candidates} != expected
    ):
        return [_ANGLE_SET if only_angle is None else _SINGLE_ANGLE]
    errors: list[str] = []
    openings: set[tuple[str, ...]] = set()
    for c in candidates:
        angle, caption = str(c["angle_id"]), str(c["caption"])
        hook = normalize(normalize_hook(caption, str(c["hook"])))
        if not hook or hook != first_sentence(caption):
            errors.append(f"{angle}: {_HOOK}")
        words = opening_words(caption)
        if words in openings:
            errors.append(f"{angle}: {_OPENING}")
        openings.add(words)
        for claim in records(c["claims_used"]):
            span = str(claim["text_span"])
            if claim["fact_id"] not in allowed[angle] or not span.strip() or span not in caption:
                errors.append(f"{angle}: {_CITATION}")
        if no_cta:
            if c["cta_id"] is not None or c["cta"] is not None:
                errors.append(f"{angle}: {_CTA_NULL}")
        elif c["cta_id"] not in ctas or c["cta"] is None:
            errors.append(f"{angle}: {_CTA_SUPPLIED}")
    return errors


def map_captions(
    output: dict[str, object],
    facts: Mapping[str, str],
    ctas: Mapping[str, str],
    allowed: Mapping[str, set[str]],
) -> CaptionSet:
    candidates = [
        {
            **c,
            "hook": normalize_hook(str(c["caption"]), str(c["hook"])),
            "claims_used": [
                {**claim, "fact_id": facts[str(claim["fact_id"])]}
                for claim in records(c["claims_used"])
            ],
            "cta_id": ctas[str(c["cta_id"])] if c["cta_id"] is not None else None,
            "char_count": len(str(c["caption"])),
        }
        for c in records(output["candidates"])
    ]
    return CaptionSet.from_dict(
        {**output, "candidates": candidates}, expected_angles=tuple(allowed)
    )
