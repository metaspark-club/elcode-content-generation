"""Doc 12 C3: validate display IDs before projecting a caption set to real IDs."""

import re
from collections.abc import Mapping

from content_gen.agents.c4_checks import first_sentence, normalize
from content_gen.agents.caption_types import CaptionSet
from content_gen.prompts.blocks.core import records


def caption_errors(
    output: dict[str, object],
    allowed: Mapping[str, set[str]],
    ctas: Mapping[str, str],
    *,
    no_cta: bool,
) -> list[str]:
    """Called only after schema validation. Unsupported numbers/offers belong to lint."""
    candidates = records(output["candidates"])
    if (
        len(candidates) != 3
        or len(allowed) != 3
        or {c["angle_id"] for c in candidates} != allowed.keys()
    ):
        return ["Use each of the three brief angle_ids exactly once."]
    errors: list[str] = []
    openings: set[tuple[str, ...]] = set()
    for c in candidates:
        angle, caption = str(c["angle_id"]), str(c["caption"])
        hook = normalize(str(c["hook"]))
        if not hook or hook != first_sentence(caption):
            errors.append(f"{angle}: hook must be the first sentence.")
        words = tuple(re.findall(r"\w+", caption.casefold())[:6])
        if len(words) == 6 and words in openings:
            errors.append(f"{angle}: vary the first six words.")
        openings.add(words)
        for claim in records(c["claims_used"]):
            span = str(claim["text_span"])
            if claim["fact_id"] not in allowed[angle] or not span.strip() or span not in caption:
                errors.append(f"{angle}: cite an allowed F alias and a nonempty verbatim span.")
        if no_cta:
            if c["cta_id"] is not None or c["cta"] is not None:
                errors.append(f"{angle}: both CTA fields must be null.")
        elif c["cta_id"] not in ctas or c["cta"] is None:
            errors.append(f"{angle}: supply CTA wording and a rendered CTA alias.")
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
