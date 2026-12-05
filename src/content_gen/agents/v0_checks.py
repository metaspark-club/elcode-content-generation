"""V0 extractive-copy and geometry guards (decision #16)."""

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from math import floor

from content_gen.agents.c4_checks import price_tokens
from content_gen.contracts.generated.internal.poster_template_schema import PosterTemplate, TextSlot
from content_gen.contracts.generated.internal.v0_poster_copy_output_schema import (
    Slot1,
)
from content_gen.contracts.generated.internal.v0_poster_copy_output_schema import (
    V0PosterCopyPlannerModelOutput as V0ModelOutput,
)
from content_gen.pipelines.visuals.templates import CHAR_WIDTH_EM
from content_gen.prompts.blocks.core import mapping

_OFFER_VOCAB = (
    "free discount off sale deal save guarantee guaranteed best cheapest fastest only new win "
    "prize limited exclusive certified award #1"
)
_STOPWORD_VOCAB = (
    "a an the at by for from in into of on to with and as but if or so than that this these "
    "those i me my we us our you your he him his she her it its they them their"
)
OFFER_TERMS = frozenset(_OFFER_VOCAB.split())
STOPWORDS = frozenset(_STOPWORD_VOCAB.split())
_RISKS = ("none", "low", "medium")
_WORD = re.compile(r"[^\W_]+")
_OFFER = re.compile(r"#\d+\b|[^\W_]+")
_CURRENCY = r"(?:[$€£]|EGP)"
_NUMBER = re.compile(rf"(?:{_CURRENCY}\s*)?\d+(?:[.,]\d+)*(?:\s*(?:%|{_CURRENCY}))?", re.I)
_ROLE = r"(?:headline|subhead|cta|tag)"
_SLOT_FIT_ERROR = re.compile(
    rf"(?P<role>{_ROLE}): (?:[1-9][0-9]{{0,2}} chars exceed max_chars [1-9][0-9]{{0,2}}"
    r"|[1-9][0-9]{0,2} wrapped lines exceed max_lines [1-6])"
)
_SLOT_WORDS = rf"{_ROLE}: (?:0|[1-9][0-9]{{0,2}})"
_POSTER_WORD_ERROR = re.compile(
    r"poster: [1-9][0-9]{0,3} words exceed max_total_words [1-9][0-9]?"
    rf" \(words per slot: {_SLOT_WORDS}(?:, {_SLOT_WORDS}){{0,3}}\); shorten the copy"
)
_OTHER_SAFE_SLOT_ERROR = re.compile(
    rf"{_ROLE}: (?:absent from template; set to null"
    r"|required slot cannot be null|filled slot must contain nonblank text"
    r"|source_span must be a verbatim substring of the caption)"
)


def safe_slot_error(error: str) -> bool:
    """Expose only fixed slot checks and bounded geometry counts in a repair."""
    return any(
        pattern.fullmatch(error)
        for pattern in (_SLOT_FIT_ERROR, _POSTER_WORD_ERROR, _OTHER_SAFE_SLOT_ERROR)
    )


def _slots(out: V0ModelOutput) -> tuple[tuple[str, Slot1 | None], ...]:
    s = out.slots
    return (("headline", s.headline), ("subhead", s.subhead), ("cta", s.cta), ("tag", s.tag))


def _collapse(text: str) -> str:
    return " ".join(text.split())


def source_span_matches(span: str, caption: str) -> bool:
    return bool((collapsed := _collapse(span)) and collapsed in _collapse(caption))


def _lines(text: str, width: int) -> int:
    count = 0
    for paragraph in text.split("\n"):
        count += 1
        used = 0
        for word in paragraph.split():
            if used and used + 1 + len(word) <= width:
                used += 1 + len(word)
            else:
                if used:
                    count += 1
                extra, end = divmod(len(word) - 1, width)
                count += extra
                used = end + 1
    return count


def novel_words(text: str, caption: str) -> list[str]:
    known = STOPWORDS.union(_WORD.findall(caption.casefold()))
    return [word for word in dict.fromkeys(_WORD.findall(text.casefold())) if word not in known]


def _numbers(text: str) -> set[str]:
    return {"".join(m[0].casefold().split()) for m in _NUMBER.finditer(text)}


def _numbers_and_prices(text: str) -> dict[tuple[str, str | Decimal], str]:
    # Compare numeric prices by currency and amount. A nonnumeric price can
    # only match the same literal phrase in the approved caption.
    values: dict[tuple[str, str | Decimal], str] = {}
    prices = price_tokens(text)
    for token in prices:
        literal = text[token.start : token.end]
        amount = token.amount if token.amount is not None else _collapse(literal.casefold())
        values[(token.currency, amount)] = literal
    # A bare number within a price is already covered. Keep any longer number
    # match (for example "$12%" when the parsed price stops at "$12").
    remaining = iter(prices)
    price = next(remaining, None)
    for match in _NUMBER.finditer(text):
        while price is not None and price.end <= match.start():
            price = next(remaining, None)
        if price is not None and price.start <= match.start() and match.end() <= price.end:
            continue
        number = "".join(match[0].casefold().split())
        values[("", number)] = number
    return values


def _offers(text: str) -> frozenset[str]:
    return OFFER_TERMS.intersection(_OFFER.findall(text.casefold()))


def introduced_numbers_and_offers(text: str, caption: str) -> tuple[list[str], list[str]]:
    """Return amounts and offer terms absent from the approved caption."""
    numbers = _numbers_and_prices(caption)
    introduced = [number for key, number in _numbers_and_prices(text).items() if key not in numbers]
    return introduced, sorted(_offers(text) - _offers(caption))


def poster_word_cap(template: PosterTemplate, snapshot: Mapping[str, object]) -> int:
    fields = mapping(snapshot.get("fields"))
    brand_cap = mapping(fields.get("s6.layout.hierarchy")).get("max_words")
    if type(brand_cap) is int and brand_cap > 0:
        return min(template.max_total_words, brand_cap)
    return template.max_total_words


def slot_errors(
    out: V0ModelOutput, caption: str, template: PosterTemplate, word_cap: int
) -> list[str]:
    limits: dict[str, TextSlot] = {slot.role: slot for slot in template.text_slots}
    errors: list[str] = []
    slot_words = {}
    for role, slot in _slots(out):
        if slot is not None:
            slot_words[role] = len(slot.text.split())
        limit = limits.get(role)
        if limit is None:
            if slot is not None:
                errors.append(f"{role}: absent from template; set to null")
            continue
        if slot is None:
            if limit.required:
                errors.append(f"{role}: required slot cannot be null")
            continue
        text = slot.text
        if not text.strip():
            errors.append(f"{role}: filled slot must contain nonblank text")
        if (chars := len(text)) > limit.max_chars:
            errors.append(f"{role}: {chars} chars exceed max_chars {limit.max_chars}")
        width = floor(limit.bbox.w / (CHAR_WIDTH_EM * limit.font_size_min))
        if (lines := _lines(text, width)) > limit.max_lines:
            errors.append(f"{role}: {lines} wrapped lines exceed max_lines {limit.max_lines}")
        if not source_span_matches(slot.source_span, caption):
            errors.append(f"{role}: source_span must be a verbatim substring of the caption")
        numbers, offers = introduced_numbers_and_offers(text, caption)
        for number in numbers:
            errors.append(f'{role}: new number "{number}" not in caption')
        for term in offers:
            errors.append(f'{role}: new offer or claim word "{term}" not in caption')
    words = sum(slot_words.values())
    if words > word_cap:
        breakdown = ", ".join(f"{role}: {count}" for role, count in slot_words.items())
        errors.append(
            f"poster: {words} words exceed max_total_words {word_cap} "
            f"(words per slot: {breakdown}); shorten the copy"
        )
    return errors


def drop_optional_slots(
    out: V0ModelOutput,
    caption: str,
    template: PosterTemplate,
    word_cap: int,
    errors: Sequence[str],
) -> V0ModelOutput | None:
    """Fit a checked draft by dropping slots only when every failure is eligible."""
    optional = {slot.role for slot in template.text_slots if not slot.required}
    for error in errors:
        if _POSTER_WORD_ERROR.fullmatch(error):
            continue
        fit_error = _SLOT_FIT_ERROR.fullmatch(error)
        if fit_error is None or fit_error["role"] not in optional:
            return None

    candidate = out.model_copy(update={"slots": out.slots.model_copy()})
    for role in ("tag", "subhead", "cta", "headline"):
        if role in optional and getattr(candidate.slots, role) is not None:
            setattr(candidate.slots, role, None)
            if not slot_errors(candidate, caption, template, word_cap):
                return candidate
    return None


def finalize(out: V0ModelOutput, caption: str) -> dict[str, object]:
    slots: dict[str, object] = {}
    overall = "none"
    words = 0
    for role, slot in _slots(out):
        if slot is None:
            slots[role] = None
            continue
        modified = slot.modified or _collapse(slot.text.casefold()) != _collapse(
            slot.source_span.casefold()
        )
        floor_risk = "low" if novel_words(slot.text, caption) else "none"
        risk = max(slot.meaning_risk, floor_risk, key=_RISKS.index)
        slots[role] = {
            "text": slot.text,
            "source_span": slot.source_span,
            "modified": modified,
            "meaning_risk": risk,
            "review_required": modified and risk != "none",
        }
        overall = max(overall, risk, key=_RISKS.index)
        words += len(slot.text.split())
    return {"slots": slots, "total_words": words, "meaning_risk": overall, "notes": out.notes}
