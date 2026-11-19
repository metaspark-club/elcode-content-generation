"""Deterministic C4 checks; semantic coverage remains C5/C6's responsibility.

Forbidden claims/topics use literal phrases or all distinctive content words in
one sentence. This intentionally does not attempt paraphrase understanding.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from content_gen.agents.caption_types import CaptionCandidate
from content_gen.prompts.blocks.core import (
    Context,
    RenderInput,
    Selection,
    mapping,
    records,
    strings,
)
from content_gen.prompts.semantic import banned_items, not_english

type IssueCode = Literal[
    "banned_phrase",
    "length",
    "hashtags",
    "emoji",
    "brand_spelling",
    "disclaimer",
    "banned_topic",
    "not_english",
    "hook_cta",
    "near_duplicate",
    "repeated_opening",
    "unsupported_number",
]

# The doc 12 C4 table order is also the revision instruction order.
ISSUE_ORDER: tuple[IssueCode, ...] = (
    "banned_phrase",
    "length",
    "hashtags",
    "emoji",
    "brand_spelling",
    "disclaimer",
    "banned_topic",
    "not_english",
    "hook_cta",
    "near_duplicate",
    "repeated_opening",
    "unsupported_number",
)


@dataclass(frozen=True)
class LintContext:
    fields: Mapping[str, object]
    platform: str
    cta_required: bool
    recent_first_lines: Sequence[str]
    fact_aliases: Mapping[str, str]


@dataclass(frozen=True)
class Issue:
    code: IssueCode
    message: str
    span: str | None = None


@dataclass(frozen=True)
class CandidateLint:
    angle_id: str
    hard: tuple[Issue, ...]
    soft: tuple[Issue, ...]
    fixed: CaptionCandidate


_TAG = re.compile(r"#\w+")
# Extended_Pictographic-ish ranges, regional flags, keycaps and joined sequences.
_PICTOGRAPH = (
    r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF"
    r"\u2B00-\u2BFF\u00A9\u00AE\u203C\u2049\u2122\u2139\u3030\u303D\u3297\u3299]"
)
_EMOJI_BASE = rf"(?:[0-9#*]\ufe0f?\u20e3|{_PICTOGRAPH}[\ufe0e\ufe0f]?[\U0001F3FB-\U0001F3FF]?)"
_EMOJI = re.compile(rf"[\U0001F1E6-\U0001F1FF]{{2}}|{_EMOJI_BASE}(?:\u200d{_EMOJI_BASE})*")
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[^\W\d_]+")
_STOP = frozenset(
    [
        "about",
        "after",
        "also",
        "before",
        "could",
        "does",
        "from",
        "have",
        "into",
        "just",
        "more",
        "must",
        "not",
        "only",
        "should",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "very",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "without",
        "would",
        "your",
    ]
)
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_DIGITS = r"\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?"
_CURRENCY = r"(?:[$€£¥₹₽₩]|\b(?:USD|EUR|GBP|EGP|AED|SAR|CAD|AUD|JPY|CNY|INR)\b)"
_NUMBER = re.compile(
    rf"\b{_MONTH}\s+{_DIGITS}(?:,?\s+\d{{4}})?\b|"
    rf"\b{_DIGITS}\s+(?:of\s+)?{_MONTH}(?:,?\s+\d{{4}})?\b|"
    rf"{_CURRENCY}(?:\s*{_DIGITS})?|"
    rf"(?<!\w){_DIGITS}(?:\s*(?:%|{_CURRENCY}))?(?!\w)",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    return " ".join(text.split())


def first_sentence(text: str) -> str:
    return _SENTENCES.split(normalize(text), maxsplit=1)[0]


def content_words(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.casefold()) if len(word) >= 4 and word not in _STOP}


def phrase_present(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    if banned_items({"caption": text}, [phrase]):
        return True
    words = content_words(phrase)
    return bool(words) and any(
        words <= content_words(sentence) for sentence in _SENTENCES.split(text)
    )


def brand_incorrect(text: str, fields: Context) -> bool:
    for variant in records(fields.get("p.name.variants")):
        spelling = variant.get("spelling")
        if (
            variant.get("allowed") is False
            and isinstance(spelling, str)
            and spelling
            and re.search(r"(?<!\w)" + re.escape(spelling) + r"(?!\w)", text)
        ):
            return True
    for entry in records(fields.get("p.name.glossary")):
        spelling = entry.get("write_as")
        if isinstance(spelling, str) and spelling:
            matches = re.finditer(r"(?<!\w)" + re.escape(spelling) + r"(?!\w)", text, re.IGNORECASE)
            if any(match[0] != spelling for match in matches):
                return True
    return False


def hashtag_fix(
    candidate: CaptionCandidate, policy: Mapping[str, object]
) -> tuple[CaptionCandidate, bool]:
    """Normalize/trim structured tags and remove surplus inline copies too.

    Missing required tags are reported, not invented. Branded/placement prose is
    reported when recognisable, but never overrides the explicit keep-first rule.
    """
    normalized = tuple(tag if tag.startswith("#") else "#" + tag for tag in candidate.hashtags)
    valid = tuple(tag for tag in normalized if _TAG.fullmatch(tag))
    inline = tuple(_TAG.findall(candidate.caption))
    tags = valid + tuple(tag for tag in inline if tag not in valid)
    maximum = policy.get("max")
    minimum = policy.get("min")
    if type(maximum) is int:
        tags = tags[: max(0, maximum)]
    changed = tags != candidate.hashtags
    seen: set[str] = set()

    def trim(match: re.Match[str]) -> str:
        tag = match[0]
        if tag not in tags or tag in seen:
            return ""
        seen.add(tag)
        return tag

    caption = _TAG.sub(trim, candidate.caption)
    changed = changed or caption != candidate.caption
    if type(minimum) is int and len(tags) < minimum:
        changed = True
    branded = strings(policy.get("branded"))
    if branded and not any((tag if tag.startswith("#") else "#" + tag) in tags for tag in branded):
        changed = True
    placement = policy.get("placement")
    if placement == "end" and inline and not candidate.caption.rstrip().endswith(inline[-1]):
        changed = True
    return replace(candidate, caption=caption, hashtags=tags), changed


def emoji_fix(
    candidate: CaptionCandidate, policy: Mapping[str, object]
) -> tuple[CaptionCandidate, bool]:
    allowed = strings(policy.get("allowed"))
    maximum = policy.get("max_per_post")
    count = 0
    removed: list[tuple[int, int]] = []

    def strip(match: re.Match[str]) -> str:
        nonlocal count
        if ("allowed" in policy and match[0] not in allowed) or (
            type(maximum) is int and count >= maximum
        ):
            removed.append(match.span())
            return ""
        count += 1
        return match[0]

    caption = _EMOJI.sub(strip, candidate.caption)

    def sync(text: str) -> str:
        # Keep the hook and CTA in sync when their occurrence in the caption is
        # auto-fixed, rather than turning a soft emoji issue into a hard failure.
        offset = candidate.caption.find(text)
        if offset < 0:
            return text
        for start, end in reversed(removed):
            if offset <= start and end <= offset + len(text):
                text = text[: start - offset] + text[end - offset :]
        return text

    return replace(
        candidate, caption=caption, hook=sync(candidate.hook), cta=sync(candidate.cta)
    ), bool(removed)


def repeated_opening(caption: str, recent: Sequence[str]) -> bool:
    def grams(text: str) -> set[tuple[str, ...]]:
        words = _WORD.findall(text.casefold())
        return {tuple(words[index : index + 4]) for index in range(len(words) - 3)}

    opening = grams(first_sentence(caption))
    recent_grams = set().union(*(grams(line) for line in recent))
    return bool(opening) and len(opening & recent_grams) / len(opening) >= 0.5


def unsupported_numbers(candidate: CaptionCandidate, aliases: Mapping[str, str]) -> bool:
    covered: list[tuple[int, int]] = []
    for claim in candidate.claims_used:
        if claim.fact_id in aliases and claim.text_span:
            covered.extend(
                match.span() for match in re.finditer(re.escape(claim.text_span), candidate.caption)
            )
    return any(
        not any(start <= match.start() and match.end() <= end for start, end in covered)
        for match in _NUMBER.finditer(candidate.caption)
    )


def check_candidate(candidate: CaptionCandidate, ctx: LintContext) -> CandidateLint:
    # Reuse the block renderer's accessor; proposed_keys annotate plain values,
    # not a second, independently unwrapped representation of snapshot fields.
    fields = Context(RenderInput({"fields": ctx.fields}, Selection(platform=ctx.platform)))
    legal = mapping(fields.get("p.constraints.legal"))
    hard: list[Issue] = []
    soft: list[Issue] = []
    fixed, hashtags_changed = hashtag_fix(candidate, mapping(fields.get("s5.hashtags")))
    fixed, emoji_changed = emoji_fix(fixed, mapping(fields.get("s5.style.emoji")))
    fixed = replace(fixed, char_count=len(fixed.caption))
    # Hard guards inspect both sides of auto-fixes: stripping an emoji must not
    # erase a banned phrase/number or introduce an unchecked hard failure.
    texts = (candidate.caption, fixed.caption)
    forbidden = strings(fields.get("s5.claims.forbidden")) + strings(legal.get("forbidden_claims"))
    if any(
        banned_items({"caption": text}, strings(fields.get("s5.vocab.banned")))
        or any(phrase_present(text, phrase) for phrase in forbidden)
        for text in texts
    ):
        hard.append(Issue("banned_phrase", "Remove banned words or forbidden claims."))
    for limits in records(fields.get("s5.length.per_channel")):
        if limits.get("platform") != ctx.platform:
            continue
        minimum, maximum = limits.get("min_chars"), limits.get("max_chars")
        if (type(minimum) is int and fixed.char_count < minimum) or (
            type(maximum) is int and fixed.char_count > maximum
        ):
            hard.append(Issue("length", "Keep the caption within the platform character range."))
            break
    if hashtags_changed:
        soft.append(
            Issue("hashtags", "Normalize hashtags and follow the configured count and style.")
        )
    if emoji_changed:
        soft.append(Issue("emoji", "Removed emoji outside the allowed set or count."))
    if any(brand_incorrect(text, fields) for text in texts):
        hard.append(Issue("brand_spelling", "Use the exact approved brand and glossary spellings."))
    if any(
        disclaimer.casefold() not in fixed.caption.casefold()
        for disclaimer in strings(legal.get("disclaimers"))
    ):
        hard.append(Issue("disclaimer", "Include every required disclaimer verbatim."))
    if any(
        phrase_present(text, topic)
        for text in texts
        for topic in strings(fields.get("s5.topics.avoid"))
    ):
        hard.append(Issue("banned_topic", "Remove discussion of banned topics."))
    if fixed.language != "en" or not_english({"caption": fixed.caption}):
        hard.append(Issue("not_english", "Write the caption in English and set language to en."))
    hook = normalize(fixed.hook)
    if (
        not hook
        or hook != first_sentence(fixed.caption)
        or len(_SENTENCES.split(hook)) != 1
        or (ctx.cta_required and (not fixed.cta.strip() or fixed.cta not in fixed.caption))
    ):
        hard.append(
            Issue("hook_cta", "Use a single-sentence opening hook and include the required CTA.")
        )
    if repeated_opening(fixed.caption, ctx.recent_first_lines):
        soft.append(Issue("repeated_opening", "Vary the opening from recent posts."))
    if unsupported_numbers(candidate, ctx.fact_aliases) or unsupported_numbers(
        fixed, ctx.fact_aliases
    ):
        hard.append(
            Issue(
                "unsupported_number",
                "Cite every number, price or date with an eligible fact alias and verbatim span.",
            )
        )
    return CandidateLint(candidate.angle_id, tuple(hard), tuple(soft), fixed)
