"""Deterministic C4 checks; semantic coverage remains C5/C6's responsibility.

Forbidden claims/topics use literal phrases or all distinctive content words in
one sentence. This intentionally does not attempt paraphrase understanding.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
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
    "hashtag_placement",
    "emoji",
    "brand_spelling",
    "disclaimer",
    "banned_topic",
    "not_english",
    "hook_cta",
    "near_duplicate",
    "repeated_opening",
    "unsupported_number",
    "invalid_citation",
]

# The doc 12 C4 table order is also the revision instruction order.
ISSUE_ORDER: tuple[IssueCode, ...] = (
    "banned_phrase",
    "length",
    "hashtags",
    "hashtag_placement",
    "emoji",
    "brand_spelling",
    "disclaimer",
    "banned_topic",
    "not_english",
    "hook_cta",
    "near_duplicate",
    "repeated_opening",
    "unsupported_number",
    "invalid_citation",
)


@dataclass(frozen=True)
class BriefPrice:
    item: str
    amount: Decimal
    currency: str


def brief_prices(brief: Mapping[str, object]) -> tuple[BriefPrice, ...]:
    return tuple(
        BriefPrice(str(row["item"]), Decimal(str(row["amount"])), str(row["currency"]))
        for row in records(brief.get("prices"))
    )


@dataclass(frozen=True)
class PriceToken:
    start: int
    end: int
    amount: Decimal | None
    currency: str

    def matches(self, price: BriefPrice) -> bool:
        return self.amount == price.amount and self.currency == price.currency


@dataclass(frozen=True)
class LintContext:
    fields: Mapping[str, object]
    platform: str
    cta_required: bool
    recent_first_lines: Sequence[str]
    fact_ids: frozenset[str]  # Eligible real IDs, after C3 resolves display aliases.
    prices: tuple[BriefPrice, ...] = ()

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, object],
        *,
        platform: str,
        cta_required: bool,
        fact_ids: frozenset[str],
        prices: tuple[BriefPrice, ...] = (),
    ) -> LintContext:
        return cls(
            fields=mapping(snapshot.get("fields")),
            platform=platform,
            cta_required=cta_required,
            recent_first_lines=[
                str(post["first_line"]) for post in records(snapshot.get("recent_posts"))
            ],
            fact_ids=fact_ids,
            prices=prices,
        )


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
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_COMPARISON_MAP = str.maketrans(
    {
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad", "-"),
        **dict.fromkeys("\u200b\u200c\u200d\u2060\ufeff", ""),
    }
)
# Extended_Pictographic-ish ranges, regional flags, keycaps and joined sequences.
_PICTOGRAPH = (
    r"[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF"
    r"\u2B00-\u2BFF\u00A9\u00AE\u203C\u2049\u2122\u2139\u3030\u303D\u3297\u3299]"
)
_EMOJI_BASE = rf"(?:[0-9#*]\ufe0f?\u20e3|{_PICTOGRAPH}[\ufe0e\ufe0f]?[\U0001F3FB-\U0001F3FF]?)"
_EMOJI = re.compile(rf"[\U0001F1E6-\U0001F1FF]{{2}}|{_EMOJI_BASE}(?:\u200d{_EMOJI_BASE})*")
_SENTENCES = re.compile(r"""(?<=[.!?])[\u201d"\u2019')]*(\s+)""")
_ABBREVIATION = re.compile(
    r"(?:\b(?i:e\.g\.|i\.e\.|etc\.|vs\.|Mr\.|Dr\.|Inc\.|Ltd\.|Co\.|Corp\.)|\b[A-Z]\.)$"
)
_WORD = re.compile(r"[^\W\d_]+")
_OFFER = re.compile(r"#\d+\b|[^\W_]+")
_OFFER_VOCAB = (
    "free discount off sale deal save guarantee guaranteed best cheapest fastest only new win "
    "prize limited exclusive certified award #1"
)
_OFFER_TERMS = frozenset(_OFFER_VOCAB.split())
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
_DIGITS = r"\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th|[kmbt])?"
_CURRENCY = r"(?:[$€£¥₹₽₩]|\b(?:USD|EUR|GBP|EGP|AED|SAR|CAD|AUD|JPY|CNY|INR)\b)"
_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety)"
)
_SCALE = r"(?:hundred|thousand|million|billion|trillion)"
_WRITTEN = rf"{_NUMBER_WORD}(?:[ -]+(?:and[ -]+)?(?:{_NUMBER_WORD}|{_SCALE}))*"
_VALUE = rf"(?:{_DIGITS}(?:\s+{_SCALE})?|{_WRITTEN})"
_PERCENT = r"(?:%|percent\b|per\s+cent\b)"
_CLOCK = r"(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*(?:a\.?m\.?|p\.?m\.?))?"
_NUMBER = re.compile(
    # Longer expressions precede their numeric parts; the final boundary also
    # prevents backtracking into the leading '1' of an uncovered '1.3k'.
    rf"(?:{_CURRENCY}(?:\s*{_VALUE})?|(?<!\w)(?:"
    rf"Q[1-4](?:\s+\d{{4}})?|{_CLOCK}|\d+(?:\s*/\s*\d+){{1,2}}|"
    rf"{_MONTH}\s+{_DIGITS}(?:,?\s+\d{{4}})?|"
    rf"{_DIGITS}\s+(?:of\s+)?{_MONTH}(?:,?\s+\d{{4}})?|"
    rf"{_VALUE}(?:\s*(?:{_PERCENT}|{_CURRENCY}))?))(?!\w|[.,]\d)",
    re.IGNORECASE,
)
_ONE_RATIO = re.compile(rf"\s+(?:in|of)\s+{_VALUE}(?!\w|[.,]\d)", re.IGNORECASE)

# ISO 4217 codes and the common shorthand used in English captions.
_CURRENCY_CODES = (
    "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BOV BRL "
    "BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUP CVE CZK DJF DKK "
    "DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR "
    "ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD "
    "LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK "
    "NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD "
    "SHP SLE SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD "
    "USN UYI UYU UYW UZS VED VES VND VUV WST XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF "
    "XPD XPF XPT XSU XTS XUA XXX YER ZAR ZMW ZWG"
)
# Spellings commonly used in release-one English copy share the symbol conventions.
_CURRENCY_NAMES = {
    spelling: iso
    for name, iso in (
        ("DOLLAR", "USD"),
        ("US DOLLAR", "USD"),
        ("CANADIAN DOLLAR", "CAD"),
        ("AUSTRALIAN DOLLAR", "AUD"),
        ("EGYPTIAN POUND", "EGP"),
        ("BRITISH POUND", "GBP"),
        ("EURO", "EUR"),
    )
    for spelling in (name, name + "S")
}
_CURRENCY_ALIASES = {
    "LE": "EGP",
    "E£": "EGP",
    "$": "USD",
    "US$": "USD",
    "C$": "CAD",
    "A$": "AUD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₹": "INR",
    "₽": "RUB",
    "₩": "KRW",
}
# Some codes are also everyday words. Require their uppercase spelling.
_WORD_CODES = {"ALL", "ANG", "BAM", "BOB", "CUP", "GEL", "MAD", "MOP", "PEN", "TOP", "TRY"}
_PRICE_NAMES = "|".join(
    re.escape(name) for name in sorted(_CURRENCY_NAMES, key=lambda name: (-len(name), name))
)
_PRICE_CURRENCY = "|".join(
    re.escape(code) if code in _WORD_CODES else f"(?i:{re.escape(code)})"
    for code in sorted(
        (*_CURRENCY_CODES.split(), *_CURRENCY_ALIASES), key=lambda code: (-len(code), code)
    )
)
_PRICE_AMOUNT = rf"[+\-\u2212]?(?:(?i:{_VALUE})|\.\d+)"
_PRICE = re.compile(
    rf"(?<![\w.,])(?:(?P<sign>[+\-\u2212]?)(?P<prefix>{_PRICE_CURRENCY})"
    rf"[^\S\r\n]*(?P<after>{_PRICE_AMOUNT})"
    rf"|(?P<before>{_PRICE_AMOUNT})(?:[^\S\r\n]*(?P<suffix>{_PRICE_CURRENCY})"
    rf"|(?:[^\S\r\n]*|[-\u2010\u2011])(?P<name>(?i:{_PRICE_NAMES}))))(?!\w|[.,]\d)"
)


def price_tokens(text: str) -> tuple[PriceToken, ...]:
    """Read literal currency amounts while keeping offsets into the original text."""
    tokens = []
    for match in _PRICE.finditer(_URL.sub(lambda m: "\x00" * len(m[0]), text)):
        currency = (match["prefix"] or match["suffix"] or match["name"]).upper()
        iso = _CURRENCY_NAMES.get(currency, _CURRENCY_ALIASES.get(currency, currency))
        value = (match["sign"] or "") + (match["after"] or match["before"])
        amount: Decimal | None
        try:
            amount = Decimal(value.replace(",", "").replace("\u2212", "-"))
        except InvalidOperation:
            # Spelled or abbreviated amounts cannot prove a literal brief price.
            amount = None
        tokens.append(PriceToken(match.start(), match.end(), amount, iso))
    return tuple(tokens)


def mask_prices(text: str, prices: Sequence[PriceToken]) -> str:
    parts: list[str] = []
    end = 0
    for price in prices:
        parts.extend((text[end : price.start], "\x00" * (price.end - price.start)))
        end = price.end
    return "".join((*parts, text[end:]))


def normalize(text: str) -> str:
    return " ".join(text.split())


def comparison_copy(text: str) -> str:
    """Comparison-only canonical form; never rewrite the returned caption."""
    return unicodedata.normalize("NFKC", text).translate(_COMPARISON_MAP)


def without_urls(text: str) -> str:
    """Mask URLs without shifting offsets used for citation coverage/tag edits."""
    return _URL.sub(lambda match: " " * len(match[0]), text)


def offer_terms(text: str) -> frozenset[str]:
    return _OFFER_TERMS.intersection(_OFFER.findall(text.casefold()))


def sentence_ranges(text: str) -> tuple[tuple[int, int], ...]:
    """Sentence boundaries in the original copy (no whitespace normalization)."""
    ranges: list[tuple[int, int]] = []
    start = 0
    for boundary in _SENTENCES.finditer(text):
        if not _ABBREVIATION.search(text[: boundary.start()]):
            ranges.append((start, boundary.start(1)))
            start = boundary.end()
    if start < len(text) or not ranges:
        ranges.append((start, len(text)))
    return tuple(ranges)


def sentences(text: str) -> tuple[str, ...]:
    text = normalize(text)
    return tuple(text[start:end] for start, end in sentence_ranges(text))


def first_sentence(text: str) -> str:
    return sentences(text)[0]


def normalize_hook(caption: str, hook: str) -> str:
    """Derive the hook from the caption's single-sentence opening.

    The hook must equal the first sentence (hook_cta), so the model's own hook
    field is metadata only: deriving it never edits copy (#91). A multi-sentence
    or empty opening keeps the model's hook, so the hook rule still fails.
    """
    opening = first_sentence(caption)
    if not opening or len(sentences(opening)) != 1:
        return hook
    return opening


def hook_cta_valid(caption: str, hook: str, cta: str | None, *, cta_required: bool) -> bool:
    hook = normalize(hook)
    return bool(
        hook
        and hook == first_sentence(caption)
        and len(sentences(hook)) == 1
        and (not cta_required or (cta and cta.strip() and cta in caption))
    )


def content_words(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.casefold()) if len(word) >= 4 and word not in _STOP}


def phrase_present(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    # A hyphen can join the words of a banned phrase just as whitespace can.
    text = comparison_copy(text).replace("-", " ")
    phrase = comparison_copy(phrase).replace("-", " ")
    if banned_items({"caption": text}, [phrase]):
        return True
    words = content_words(phrase)
    return bool(words) and any(words <= content_words(sentence) for sentence in sentences(text))


def brand_incorrect(text: str, fields: Context) -> bool:
    for variant in records(fields.get("p.name.variants")):
        spelling = variant.get("spelling")
        spelling = comparison_copy(spelling) if isinstance(spelling, str) else spelling
        if (
            variant.get("allowed") is False
            and isinstance(spelling, str)
            and spelling
            and re.search(r"(?<!\w)" + re.escape(spelling) + r"(?!\w)", text)
        ):
            return True
    for entry in records(fields.get("p.name.glossary")):
        spelling = entry.get("write_as")
        spelling = comparison_copy(spelling) if isinstance(spelling, str) else spelling
        if isinstance(spelling, str) and spelling:
            matches = re.finditer(r"(?<!\w)" + re.escape(spelling) + r"(?!\w)", text, re.IGNORECASE)
            if any(match[0] != spelling for match in matches):
                return True
    return False


def hashtag_fix(
    candidate: CaptionCandidate, policy: Mapping[str, object]
) -> tuple[CaptionCandidate, bool]:
    """Normalize/trim structured tags and remove surplus inline copies too.

    Missing required tags are reported, not invented. Recognisable branded-tag
    requirements never override the explicit keep-first rule. Placement is a
    separate check so every inline occurrence is inspected.
    """
    normalized = tuple(tag if tag.startswith("#") else "#" + tag for tag in candidate.hashtags)
    valid = tuple(tag for tag in normalized if _TAG.fullmatch(tag))
    inline = tuple(_TAG.findall(without_urls(candidate.caption)))
    urls = tuple(match.span() for match in _URL.finditer(candidate.caption))
    tags = valid + tuple(tag for tag in inline if tag not in valid)
    maximum = policy.get("max")
    minimum = policy.get("min")
    if type(maximum) is int:
        tags = tags[: max(0, maximum)]
    changed = tags != candidate.hashtags
    seen: set[str] = set()

    def trim(match: re.Match[str]) -> str:
        if any(start <= match.start() < end for start, end in urls):
            return match[0]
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
    return replace(candidate, caption=caption, hashtags=tags), changed


def misplaced_hashtags(caption: str, policy: Mapping[str, object]) -> bool:
    placement = policy.get("placement")
    if not isinstance(placement, str) or normalize(placement).casefold() not in (
        "last line",
        "end",
        "end of caption",
    ):
        return False
    # The final nonempty line is the final line of the post; trailing whitespace
    # is not prose. A URL fragment is never an inline hashtag.
    prose = without_urls(caption.rstrip())
    final_line = prose.rfind("\n") + 1
    return any(match.start() < final_line for match in _TAG.finditer(prose))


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
        candidate,
        caption=caption,
        hook=sync(candidate.hook),
        cta=sync(candidate.cta) if candidate.cta is not None else None,
    ), bool(removed)


def repeated_opening(caption: str, recent: Sequence[str]) -> bool:
    def grams(text: str) -> set[tuple[str, ...]]:
        words = _WORD.findall(text.casefold())
        return {tuple(words[index : index + 4]) for index in range(len(words) - 3)}

    opening = grams(first_sentence(caption))
    recent_grams = set().union(*(grams(line) for line in recent))
    return bool(opening) and len(opening & recent_grams) / len(opening) >= 0.5


def unsupported_numbers(
    candidate: CaptionCandidate, fact_ids: frozenset[str], brief_prices: Sequence[BriefPrice] = ()
) -> bool:
    prices = price_tokens(candidate.caption)
    if any(not any(token.matches(price) for price in brief_prices) for token in prices):
        return True
    covered: list[tuple[int, int]] = []
    for claim in candidate.claims_used:
        if claim.fact_id in fact_ids and claim.text_span:
            covered.extend(
                match.span() for match in re.finditer(re.escape(claim.text_span), candidate.caption)
            )
    prose = mask_prices(without_urls(candidate.caption), prices)
    # Compounds and units are already part of the match. A bare "one" is
    # numeric only when the following words supply a ratio denominator.
    return any(
        (match[0].lower() != "one" or _ONE_RATIO.match(prose, match.end()))
        and not any(start <= match.start() and match.end() <= end for start, end in covered)
        for match in _NUMBER.finditer(prose)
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
    fixed = replace(
        fixed, hook=normalize_hook(fixed.caption, fixed.hook), char_count=len(fixed.caption)
    )
    # Hard guards inspect both sides of auto-fixes: stripping an emoji must not
    # erase a banned phrase/number or introduce an unchecked hard failure.
    texts = (comparison_copy(candidate.caption), comparison_copy(fixed.caption))
    forbidden = strings(fields.get("s5.claims.forbidden")) + strings(legal.get("forbidden_claims"))
    if any(
        banned_items(
            {"caption": text.replace("-", " ")},
            [
                comparison_copy(item).replace("-", " ")
                for item in strings(fields.get("s5.vocab.banned"))
            ],
        )
        or any(phrase_present(text, phrase) for phrase in forbidden)
        for text in texts
    ):
        hard.append(Issue("banned_phrase", "Remove banned words or forbidden claims."))
    for limits in records(fields.get("s5.length.per_channel")):
        if limits.get("platform") != ctx.platform:
            continue
        minimum, maximum = limits.get("min_chars"), limits.get("max_chars")
        if type(minimum) is int and fixed.char_count < minimum:
            hard.append(Issue("length", f"Expand the caption to at least {minimum} characters."))
            break
        if type(maximum) is int and fixed.char_count > maximum:
            hard.append(Issue("length", f"Shorten the caption to at most {maximum} characters."))
            break
    if hashtags_changed:
        soft.append(
            Issue("hashtags", "Normalize hashtags and follow the configured count and style.")
        )
    if misplaced_hashtags(candidate.caption, mapping(fields.get("s5.hashtags"))):
        soft.append(Issue("hashtag_placement", "Keep every inline hashtag on the final line."))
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
    if not hook_cta_valid(fixed.caption, fixed.hook, fixed.cta, cta_required=ctx.cta_required):
        hard.append(
            Issue("hook_cta", "Use a single-sentence opening hook and include the required CTA.")
        )
    if repeated_opening(fixed.caption, ctx.recent_first_lines):
        soft.append(Issue("repeated_opening", "Vary the opening from recent posts."))
    if any(unsupported_numbers(item, ctx.fact_ids, ctx.prices) for item in (candidate, fixed)):
        hard.append(
            Issue(
                "unsupported_number",
                "Omit unsupported numbers and dates, including written-out counts. Cite retained "
                "numbers and dates with an eligible fact alias and verbatim span. Use only prices "
                "from the brief.",
            )
        )
    cited_prices = any(price_tokens(claim.text_span) for claim in candidate.claims_used)
    if cited_prices or any(
        claim.fact_id not in ctx.fact_ids
        or not claim.text_span.strip()
        or claim.text_span not in text
        for claim in candidate.claims_used
        for text in (candidate.caption, fixed.caption)
    ):
        hard.append(
            Issue(
                "invalid_citation",
                "Cite only facts with a known fact alias and a nonempty verbatim caption span.",
            )
        )
    return CandidateLint(candidate.angle_id, tuple(hard), tuple(soft), fixed)
