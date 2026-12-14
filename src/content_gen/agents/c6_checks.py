"""Deterministic claim detection, audit guards and sentence removal (doc 12 C6)."""

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple
from unicodedata import category

from content_gen.agents.c4_checks import (
    _MONTH,
    _NUMBER,
    _PERCENT,
    _URL,
    _VALUE,
    BriefPrice,
    comparison_copy,
    mask_prices,
    normalize,
    offer_terms,
    price_tokens,
    sentence_ranges,
)
from content_gen.agents.caption_types import CaptionCandidate, ClaimUse
from content_gen.prompts.blocks.core import records
from content_gen.prompts.untrusted import wrap_untrusted


@dataclass(frozen=True, slots=True)
class DetectedSpan:
    span: str
    start: int
    end: int
    type: str


_DATE = re.compile(rf"\b{_MONTH}\b|\bQ[1-4]\b|[/:]", re.I)
_ORDINAL = (
    r"(?:(?:twenty|thirty)[ -])?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
    r"|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
    r"nineteenth|twentieth|thirtieth"
)
_TIME = re.compile(
    rf"\b(?:{_MONTH}\s+(?:{_ORDINAL})|since\s+\d{{4}}|in\s+{_VALUE}\s+(?:hours?|days?))\b", re.I
)
_ONE_UNIT = re.compile(
    r"(?:\s+|[-\u2010\u2011])(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|times|x)\b",
    re.I,
)
_KEYWORDS = re.compile(
    r"(?P<comparison>(?<!\w)#1\b|\b(?:(?!(?:rather|other)\b)\w+er\s+than|"
    r"(?:more|less|fewer)(?:\s+[\w-]+)*?\s+than|"
    r"better|faster|cheaper|best|first|only|leading|largest|fastest|cheapest|number\s+one|\w+est)\b)"
    r"|(?P<ownership>\b(?:(?<!\bmy\s)(?<!\bour\s)(?<!\byour\s)(?<!\bits\s)(?<!\bhis\s)(?<!\bher\s)(?<!\btheir\s)owns?|ownership|yours\s+to\s+keep)\b)|(?P<offer>\bfree\b)"
    r"|(?P<guarantee>\b(?:guarantee[ds]?|promise[sd]?|lifetime|unlimited|never|always)\b)"
    r"|(?P<other>\b(?:award-winning|certified|accredited|trusted\s+by|as\s+seen\s+in|"
    r"partnered\s+with|official)\b)",
    re.I,
)
_NOT_SUPERLATIVES = {
    "interest",
    "honest",
    "request",
    "test",
    "guest",
    "west",
    "rest",
    "forest",
    "suggest",
}
_FACTUAL_COMPARISONS = {"#1", "number one", "only", "leading", "cheaper", "cheapest"}


def _factual_comparison(span: str) -> bool:
    """Explicit rankings, price comparisons and "... than" comparisons always need a fact."""
    words = " ".join(span.casefold().split())
    return words in _FACTUAL_COMPARISONS or words.endswith(" than")


def _masked(text: str) -> str:
    return _URL.sub(lambda m: "\x00" * len(m[0]), text)


class AuditText(NamedTuple):
    angle_id: str
    caption: str


type AuditSubject = CaptionCandidate | AuditText


_MISSING_OCCURRENCE = "include every detected occurrence."
_MISSING_PREFIX = f"{_MISSING_OCCURRENCE} Audit the omitted entries from <detected_spans>: "
_MAX_MISSING_ORDINALS = 12
_SAFE_MISSING_OCCURRENCES = re.compile(
    rf"A[123]: {re.escape(_MISSING_PREFIX)}#[1-9][0-9]*(?:, #[1-9][0-9]*)*(?: and more)?\."
)
_ATOMIC_PREFIX = "covers multiple detected spans. Split into "
_CROSSES_SENTENCES = "crosses a sentence boundary; split it per sentence"
_CROSSING_PIECES = ". Use one claim per sentence, with these spans: "
_PIECE_LIMIT = 150
_SAFE_CROSSING_ERROR = re.compile(
    rf"A[1-9]: claim [1-9][0-9]* {re.escape(_CROSSES_SENTENCES)}"
    rf"{re.escape(_CROSSING_PIECES)}<untrusted_document>"
    r"(?:\n#[1-9] [^<>\r\n]{1,150}){2,3}\n</untrusted_document>\."
)
_SAFE_ATOMIC_ERROR = re.compile(
    rf"A[1-9]: claim [1-9][0-9]* (?:{re.escape(_CROSSES_SENTENCES)}"
    rf"|{re.escape(_ATOMIC_PREFIX)}<untrusted_document>"
    r"(?:\n#[1-9][0-9]* [^<>\r\n]{1,80}){2,3}\n</untrusted_document>)\."
)


def safe_audit_error(error: str) -> bool:
    """Allow occurrence diagnostics with bounded, escaped caption excerpts."""
    if len(error) <= 650 and _SAFE_CROSSING_ERROR.fullmatch(error) is not None:
        return True
    return (len(error) <= 180 and _SAFE_MISSING_OCCURRENCES.fullmatch(error) is not None) or (
        len(error) <= 200 and _SAFE_ATOMIC_ERROR.fullmatch(error) is not None
    )


def detect_claim_spans(candidate: AuditSubject) -> tuple[DetectedSpan, ...]:
    text = _masked(candidate.caption)
    prices = price_tokens(text)
    numbers = mask_prices(text, prices)
    hits = [DetectedSpan(m[0], *m.span(), "time") for m in _TIME.finditer(text)]
    hits.extend(DetectedSpan(text[p.start : p.end], p.start, p.end, "price") for p in prices)
    for match in _NUMBER.finditer(numbers):
        # _NUMBER already includes written scales and percentages in the match.
        if match[0].casefold() == "one" and not _ONE_UNIT.match(numbers, match.end()):
            continue
        kind = "time" if _DATE.search(match[0]) else "number"
        hits.append(DetectedSpan(match[0], *match.span(), kind))
    for match in _KEYWORDS.finditer(text):
        word = match[0].casefold()
        if word not in _NOT_SUPERLATIVES and match.lastgroup:
            hits.append(
                DetectedSpan(
                    match[0], *match.span(), "time" if word == "latest" else match.lastgroup
                )
            )
    spans: list[DetectedSpan] = []
    for hit in sorted(hits, key=lambda s: (s.start, -s.end)):
        # 'since 2020', '#1', 'number one' etc. are each one detection.
        if (
            spans
            and hit.end <= spans[-1].end
            and (spans[-1].type == "time" or spans[-1].span.casefold() in {"#1", "number one"})
        ):
            continue
        spans.append(hit)
    return tuple(spans)


type Bounds = tuple[int, int]


def _contains(bounds: Bounds, span: DetectedSpan) -> bool:
    return bounds[0] <= span.start and span.end <= bounds[1]


def _unused(start: int, end: int, used: Sequence[Bounds]) -> bool:
    return not any(a < end and start < b for a, b in used)


def _exact_occurrence(text: str, span: str, used: Sequence[Bounds]) -> Bounds | None:
    if not span.strip():
        return None
    return next(
        (m.span() for m in re.finditer(re.escape(span), text) if _unused(m.start(), m.end(), used)),
        None,
    )


def _surrounding_punctuation(char: str) -> bool:
    # Keep punctuation that can carry meaning in an assertion, including #, % and minus.
    return char.isspace() or char in ".,!?;:…\"'" or category(char) in {"Ps", "Pe", "Pi", "Pf"}


def _alignment(text: str, span: str, used: Sequence[Bounds]) -> Bounds | None:
    start, end = 0, len(span)
    while start < end and _surrounding_punctuation(span[start]):
        start += 1
    while start < end and _surrounding_punctuation(span[end - 1]):
        end -= 1
    core = span[start:end]
    if not core:
        return None

    # A case fold can expand a character. Match only at original character boundaries.
    folded = []
    offsets = {0: 0}
    length = 0
    for index, char in enumerate(text, 1):
        folded.append(char.casefold())
        length += len(folded[-1])
        offsets[length] = index
    before = r"(?<!\w)" if re.match(r"\w", core[0]) else ""
    after = r"(?!\w)" if re.match(r"\w", core[-1]) else ""
    # Look ahead so overlapping occurrences also count toward ambiguity.
    pattern = rf"(?={before}({re.escape(core.casefold())}){after})"
    matches = (
        (offsets[a], offsets[b])
        for match in re.finditer(pattern, "".join(folded))
        for a, b in (match.span(1),)
        if a in offsets and b in offsets and _unused(offsets[a], offsets[b], used)
    )
    first = next(matches, None)
    if first is None or next(matches, None) is not None:
        return None
    # Later consumers have only the rewritten span. Ensure they resolve the same occurrence.
    return first if _exact_occurrence(text, text[first[0] : first[1]], used) == first else None


def _locate(
    text: str, claims: Iterable[Mapping[str, object]], *, align: bool = False
) -> list[Bounds | None]:
    """The wire contract has no offsets. Consume one unused occurrence per row."""
    located: list[Bounds | None] = []
    used: list[Bounds] = []
    for claim in claims:
        span = str(claim["span"])
        occurrence = _exact_occurrence(text, span, used)
        if occurrence is None and align:
            occurrence = _alignment(text, span, used)
        located.append(occurrence)
        if occurrence is not None:
            used.append(occurrence)
    return located


_RANGE_JOIN = re.compile(r"\s*(?:to|-|\u2013)\s*")


def _range_phrase(text: str, bounds: Bounds, hits: Sequence[DetectedSpan]) -> str | None:
    """For a quote whose only detections form one range ('ages 8 to 16' or 'from 20:00 to 22:30'),
    the words from the one before the range to the end of the quote (or the bare time range).
    """
    if len(hits) != 2 or not (
        all(s.type == "number" for s in hits) or all(s.type == "time" for s in hits)
    ):
        return None
    low, high = hits
    if not _RANGE_JOIN.fullmatch(text[low.end : high.start]):
        return None
    before = re.search(r"\w+\W*$", text[bounds[0] : low.start])
    if before is None:
        return (
            text[low.start : bounds[1]].rstrip(" .!?")
            if all(s.type == "time" for s in hits)
            else None
        )
    return text[bounds[0] + before.start() : bounds[1]].rstrip(" .!?")


def _range_in_statement(phrase: str, statement: str, hits: Sequence[DetectedSpan]) -> bool:
    if phrase in statement:
        return True
    if len(hits) == 2 and all(s.type == "time" for s in hits):
        low, high = hits
        normalized_range = f"{low.span.casefold()} to {high.span.casefold()}"
        normalized_stmt = _RANGE_JOIN.sub(" to ", statement.casefold())
        return normalized_range in normalized_stmt
    return False


def _support(claim: Mapping[str, object]) -> object | None:
    """The fact behind a supported ledger claim. Price receipts follow their own rules."""
    if claim.get("verdict") != "supported" or claim.get("type") == "price":
        return None
    return claim.get("fact_id")


def _drop_repeats(
    text: str, claims: Sequence[Mapping[str, object]], located: Sequence[Bounds | None]
) -> list[Mapping[str, object]]:
    """Drop a claim that only repeats text already quoted with the same supporting fact."""
    quoted = [(b, _support(c)) for c, b in zip(claims, located, strict=True) if b is not None]
    kept = []
    for claim, bounds in zip(claims, located, strict=True):
        span, fact = str(claim["span"]), _support(claim)
        if bounds is None and fact is not None and span.strip():
            # Look ahead and ignore case, as alignment does, so no occurrence is missed.
            pattern = rf"(?=(?<!\w)({re.escape(span)})(?!\w))"
            hits = [m.span(1) for m in re.finditer(pattern, text, re.IGNORECASE)]
            if hits and all(
                any(f == fact and b[0] <= start and end <= b[1] for b, f in quoted)
                for start, end in hits
            ):
                continue
        kept.append(claim)
    return kept


def _cta_key(text: str) -> str:
    return re.sub(r"[\s.,!?;:…]+$", "", text.strip()).casefold()


def approved_plain_cta(candidate: CaptionCandidate, wording: str) -> str | None:
    """Return the snapshot CTA if the candidate uses it and it contains no claim markers."""
    cta = candidate.cta
    if not cta or cta not in candidate.caption or not (key := _cta_key(cta)):
        return None
    if key != _cta_key(wording):
        return None
    if (
        detect_claim_spans(AuditText(candidate.angle_id, wording))
        or _NUMBER.search(wording)
        or any(char.isdecimal() for char in wording)
        or offer_terms(wording)
        or re.search(
            r"\b(?:discounts|complimentary|money[-\s]+back|no[-\s]+(?:extra[-\s]+)?(?:charge|cost))\b",
            key,
        )
    ):
        return None
    return cta


def align_claim_spans(
    value: dict[str, object],
    candidates: Mapping[str, AuditSubject],
    approved_ctas: Mapping[str, str],
) -> None:
    """Drop plain CTA rows and store exact caption substrings for the remaining claims."""
    audits = []
    for audit in records(value["audits"]):
        angle = str(audit["candidate"])
        candidate = candidates.get(angle)
        if candidate is None:
            audits.append(audit)
            continue
        text = candidate.caption
        claims = records(audit["claims"])
        if cta := approved_ctas.get(angle):
            key = _cta_key(cta)
            claims = [claim for claim in claims if _cta_key(str(claim["span"])) != key]
        located = _locate(text, claims, align=True)
        aligned = [
            claim if bounds is None else {**claim, "span": text[bounds[0] : bounds[1]]}
            for claim, bounds in zip(claims, located, strict=True)
        ]
        audits.append({**audit, "claims": _drop_repeats(text, aligned, located)})
    value["audits"] = audits


def audited_caption_citations(
    text: str, claims: Sequence[Mapping[str, object]]
) -> tuple[ClaimUse, ...]:
    """Project a final audit's supported ledger citations in caption order."""
    located = [
        (bounds[0], ClaimUse(str(fact_id), str(claim["span"])))
        for claim, bounds in zip(claims, _locate(text, claims), strict=True)
        if bounds is not None
        and claim["verdict"] == "supported"
        and (fact_id := claim.get("fact_id")) is not None
    ]
    return tuple(use for _, use in sorted(located, key=lambda item: item[0]))


def field_citations(
    post: str, projection: str, claims: Sequence[Mapping[str, object]], start: int, length: int
) -> list[ClaimUse] | None:
    """Keep only the supported fact occurrences inside a rewrite's changed field."""
    citations = []
    for claim, bounds in zip(claims, _locate(projection, claims), strict=True):
        if bounds is None or post[bounds[0] : bounds[1]] != claim["span"]:
            return None
        if claim["verdict"] == "supported" and claim.get("fact_id") is not None:
            a, b = max(start, bounds[0]), min(start + length, bounds[1])
            if a < b:
                citations.append(ClaimUse(str(claim["fact_id"]), post[a:b]))
    return citations


def audit_detections(candidate: AuditSubject) -> tuple[DetectedSpan, ...]:
    """Bind a measured comparison to its amount before asking for atomic claims."""
    assertions: list[DetectedSpan] = []
    text = candidate.caption
    for hit in detect_claim_spans(candidate):
        if (
            assertions
            and assertions[-1].type == "number"
            and hit.span.casefold() in {"faster", "better", "cheaper"}
            and text[assertions[-1].end : hit.start].isspace()
        ):
            amount = assertions.pop()
            hit = DetectedSpan(text[amount.start : hit.end], amount.start, hit.end, "number")
        assertions.append(hit)
    return tuple(assertions)


def _atomic_error(label: str, hits: Sequence[tuple[int, DetectedSpan]]) -> str:
    prefix = f"{label} {_ATOMIC_PREFIX}"
    entries = [(f"#{ordinal} ", " ".join(span.span.split())) for ordinal, span in hits[:3]]
    # Leave room for the closing tag and every ordinal in the 200-character repair budget.
    overhead = len(prefix + wrap_untrusted("document", "\n".join(tag for tag, _ in entries)) + ".")
    limit = min(80, (200 - overhead) // len(entries))
    rows = [tag + excerpt[:limit] for tag, excerpt in entries]
    return prefix + wrap_untrusted("document", "\n".join(rows)) + "."


def _crossing_error(label: str, text: str, bounds: Bounds, sentences: Sequence[Bounds]) -> str:
    """Name the exact pieces to quote: a bare "split it" gets the same answer back."""
    pieces = [
        text[max(a, bounds[0]) : min(b, bounds[1])].strip()
        for a, b in sentences
        if a < bounds[1] and bounds[0] < b
    ]
    plain = f"{label} {_CROSSES_SENTENCES}."
    if not 2 <= len(pieces) <= 3 or not all(
        0 < len(piece) <= _PIECE_LIMIT and not set(piece) & set("<>&\r\n") for piece in pieces
    ):
        return plain
    rows = "\n".join(f"#{number} {piece}" for number, piece in enumerate(pieces, 1))
    return plain[:-1] + _CROSSING_PIECES + wrap_untrusted("document", rows) + "."


def _failed_claim(text: str, hit: DetectedSpan, verdict: object) -> dict[str, object]:
    return {
        "span": text[hit.start : hit.end],
        "type": hit.type,
        "verdict": verdict,
        "fact_id": None,
        "fix": "remove",
        "suggested_rewrite": None,
    }


def _repair_failing_claims(
    text: str,
    claims: Sequence[Mapping[str, object]],
    located: Sequence[Bounds | None],
    splits: Mapping[int, list[DetectedSpan]],
    missing: Sequence[DetectedSpan],
) -> list[Mapping[str, object]] | None:
    repaired: list[Mapping[str, object]] = []
    expected = []
    for index, (claim, bounds) in enumerate(zip(claims, located, strict=True), 1):
        if index not in splits:
            repaired.append(claim)
            expected.append(bounds)
            continue
        for hit in splits[index]:
            repaired.append(_failed_claim(text, hit, claim["verdict"]))
            expected.append((hit.start, hit.end))
    for hit in missing:
        repaired.append(_failed_claim(text, hit, "unsupported"))
        expected.append((hit.start, hit.end))
    # Replay every occurrence because the audit carries spans without offsets.
    return repaired if _locate(text, repaired) == expected else None


def audit_errors(
    value: dict[str, object],
    candidates: Mapping[str, AuditSubject],
    detected: Mapping[str, tuple[DetectedSpan, ...]],
    aliases: Mapping[str, str],
    prices: Sequence[BriefPrice] = (),
    rejected: frozenset[str] = frozenset(),
    *,
    include_missing_ordinals: bool = False,
    split_failing_atomic: bool = False,
    missing_rejections: set[str] | None = None,
) -> list[str]:
    """Validate audits and optionally collect candidates rejected for omissions after repair."""
    audits = records(value["audits"])
    if sorted(str(a["candidate"]) for a in audits) != sorted(candidates):
        return ["Return one audit for each supplied candidate."]
    errors: list[str] = []
    repaired: dict[str, Mapping[str, object]] = {}
    filled: set[str] = set()
    for audit in audits:
        angle = str(audit["candidate"])
        if angle in rejected:
            continue
        error_count = len(errors)
        text = candidates[angle].caption
        sentences = sentence_ranges(text)
        claims = records(audit["claims"])
        located = _locate(text, claims)
        splits: dict[int, list[DetectedSpan]] = {}
        covered: set[DetectedSpan] = set()
        for index, (claim, bounds) in enumerate(zip(claims, located, strict=True), 1):
            price_hits = []
            if bounds is None:
                errors.append(f"{angle}: use a verbatim, unused occurrence for each claim.")
            else:
                hits = [(i, s) for i, s in enumerate(detected[angle], 1) if _contains(bounds, s)]
                crosses = not any(a <= bounds[0] and bounds[1] <= b for a, b in sentences)
                if split_failing_atomic and hits and (len(hits) > 1 or crosses) and failing(claim):
                    splits[index] = [s for _, s in hits]
                else:
                    label = f"{angle}: claim {index}"
                    # One supported range may stay whole; final_audit requires its fact
                    # to state it in the same words.
                    is_range = _support(claim) is not None and _range_phrase(
                        candidates[angle].caption, bounds, [s for _, s in hits]
                    )
                    if len(hits) > 1 and not is_range:
                        errors.append(_atomic_error(label, hits))
                    if crosses:
                        errors.append(_crossing_error(label, text, bounds, sentences))
                covered.update(s for _, s in hits)
                price_hits = [
                    s
                    for s in detected[angle]
                    if s.type == "price" and bounds[0] < s.end and s.start < bounds[1]
                ]
            if claim["type"] == "price":
                if invalid_price_claim(claim, prices) or (
                    claim["verdict"] == "supported"
                    and (bounds is None or not any(_contains(bounds, s) for s in price_hits))
                ):
                    errors.append(f"{angle}: use the matching brief price index without a fact ID.")
                continue
            fact = claim["fact_id"]
            if price_hits and (fact is not None or claim["verdict"] in ("supported", "belief_ok")):
                errors.append(f"{angle}: a price requires support from the brief prices.")
                continue
            if (fact is not None and fact not in aliases) or (
                fact is None and claim["verdict"] == "supported"
            ):
                errors.append(f"{angle}: use a displayed fact alias for support.")
        missing = [(i, span) for i, span in enumerate(detected[angle], 1) if span not in covered]
        fill_missing = missing_rejections is not None and len(errors) == error_count
        if missing and not fill_missing:
            error = f"{angle}: {_MISSING_OCCURRENCE}"
            if include_missing_ordinals:
                ordinals = ", ".join(f"#{i}" for i, _ in missing[:_MAX_MISSING_ORDINALS])
                suffix = " and more" if len(missing) > _MAX_MISSING_ORDINALS else ""
                error = f"{angle}: {_MISSING_PREFIX}{ordinals}{suffix}."
            errors.append(error)
        omitted = [span for _, span in missing] if fill_missing else []
        if splits or omitted:
            repaired_claims = _repair_failing_claims(text, claims, located, splits, omitted)
            if repaired_claims is None:
                errors.append(f"{angle}: use a verbatim, unused occurrence for each claim.")
            else:
                repaired[angle] = {**audit, "claims": repaired_claims, "pass": False}
                if omitted:
                    filled.add(angle)
    if not errors and repaired:
        replacement = {
            **value,
            "audits": [repaired.get(str(audit["candidate"]), audit) for audit in audits],
        }
        errors = audit_errors(replacement, candidates, detected, aliases, prices, rejected)
        if not errors:
            value.update(replacement)
            if missing_rejections is not None:
                missing_rejections.update(filled)
    return errors


def invalid_price_claim(claim: Mapping[str, object], prices: Sequence[BriefPrice]) -> bool:
    """Price claims may cite a matching brief entry or report missing support."""
    if claim.get("verdict") in ("unsupported", "partial"):
        return claim.get("fact_id") is not None or "price_index" in claim
    index = claim.get("price_index")
    if (
        claim.get("verdict") != "supported"
        or "fact_id" in claim
        or type(index) is not int
        or not 0 <= index < len(prices)
    ):
        return True
    tokens = price_tokens(str(claim.get("span", "")))
    return len(tokens) != 1 or not tokens[0].matches(prices[index])


# Keep amount and unit together. In particular a bare '12' in one row
# cannot substantiate '12 offices' unless the following unit agrees too.
_QUANTITY = re.compile(rf"{_VALUE}", re.I)
_UNIT = re.compile(r"(?:\s+|[-\u2010\u2011])([\w-]+)")
_RATE = re.compile(r"\s*(?:/|per\s+)\s*([\w-]+)", re.I)


def _measures(text: str, bounds: Bounds) -> set[str]:
    text = _masked(text)
    keys: set[str] = set()
    for pattern in (_NUMBER, _TIME):
        for match in pattern.finditer(text):
            if not (bounds[0] <= match.start() and match.end() <= bounds[1]):
                continue
            raw = match[0]
            suffix = text[match.end() :]
            if (
                _QUANTITY.fullmatch(raw)
                and not _RATE.match(suffix)
                and (unit := _UNIT.match(suffix))
            ):
                raw += " " + unit[1]
                suffix = suffix[unit.end() :]
            if rate := _RATE.match(suffix):
                raw += "/" + rate[1]
            if match.start() and text[match.start() - 1] in "+-\u2212":
                raw = text[match.start() - 1] + raw
            key = normalize(comparison_copy(raw).casefold())
            key = re.sub(r"(?<=\d),(?=\d{3}\b)", "", key)
            key = re.sub(rf"\s*{_PERCENT}", "%", key)
            key = re.sub(r"([$€£¥₹₽₩])\s+", r"\1", key)
            keys.add(key)
    return keys


class CaptionAudit(dict[str, object]):
    """Contract audit with a local receipt, never a model-supplied hash or wire field."""

    def __init__(
        self, candidate: AuditSubject, claims: list[dict[str, object]], *, rejected: bool = False
    ) -> None:
        super().__init__(
            {
                "candidate": candidate.angle_id,
                "claims": claims,
                "pass": not rejected and not any(map(failing, claims)),
            }
        )
        self.caption_hash = (
            hashlib.sha256(candidate.caption.encode()).digest() if self["pass"] else None
        )


def rejected_audit(candidate: AuditSubject, detected: Sequence[DetectedSpan]) -> CaptionAudit:
    return CaptionAudit(
        candidate,
        [_failed_claim(candidate.caption, span, "unsupported") for span in detected],
        rejected=True,
    )


def assert_displayable(candidate: CaptionCandidate, audit: Mapping[str, object]) -> None:
    """Graph #65: require a passing C6 audit of the exact text about to be shown."""
    if (
        not isinstance(audit, CaptionAudit)
        or audit["candidate"] != candidate.angle_id
        or audit["pass"] is not True
        or audit.caption_hash != hashlib.sha256(candidate.caption.encode()).digest()
    ):
        raise ValueError("Caption requires a passing audit of its current text")


def final_audit(
    audit: Mapping[str, object],
    candidate: AuditSubject,
    detected: tuple[DetectedSpan, ...],
    public: Mapping[str, str],
    statements: Mapping[str, str],
) -> CaptionAudit:
    claims = [dict(c) for c in records(audit["claims"])]
    for claim, bounds in zip(claims, _locate(candidate.caption, claims), strict=True):
        if bounds is None:
            raise ValueError("Unlocated claim after semantic validation")
        if claim["type"] == "price":
            continue  # The semantic validator already checked the brief-price receipt.
        real_id = public.get(str(claim["fact_id"]))
        claim["fact_id"] = real_id
        if claim["verdict"] == "supported":
            statement = statements.get(real_id) if real_id is not None else None
            inside = [s for s in detected if _contains(bounds, s)]
            phrase = _range_phrase(candidate.caption, bounds, inside) if len(inside) > 1 else None
            if (
                statement is not None
                and _measures(candidate.caption, bounds)
                <= _measures(statement, (0, len(statement)))
                # Matching sets of numbers do not show that a range means the same thing.
                and (phrase is None or _range_in_statement(phrase, statement, inside))
            ):
                continue
        # The auditor uses context to distinguish reader advice from business comparisons.
        elif claim["verdict"] != "belief_ok" or not any(
            _contains(bounds, s) and (s.type != "comparison" or _factual_comparison(s.span))
            for s in detected
        ):
            continue
        claim.update(verdict="unsupported", fact_id=None, fix="remove")
    return CaptionAudit(candidate, claims)


def failing(claim: Mapping[str, object]) -> bool:
    return claim["verdict"] in ("unsupported", "partial")


@dataclass(frozen=True, slots=True)
class RemovalResult:
    candidate: CaptionCandidate | None
    warnings: tuple[str, ...]
    requires_reaudit: bool


def remove_failed_claims(
    candidate: CaptionCandidate, audit: Mapping[str, object], *, cta_required: bool = True
) -> RemovalResult:
    """Return an edit, not displayable copy. Graph #65 must re-run audit_claims
    and call assert_displayable before showing an edited caption.
    """
    if audit["candidate"] != candidate.angle_id:
        raise ValueError("Audit belongs to a different candidate")
    text = candidate.caption
    claims = records(audit["claims"])
    failed = list(dict.fromkeys(str(c["span"]) for c in claims if failing(c)))
    warnings = tuple(
        f"removed unsupported claim from {candidate.angle_id}: {span[:80]}" for span in failed
    )
    dropped = RemovalResult(None, warnings, False)
    sentences = sentence_ranges(text)
    removed: set[int] = set()
    for claim, bounds in zip(claims, _locate(text, claims), strict=True):
        if bounds is None:
            return dropped
        if failing(claim):
            sentence = next(
                (i for i, (a, b) in enumerate(sentences) if a <= bounds[0] and bounds[1] <= b), None
            )
            if not sentence or str(claim["span"]) in candidate.hook:
                return dropped
            # A lowercase continuation or an ellipsis is not a reliable cut,
            # even when a punctuation/whitespace boundary was found.
            for i in (sentence, sentence + 1):
                if i < len(sentences) and (
                    text[sentences[i][0]].islower() or text[: sentences[i - 1][1]].endswith("..")
                ):
                    return dropped
            removed.add(sentence)
    # Keep each surviving sentence with its own leading whitespace.
    remaining = "".join(
        text[sentences[i - 1][1] if i else 0 : end]
        for i, (_, end) in enumerate(sentences)
        if i not in removed
    ).strip()
    if not remaining or normalize(candidate.hook) != normalize(
        text[sentences[0][0] : sentences[0][1]]
    ):
        return dropped
    cta, cta_id = candidate.cta, candidate.cta_id
    if cta and (cta not in remaining or any(s in cta for s in failed)):
        if cta_required:
            return dropped
        cta, cta_id = "", ""
    uses = tuple(
        c for c in candidate.claims_used if c.text_span.strip() and c.text_span in remaining
    )
    fixed = replace(
        candidate,
        caption=remaining,
        char_count=len(remaining),
        claims_used=uses,
        cta=cta,
        cta_id=cta_id,
    )
    cited = [m.span() for c in uses for m in re.finditer(re.escape(c.text_span), remaining)]
    if any(
        not any(_contains(r, span) for r in cited)
        for span in detect_claim_spans(fixed)
        if span.type in ("number", "time") and span.span.casefold() != "latest"
    ):
        return dropped
    return RemovalResult(fixed, warnings, fixed != candidate)
