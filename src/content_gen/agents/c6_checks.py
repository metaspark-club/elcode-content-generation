"""Deterministic claim detection, audit guards and sentence removal (doc 12 C6)."""

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from content_gen.agents.c4_checks import _ABBREVIATION, _MONTH, _NUMBER, _SENTENCES, _URL
from content_gen.agents.caption_types import CaptionCandidate
from content_gen.prompts.blocks.core import records


@dataclass(frozen=True, slots=True)
class DetectedSpan:
    span: str
    start: int
    end: int
    type: str


_DATE = re.compile(rf"\b{_MONTH}\b|\bQ[1-4]\b|/", re.I)
_KEYWORDS = re.compile(
    r"(?P<comparison>(?<!\w)#1\b|\b(?:\w+er\s+than|(?:more|less|fewer)(?:\s+[\w-]+)*?\s+than|"
    r"better|faster|cheaper|best|first|only|leading|largest|fastest|cheapest|number\s+one|\w+est)\b)"
    r"|(?P<ownership>\b(?:owns?|ownership|yours\s+to\s+keep)\b)|(?P<offer>\bfree\b)"
    r"|(?P<guarantee>\b(?:guarantee[ds]?|promise[sd]?)\b)",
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


def detect_claim_spans(candidate: CaptionCandidate) -> tuple[DetectedSpan, ...]:
    # A non-word, non-space mask keeps offsets without joining the two sides
    # of a URL into a synthetic multiword claim.
    text = _URL.sub(lambda m: "\x00" * len(m[0]), candidate.caption)
    spans: list[DetectedSpan] = []
    for match in _NUMBER.finditer(text):
        kind = "time" if _DATE.search(match[0]) else "number"
        spans.append(DetectedSpan(match[0], *match.span(), kind))
    for match in _KEYWORDS.finditer(text):
        word = match[0].casefold()
        if word not in _NOT_SUPERLATIVES and match.lastgroup:
            spans.append(
                DetectedSpan(
                    candidate.caption[match.start() : match.end()],
                    *match.span(),
                    "time" if word == "latest" else match.lastgroup,
                )
            )
    return tuple(sorted(spans, key=lambda s: (s.start, -s.end)))


def _occurrences(caption: str, spans: Iterable[str]) -> Iterator[tuple[int, int]]:
    for span in spans:
        if span.strip():
            for match in re.finditer(re.escape(span), caption):
                yield match.span()


def _covered(span: DetectedSpan, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(start <= span.start and span.end <= end for start, end in ranges)


def audit_errors(
    value: dict[str, object],
    candidates: Mapping[str, CaptionCandidate],
    detected: Mapping[str, tuple[DetectedSpan, ...]],
    aliases: Mapping[str, str],
) -> list[str]:
    audits = records(value["audits"])
    if sorted(str(a["candidate"]) for a in audits) != sorted(candidates):
        return ["Return one audit for each supplied candidate."]
    errors = []
    for audit in audits:
        angle = str(audit["candidate"])
        text = candidates[angle].caption
        claims = records(audit["claims"])
        for claim in claims:
            span, fact = str(claim["span"]), claim["fact_id"]
            if not span.strip() or span not in text:
                errors.append(f"{angle}: claim span is not verbatim.")
            if (fact is not None and fact not in aliases) or (
                fact is None and claim["verdict"] == "supported"
            ):
                errors.append(f"{angle}: use a displayed fact alias for support.")
        ranges = list(_occurrences(text, (str(c["span"]) for c in claims)))
        if any(not _covered(s, ranges) for s in detected[angle]):
            errors.append(f"{angle}: include every detected span.")
    return errors


def final_audit(
    audit: Mapping[str, object],
    candidate: CaptionCandidate,
    detected: tuple[DetectedSpan, ...],
    public: Mapping[str, str],
    eligible_ids: frozenset[str],
) -> dict[str, object]:
    claims = [dict(c) for c in records(audit["claims"])]
    citations = [c.text_span for c in candidate.claims_used if c.fact_id in eligible_ids]
    for claim in claims:
        real_id = public.get(str(claim["fact_id"]))
        claim["fact_id"] = real_id
        if claim["verdict"] == "supported":
            if real_id is None:
                claim.update(verdict="unsupported", fix="remove")
            else:
                citations.append(str(claim["span"]))
    # An auditor can mistake a measurable assertion for a belief. Materialise
    # the failure as a claim so revision/removal and the pass flag agree.
    accounted = list(
        _occurrences(
            candidate.caption, [*citations, *(str(c["span"]) for c in claims if failing(c))]
        )
    )
    for span in detected:
        if _NUMBER.fullmatch(span.span) and not _covered(span, accounted):
            claims.append(
                {
                    "span": span.span,
                    "type": span.type,
                    "verdict": "unsupported",
                    "fact_id": None,
                    "fix": "remove",
                    "suggested_rewrite": None,
                }
            )
    return {
        "candidate": candidate.angle_id,
        "claims": claims,
        "pass": not any(map(failing, claims)),
    }


def failing(claim: Mapping[str, object]) -> bool:
    return claim["verdict"] in ("unsupported", "partial")


@dataclass(frozen=True, slots=True)
class RemovalResult:
    candidate: CaptionCandidate | None
    warnings: tuple[str, ...]


def remove_failed_claims(candidate: CaptionCandidate, audit: Mapping[str, object]) -> RemovalResult:
    if audit["candidate"] != candidate.angle_id:
        raise ValueError("Audit belongs to a different candidate")
    text = candidate.caption
    failed = list(dict.fromkeys(str(c["span"]) for c in records(audit["claims"]) if failing(c)))
    warnings = tuple(
        f"removed unsupported claim from {candidate.angle_id}: {span[:80]}" for span in failed
    )
    dropped = RemovalResult(None, warnings)
    if any(not span.strip() or span not in text for span in failed):
        return dropped
    ranges = list(_occurrences(text, failed))
    start = 0
    kept: list[str] = []
    # Preserve original whitespace and offsets, including claims that straddle
    # sentence boundaries. Drop every sentence intersecting a failed claim.
    ends = [
        m.start() for m in _SENTENCES.finditer(text) if not _ABBREVIATION.search(text[: m.start()])
    ]
    for end in [*ends, len(text)]:
        if any(left < end and start < right for left, right in ranges):
            if start == 0:
                return dropped
        else:
            kept.append(text[start:end])
        start = end
    remaining = "".join(kept).strip()
    if not remaining or any(span in remaining for span in failed):
        return dropped
    uses = tuple(
        c for c in candidate.claims_used if c.text_span.strip() and c.text_span in remaining
    )
    fixed = replace(candidate, caption=remaining, char_count=len(remaining), claims_used=uses)
    cited = list(_occurrences(remaining, (c.text_span for c in uses)))
    if any(
        not _covered(span, cited)
        for span in detect_claim_spans(fixed)
        if _NUMBER.fullmatch(span.span)
    ):
        return dropped
    return RemovalResult(fixed, warnings)
