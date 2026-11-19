"""Untrusted text handling (doc 12 §1.1, §3.4; AGENTS rule 5).

Everything that did not come from the platform or the confirmed package (extracted documents,
evidence passages, comments, pasted notes, reviews) is *data*. It reaches a model only inside an
``<untrusted_KIND>`` tag, and the text can never close or open such a tag itself.
"""

import re
from dataclasses import dataclass
from typing import Literal

UntrustedKind = Literal["evidence", "comment", "note", "review", "document", "feedback"]
_KINDS: frozenset[str] = frozenset(
    {"evidence", "comment", "note", "review", "document", "feedback"}
)

# Any attempt to write an untrusted tag (opening or closing, any case/spacing) is defanged.
_TAG = re.compile(r"<\s*(/?)\s*(untrusted_)", re.IGNORECASE)
# C0 controls except tab and newline, plus DEL; they have no place in prompt text.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

_QUOTE_LIMIT = 200

# Release-1 heuristic: common prompt-injection phrasings. The model also reports
# injection_suspected; this catches the obvious cases in code, independent of the model.
_INSTRUCTION_PATTERNS = re.compile(
    r"""
    \b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instructions?|rules?|prompts?|above|previous)\b
    | \byou\s+are\s+now\b
    | \b(?:system|developer)\s+(?:prompt|message|instructions?)\b
    | \bnew\s+instructions?\b
    | \bact\s+as\s+(?:an?\s+)?(?:ai|assistant|model|system|admin)\b
    | \b(?:reveal|print|show)\b[^.\n]{0,30}\b(?:prompt|instructions?|rules)\b
    | \bdo\s+not\s+follow\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def neutralize(text: str) -> str:
    """Make ``text`` safe to embed inside an untrusted tag."""
    text = _CONTROL.sub("", text)
    return _TAG.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}", text)


def wrap_untrusted(kind: UntrustedKind, text: str, *, attrs: str = "") -> str:
    """Wrap untrusted text in ``<untrusted_KIND>`` so CORE_RULES rule 3 applies to it."""
    if kind not in _KINDS:
        raise ValueError(f"unknown untrusted kind {kind!r}")
    if attrs and ("<" in attrs or ">" in attrs):
        raise ValueError("untrusted tag attributes must not contain angle brackets")
    opening = f"<untrusted_{kind}{' ' + attrs if attrs else ''}>"
    return f"{opening}\n{neutralize(text)}\n</untrusted_{kind}>"


@dataclass(frozen=True, slots=True)
class InjectionFinding:
    source_ref: str
    quote: str

    def warning(self) -> str:
        return f'injection_suspected: ignored instructions in {self.source_ref}: "{self.quote}"'


def detect_instructions(source_ref: str, text: str) -> InjectionFinding | None:
    """Return the first line that reads like an instruction to the model, quoted and bounded."""
    for line in text.splitlines():
        if _INSTRUCTION_PATTERNS.search(line):
            quote = neutralize(line.strip())
            if len(quote) > _QUOTE_LIMIT:
                quote = quote[: _QUOTE_LIMIT - 1] + "…"
            return InjectionFinding(source_ref=source_ref, quote=quote)
    return None


def apply_injection_findings(
    result: dict[str, object], findings: list[InjectionFinding]
) -> dict[str, object]:
    """Record findings on a result envelope: ``injection_suspected`` plus one warning each."""
    if not findings:
        return result
    warnings = result.get("warnings")
    merged = list(warnings) if isinstance(warnings, list) else []
    for finding in findings:
        text = finding.warning()
        if text not in merged:
            merged.append(text)
    return {**result, "injection_suspected": True, "warnings": merged}
