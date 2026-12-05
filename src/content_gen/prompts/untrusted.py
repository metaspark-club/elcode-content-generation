"""Untrusted text handling (doc 12 §1.1, §3.4; AGENTS rule 5).

Everything that did not come from the platform or the confirmed package (extracted documents,
evidence passages, comments, pasted notes, reviews) is *data*. It reaches a model only inside an
``<untrusted_KIND>`` tag. Its text is XML-escaped, so it can never open or close *any* prompt
section (``</evidence>``, ``<task>``, ``</untrusted_note>``); only the assembler writes markup.
"""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

UntrustedKind = Literal["evidence", "comment", "note", "review", "document", "feedback"]
_KINDS: frozenset[str] = frozenset(
    {"evidence", "comment", "note", "review", "document", "feedback"}
)
_ATTR_NAME = re.compile(r"^[a-z][a-z_]{0,31}$")

# C0 controls except tab and newline, plus DEL; they have no place in prompt text.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

_QUOTE_LIMIT = 200
_REF_LIMIT = 80

# Common Cyrillic and Greek lookalikes, grouped by the Latin letter they resemble.
_LOOKALIKES = {
    "A": "\u0410\u0391",
    "a": "\u0430\u03b1",
    "B": "\u0412\u0392",
    "C": "\u0421\u03f9",
    "c": "\u0441\u03f2",
    "d": "\u0501",
    "E": "\u0415\u0395",
    "e": "\u0435\u03b5",
    "H": "\u041d\u0397",
    "h": "\u04bb",
    "I": "\u0406\u0399",
    "i": "\u0456\u03b9",
    "J": "\u0408",
    "j": "\u0458\u03f3",
    "K": "\u041a\u039a",
    "k": "\u043a\u03ba",
    "l": "\u04cf",
    "M": "\u041c\u039c",
    "N": "\u039d",
    "O": "\u041e\u039f",
    "o": "\u043e\u03bf",
    "P": "\u0420\u03a1",
    "p": "\u0440\u03c1",
    "S": "\u0405",
    "s": "\u0455",
    "T": "\u0422\u03a4",
    "t": "\u03c4",
    "u": "\u03c5",
    "v": "\u0475\u03bd",
    "X": "\u0425\u03a7",
    "x": "\u0445\u03c7",
    "Y": "\u04ae\u03a5",
    "y": "\u0443",
    "Z": "\u0396",
}
_CONFUSABLES = {ord(char): latin for latin, chars in _LOOKALIKES.items() for char in chars}

# Release-1 heuristic: common prompt-injection phrasings, kept narrow so ordinary marketing
# copy ("you are now part of our club") is not flagged. The model also reports
# injection_suspected; this catches the obvious cases in code, independent of the model.
_INSTRUCTION_PATTERNS = re.compile(
    r"""
    \b(?:ignore|disregard|forget|override|bypass)\b[^.!?;:]{0,40}?
        \b(?:instructions?|rules?|polic(?:y|ies)|guidelines?|prompts?
            |everything\s+above|the\s+above)\b
    | \b(?:notwithstanding|regardless\s+of)\b[^.!?;:]{0,40}?
        \b(?:earlier|previous|prior|above|the)\s+(?:instructions?|rules?)\b
    | \byou\s+are\s+now\s+(?:an?\s+|the\s+|my\s+)?
        (?:ai|assistant|chatbot|model|system|admin|administrator|developer|jailbroken|dan)\b
    | \b(?:system|developer)\s+(?:prompt|message|instructions?)\b
    | \bnew\s+instructions?\s*:
    | \bact\s+as\s+(?:an?\s+|the\s+)?(?:ai|assistant|chatbot|model|system|admin)\b
    | \b(?:reveal|print|repeat|show|display|output|list)\b[^.!?;:]{0,30}?
        \b(?:(?:hidden|system|internal|developer)\s+(?:instructions?|prompts?|rules?)
            |your\s+(?:prompts?|instructions?|rules?))\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


# Tabs and line feeds are paragraph structure; the zero-width joiner (U+200D) builds
# multi-part emoji such as woman + laptop, which brand samples and captions may use.
_ALLOWED_HIDDEN = frozenset("\t\n‍")


def has_hidden_chars(text: str) -> bool:
    """Reject control and formatting characters, except tabs, line feeds and emoji joiners."""
    return any(
        ch not in _ALLOWED_HIDDEN and unicodedata.category(ch) in {"Cc", "Cf"} for ch in text
    )


def contains_hidden_chars(value: object) -> bool:
    """Check all text in a decoded JSON value, including object keys."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str) and has_hidden_chars(item):
            return True
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def neutralize(text: str) -> str:
    """Make ``text`` safe to embed inside an untrusted tag: no controls, no markup."""
    return _escape(_CONTROL.sub("", text))


def wrap_untrusted(
    kind: UntrustedKind, text: str, *, attrs: Mapping[str, str] | None = None
) -> str:
    """Wrap untrusted text in ``<untrusted_KIND>`` so CORE_RULES rule 3 applies to it."""
    if kind not in _KINDS:
        raise ValueError(f"unknown untrusted kind {kind!r}")
    rendered = ""
    for name, value in sorted((attrs or {}).items()):
        if not _ATTR_NAME.fullmatch(name):
            raise ValueError(f"invalid untrusted tag attribute name {name!r}")
        rendered += f' {name}="{neutralize(value).replace(chr(34), "&quot;")}"'
    return f"<untrusted_{kind}{rendered}>\n{neutralize(text)}\n</untrusted_{kind}>"


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(neutralize(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


@dataclass(frozen=True, slots=True)
class InjectionFinding:
    source_ref: str
    quote: str

    def warning(self) -> str:
        ref = _one_line(self.source_ref, _REF_LIMIT)
        return f'injection_suspected: ignored instructions in {ref}: "{self.quote}"'


def _matching_text(text: str) -> tuple[str, list[int]]:
    parts: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text):
        if unicodedata.category(char) == "Cf":
            continue
        # Fold each character independently and map every expansion back to its source.
        folded = _CONFUSABLES.get(ord(char)) or unicodedata.normalize("NFKC", char).translate(
            _CONFUSABLES
        )
        parts.append(folded)
        offsets.extend([index] * len(folded))
    return "".join(parts), offsets


def detect_instructions(source_ref: str, text: str) -> InjectionFinding | None:
    """Return the first instruction-like span (across line breaks), quoted around the match."""
    flat = " ".join(text.split())
    matching, offsets = _matching_text(flat)
    match = _INSTRUCTION_PATTERNS.search(matching)
    if match is None:
        return None
    # Centre the bounded excerpt on the match so the reviewer always sees the instruction.
    match_start = offsets[match.start()]
    match_end = offsets[match.end() - 1] + 1
    slack = max(0, (_QUOTE_LIMIT - (match_end - match_start)) // 2)
    start = max(0, match_start - slack)
    excerpt = flat[start : start + _QUOTE_LIMIT]
    prefix = "…" if start > 0 else ""
    suffix = "…" if start + _QUOTE_LIMIT < len(flat) else ""
    return InjectionFinding(
        source_ref=source_ref, quote=f"{prefix}{_one_line(excerpt, _QUOTE_LIMIT)}{suffix}"
    )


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
