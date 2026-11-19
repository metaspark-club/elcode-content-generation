"""Doc 12 C6 / AGENTS rule 3 / #63: an unsupported caption is never ready."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.agents.c6_claims import (
    audit_claims,
    detect_claim_spans,
    remove_failed_claims,
    revision_lines,
)
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet, ClaimUse
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, PromptRegistry
from content_gen.prompts.structured import StructuredOutputError

_ROOT = Path(__file__).resolve().parents[3]
_OFFER = "EL-OS gives clients software designed around their needs."
_TRAP = "30% faster delivery"
_BELIEF = "We believe in thoughtful design."
_FACT = "fact_elcode_002"


def candidate(angle: str, caption: str, claims: tuple[ClaimUse, ...] = ()) -> CaptionCandidate:
    return CaptionCandidate(
        angle,
        "",
        caption.partition(".")[0] + ".",
        caption,
        "",
        "",
        (),
        claims,
        (),
        "en",
        len(caption),
    )


def claim(span: str, kind: str, verdict: str, fact: str | None = None) -> dict[str, object]:
    return {
        "span": span,
        "type": kind,
        "verdict": verdict,
        "fact_id": fact,
        "fix": "remove" if verdict == "unsupported" else "keep",
        "suggested_rewrite": "Explore delivery options." if verdict == "unsupported" else None,
    }


@pytest.mark.parametrize(
    "case",
    [
        "detect",
        "valid",
        "false-pass",
        "withheld",
        "skipped",
        "not-verbatim",
        "revision",
        "remove",
        "drop-hook",
        "invalid-twice",
    ],
)
def test_claim_auditor(case: str) -> None:
    """Doc 12 C6 / #63: bind to the public ledger, repair once, then fail or remove."""
    if case == "detect":
        text = "30% faster; the only network; guaranteed; free; own the code; 12 March; interest. https://example.com/free/99"
        spans = detect_claim_spans(candidate("A1", text))
        assert [(s.span, s.type) for s in spans] == [
            ("30%", "number"),
            ("faster", "comparison"),
            ("only", "comparison"),
            ("guaranteed", "guarantee"),
            ("free", "offer"),
            ("own", "ownership"),
            ("12 March", "time"),
        ]
        assert all(text[s.start : s.end] == s.span for s in spans)
        return

    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    offer = claim(_OFFER, "offer", "supported", "F-002")
    trap = claim(_TRAP, "number", "unsupported")
    if case == "withheld":
        snapshot["fact_ledger"].append(
            {
                **snapshot["fact_ledger"][0],
                "fact_id": "private_099",
                "statement": "Private payroll data.",
                "public_use": "no",
            }
        )
        trap = claim(_TRAP, "number", "supported", "F-099")
    text = f"Explore the options. Try {_TRAP}. Contact us."
    if case == "drop-hook":
        text = f"Try {_TRAP}. Contact us."
    a2 = candidate("A2", text, (ClaimUse(_FACT, _TRAP),))
    captions = CaptionSet(
        (candidate("A1", _OFFER, (ClaimUse(_FACT, _OFFER),)), a2, candidate("A3", _BELIEF)), (), ()
    )
    audits: list[dict[str, object]] = [
        {"candidate": "A1", "claims": [offer], "pass": True},
        {"candidate": "A2", "claims": [trap], "pass": case in ("false-pass", "withheld")},
        {"candidate": "A3", "claims": [claim(_BELIEF, "other", "belief_ok")], "pass": True},
    ]
    script = [{"audits": audits}]
    if case in ("skipped", "not-verbatim", "invalid-twice"):
        bad = deepcopy(audits)
        bad[1]["claims"] = [
            {**trap, "span": "faster" if case != "not-verbatim" else "30% faster deliveries"}
        ]
        script = [{"audits": bad}, {"audits": bad if case == "invalid-twice" else audits}]
    invocation = audit_claims(
        captions,
        snapshot,
        model=FakeLLM({"caption.claim_auditor": [Reply.json(v) for v in script]}),
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if case == "invalid-twice":
        with pytest.raises(StructuredOutputError) as error:
            asyncio.run(invocation)
        assert error.value.attempts == 2
        return
    result = asyncio.run(invocation)
    assert result.passed == {"A1": True, "A2": False, "A3": True}
    assert result.audits[0]["claims"] == [{**offer, "fact_id": _FACT}]
    assert result.attempts == len(script)
    if case == "withheld":
        assert result.audits[1]["claims"] == [
            {**trap, "verdict": "unsupported", "fix": "remove", "fact_id": None}
        ]
    elif case == "revision":
        assert revision_lines(result) == {
            "A2": ['A2: remove/rephrase "30% faster delivery": Explore delivery options.']
        }
    elif case in ("remove", "drop-hook"):
        removal = remove_failed_claims(a2, result.audits[1])
        assert removal.warnings == ("removed unsupported claim from A2: 30% faster delivery",)
        remaining = "Explore the options. Contact us."
        assert removal.candidate == (
            None
            if case == "drop-hook"
            else replace(a2, caption=remaining, char_count=len(remaining), claims_used=())
        )
