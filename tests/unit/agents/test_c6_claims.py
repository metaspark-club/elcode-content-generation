"""Doc 12 C6 / AGENTS rule 3 / #63: an unsupported caption is never ready."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.agents.c6_claims import (
    assert_displayable,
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
        "extra-non-verbatim",
        "wrong-amount",
        "belief-c3",
        "belief-uncited",
        "belief-guarantee",
        "compound",
        "repeat-price",
        "many-missing-occurrences",
        "stale-audit",
        "detect-credentials",
        "detect-written-date",
        "remove-inc",
        "remove-required-cta",
        "remove-uncited",
        "partial",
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

    if case in ("detect-credentials", "detect-written-date"):
        text, expected = (
            (
                "We're award-winning, certified, and trusted by Acme",
                ["award-winning", "certified", "trusted by"],
            )
            if case == "detect-credentials"
            else ("We launch on March fifth", ["March fifth"])
        )
        spans = detect_claim_spans(candidate("A1", text))
        assert [s.span for s in spans] == expected
        if case == "detect-written-date":
            assert spans[0].type == "time"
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
    if case == "wrong-amount":
        trap = claim(_TRAP, "number", "supported", "F-002")
    elif case in ("belief-c3", "belief-uncited"):
        trap = claim(_TRAP, "number", "belief_ok")
    elif case == "belief-guarantee":
        text = "Explore the options. We guarantee delivery."
        trap = claim("We guarantee delivery", "guarantee", "belief_ok")
    elif case == "partial":
        trap = claim(_TRAP, "number", "partial", "F-002")
    elif case == "compound":
        text = "Standard plans cost $24. Premium delivery is free."
        trap = claim("Standard plans cost $24.", "number", "unsupported")
    elif case in ("repeat-price", "many-missing-occurrences"):
        text = (
            "Standard plans cost $24. Setup costs $24."
            if case == "repeat-price"
            else "Setup costs $24. " * 14
        )
        trap = claim("$24", "number", "unsupported")
    elif case == "remove-inc":
        text = (
            "Explore our work. We partner with Acme Inc. in this fictional scenario "
            "and offer free delivery. Contact us."
        )
        trap = claim("free", "offer", "unsupported")
    elif case == "remove-required-cta":
        text = "Explore our work. Book your free consultation."
        trap = claim("free", "offer", "unsupported")
    elif case == "remove-uncited":
        text += " We have 12 offices."
        snapshot["fact_ledger"][1]["statement"] += " We have 12 offices."
    a2 = candidate("A2", text, () if case == "belief-uncited" else (ClaimUse(_FACT, _TRAP),))
    if case == "remove-required-cta":
        a2 = replace(a2, cta="Book your free consultation.", cta_id="consult")
    a3 = candidate("A3", "Delivery is free." if case == "repeat-price" else _BELIEF)
    captions = CaptionSet((candidate("A1", _OFFER, (ClaimUse(_FACT, _OFFER),)), a2, a3), (), ())
    audits: list[dict[str, object]] = [
        {"candidate": "A1", "claims": [offer], "pass": True},
        {"candidate": "A2", "claims": [trap], "pass": case in ("false-pass", "withheld")},
        {"candidate": "A3", "claims": [claim(_BELIEF, "other", "belief_ok")], "pass": True},
    ]
    if case == "remove-uncited":
        audits[1]["claims"] = [trap, claim("We have 12 offices.", "number", "supported", "F-002")]
    script = [{"audits": audits}]
    if case in ("compound", "repeat-price"):
        audits[1]["claims"] = [
            trap,
            trap
            if case == "repeat-price"
            else claim("Premium delivery is free.", "offer", "unsupported"),
        ]
        bad = deepcopy(audits)
        bad[1]["claims"] = [trap if case == "repeat-price" else {**trap, "span": text}]
        if case == "repeat-price":
            audits[2]["claims"] = [claim("free", "offer", "unsupported")]
            audits[2]["pass"] = False
            bad[2]["claims"] = []
        script = [{"audits": bad}, {"audits": audits}]
    if case == "many-missing-occurrences":
        still_missing = deepcopy(audits)
        still_missing[1]["claims"] = [trap] * 13
        script.append({"audits": still_missing})
    if case in ("skipped", "not-verbatim", "extra-non-verbatim", "invalid-twice"):
        bad = deepcopy(audits)
        bad[1]["claims"] = [
            {**trap, "span": "faster" if case != "not-verbatim" else "30% faster deliveries"}
        ]
        if case == "extra-non-verbatim":
            bad[1]["claims"] = [trap, {**trap, "span": "invented content"}]
        script = [{"audits": bad}, {"audits": bad if case == "invalid-twice" else audits}]
    model = FakeLLM({"caption.claim_auditor": [Reply.json(v) for v in script]})
    invocation = audit_claims(
        captions,
        snapshot,
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if case in ("invalid-twice", "many-missing-occurrences"):
        with pytest.raises(StructuredOutputError) as error:
            asyncio.run(invocation)
        assert error.value.attempts == 2
        if case == "many-missing-occurrences":
            # #91: bound retry detail even when many required detections remain uncovered.
            repair = model.calls[1].messages[-1].content
            assert (
                "A2: include every detected occurrence. "
                "Audit the omitted entries from <detected_spans>: "
                "#2, #3, #4, #5, #6, #7, #8, #9, #10, #11, #12, #13 and more."
            ) in repair
            assert "#14" not in repair
            assert any("#14" in detail for detail in error.value.errors)
        return
    result = asyncio.run(invocation)
    assert result.passed == {"A1": True, "A2": False, "A3": case != "repeat-price"}
    assert result.audits[0]["claims"] == [{**offer, "fact_id": _FACT}]
    assert result.attempts == len(script)
    if case == "repeat-price":
        # #91: identify the missing duplicate and the other angle using task ordinals only.
        repair = model.calls[1].messages[-1].content
        for angle, ordinal in (("A2", 2), ("A3", 1)):
            assert (
                f"{angle}: include every detected occurrence. "
                f"Audit the omitted entries from <detected_spans>: #{ordinal}."
            ) in repair
        assert "$24" not in repair
        assert "Explore delivery options" not in repair
    if case in ("stale-audit", "remove-inc", "remove-required-cta", "remove-uncited"):
        removal = remove_failed_claims(
            a2, result.audits[1], cta_required=case == "remove-required-cta"
        )
        if case == "stale-audit":
            assert removal.candidate
            assert removal.requires_reaudit
            with pytest.raises(ValueError, match="passing audit"):
                assert_displayable(removal.candidate, result.audits[1])
            # A passing verdict alone must not authorise different text, either.
            original = captions.candidates[0]
            assert_displayable(original, result.audits[0])
            with pytest.raises(ValueError, match="passing audit"):
                assert_displayable(replace(original, caption="Other copy."), result.audits[0])
        elif case == "remove-inc":
            assert removal.candidate
            assert removal.candidate.caption == "Explore our work. Contact us."
        else:
            assert removal.candidate is None
    if case in ("withheld", "wrong-amount", "belief-c3", "belief-uncited", "belief-guarantee"):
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
