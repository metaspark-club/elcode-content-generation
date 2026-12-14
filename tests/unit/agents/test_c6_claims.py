"""Doc 12 C6 / AGENTS rule 3 / #63: an unsupported caption is never ready."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.agents.c6_checks import field_citations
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
    ("text", "expected"),
    [
        ("Designed around your needs rather than forcing you to adapt", []),
        ("Choose anything other than that", []),
        ("A task leaves one pair of hands", []),
        ("That one step makes a difference", []),
        ("Choose one of the options", []),
        ("Fit your own process", []),
        ("You own the code", [("own", "ownership")]),
        ("In one week", [("one", "number")]),
        ("One hour", [("One", "number")]),
        ("In one hour", [("In one hour", "time")]),
        ("One hundred clients", [("One hundred", "number")]),
        ("Twenty-one clients", [("Twenty-one", "number")]),
        ("One per cent", [("One per cent", "number")]),
        ("One x", [("One", "number")]),
        ("Number one", [("Number one", "comparison")]),
        ("21 clients", [("21", "number")]),
        ("Cheaper than agencies", [("Cheaper than", "comparison")]),
        ("The first agency", [("first", "comparison")]),
        ("The best place to begin", [("best", "comparison")]),
    ],
)
def test_claim_detection(text: str, expected: list[tuple[str, str]]) -> None:
    """#87/#91: skip contrast and bare 'one' while retaining measured and ranking spans."""
    assert [(s.span, s.type) for s in detect_claim_spans(candidate("A1", text))] == expected


@pytest.mark.parametrize(
    "case",
    [
        "detect",
        "valid",
        "omitted-redundant-receipt-fields",
        "missing-support-needs-repair",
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
    if case == "omitted-redundant-receipt-fields":
        # Hosted responses can omit nullable fields or the derived pass flag.
        compact = deepcopy(audits)
        compact[0] = {
            "candidate": "A1",
            "claims": [{key: val for key, val in offer.items() if key != "suggested_rewrite"}],
        }
        compact[1]["claims"] = [{key: val for key, val in trap.items() if key != "fact_id"}]
        script = [{"audits": compact}]
    if case == "missing-support-needs-repair":
        # A supported assertion still needs a real displayed alias.
        bad = deepcopy(audits)
        bad[0]["claims"] = [{key: val for key, val in offer.items() if key != "fact_id"}]
        script = [{"audits": bad}, {"audits": audits}]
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
        repaired = deepcopy(audits)
        if case == "invalid-twice":
            repaired[1]["claims"] = [{"span": "faster"}]
        script = [{"audits": bad}, {"audits": repaired}]
    model = FakeLLM({"caption.claim_auditor": [Reply.json(v) for v in script]})
    invocation = audit_claims(
        captions,
        snapshot,
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    if case == "invalid-twice":
        with pytest.raises(StructuredOutputError) as error:
            asyncio.run(invocation)
        assert error.value.attempts == 2
        return
    result = asyncio.run(invocation)
    assert result.passed == {"A1": True, "A2": False, "A3": case != "repeat-price"}
    assert result.audits[0]["claims"] == [{**offer, "fact_id": _FACT}]
    assert result.attempts == len(script)
    if case == "omitted-redundant-receipt-fields":
        assert result.audits[1]["claims"] == [trap]
    if case == "many-missing-occurrences":
        # #91: bound retry detail and recover the last duplicate even beyond the prompt limit.
        repair = model.calls[1].messages[-1].content
        assert (
            "A2: include every detected occurrence. "
            "Audit the omitted entries from <detected_spans>: "
            "#2, #3, #4, #5, #6, #7, #8, #9, #10, #11, #12, #13 and more."
        ) in repair
        assert "#14" not in repair
        assert result.rejected == {"A2"}
        assert result.audits[1]["claims"] == [trap] * 13 + [
            {**trap, "type": "price", "suggested_rewrite": None}
        ]
        assert result.audits[2]["claims"] == [claim(_BELIEF, "other", "belief_ok")]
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


def audit_sample(
    subject: CaptionCandidate, rows: list[dict[str, object]]
) -> tuple[CaptionSet, Reply]:
    captions = CaptionSet((subject, candidate("A2", _BELIEF), candidate("A3", _BELIEF)), (), ())
    reply = Reply.json(
        {
            "audits": [
                {"candidate": "A1", "claims": rows, "pass": True},
                {"candidate": "A2", "claims": [], "pass": True},
                {"candidate": "A3", "claims": [], "pass": True},
            ]
        }
    )
    return captions, reply


@pytest.mark.parametrize(
    ("cta", "span", "selected_id"),
    [
        pytest.param("Book a free trial.", "Book a free trial.", "trial", id="free"),
        pytest.param("Get a discount.", "Get a discount.", "trial", id="discount"),
        pytest.param("Claim your guarantee.", "Claim your guarantee.", "trial", id="guarantee"),
        pytest.param("Book for EGP 450.", "Book for EGP 450.", "trial", id="price"),
        pytest.param("Book one session.", "Book one session.", "trial", id="number"),
        pytest.param("Book a demo.", "Book a demo.", "trial", id="different-wording"),
        pytest.param("Book a trial session.", "Book a trial session.", "other", id="different-id"),
        pytest.param(
            "Book a trial session",
            "Book a trial session with a local coach.",
            "trial",
            id="expanded-span",
        ),
    ],
)
def test_cta_claim_requires_support(cta: str, span: str, selected_id: str) -> None:
    """C6's CTA exception applies only to an exact plain CTA from the selected snapshot row."""
    approved = "Book a trial session." if cta == "Book a demo." else cta
    snapshot = {"fields": {"s4.ctas": [{"id": "trial", "wording": approved}]}, "fact_ledger": []}
    subject = replace(candidate("A1", span), cta=cta, cta_id="trial")
    captions, reply = audit_sample(subject, [claim(span, "offer", "unsupported")])
    result = asyncio.run(
        audit_claims(
            captions,
            snapshot,
            model=FakeLLM({"caption.claim_auditor": [reply]}),
            prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
            models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
            approved_cta_id=selected_id,
        )
    )
    assert result.passed == {"A1": False, "A2": True, "A3": True}
    assert result.rejected == frozenset()
    assert result.audits[0]["claims"] == [claim(span, "offer", "unsupported")]


@pytest.mark.parametrize(
    ("text", "spans", "passes"),
    [
        (
            "Pick the best place to begin. Which step would you explain first? "
            "You just make a flawed process faster.",
            ("best", "first", "faster"),
            True,
        ),
        ("We are the #1 agency.", ("#1",), False),
        ("We are cheaper than agencies.", ("cheaper than",), False),
        ("Our plans are cheaper.", ("cheaper",), False),
    ],
)
def test_comparison_belief_verdict(text: str, spans: tuple[str, ...], passes: bool) -> None:
    """#87/#91: keep audited reader advice; ranks and explicit comparisons need support."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    rows = [claim(span, "comparison", "belief_ok") for span in spans]
    captions, reply = audit_sample(candidate("A1", text), rows)
    result = asyncio.run(
        audit_claims(
            captions,
            snapshot,
            model=FakeLLM({"caption.claim_auditor": [reply]}),
            prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
            models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
        )
    )
    assert result.passed["A1"] is passes
    if passes:
        assert result.audits[0]["claims"] == rows


@pytest.mark.parametrize(
    ("offer", "span", "kind", "alias", "keep_offer"),
    [
        pytest.param(_OFFER, "12", "number", "F-002", True, id="number"),
        pytest.param(_OFFER, "$24", "price", "F-002", True, id="price"),
        pytest.param(_OFFER, "12", "number", "F-999", False, id="bad-alias"),
        pytest.param(
            "https://example.com/12. " + _OFFER,
            "12",
            "number",
            "F-002",
            False,
            id="exact-replay-would-shift",
        ),
    ],
)
def test_missing_occurrence_fallback(
    offer: str, span: str, kind: str, alias: str, keep_offer: bool
) -> None:
    """#87/#91: fill omissions and discard rows from an invalid audit after repair."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    row = claim(_OFFER, "offer", "supported", alias)
    captions, reply = audit_sample(candidate("A1", f"{offer} Plans start at {span}."), [row])
    model = FakeLLM({"caption.claim_auditor": [reply, reply]})
    invocation = audit_claims(
        captions,
        snapshot,
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    result = asyncio.run(invocation)
    assert result.attempts == 2
    assert result.passed == {"A1": False, "A2": True, "A3": True}
    assert result.rejected == {"A1"}
    assert revision_lines(result) == {}
    assert result.audits[0]["claims"] == [
        *([{**row, "fact_id": _FACT}] if keep_offer else []),
        {**claim(span, kind, "unsupported"), "suggested_rewrite": None},
    ]


@pytest.mark.parametrize(
    ("text", "span", "original", "expected"),
    [
        pytest.param(_OFFER.rstrip("."), _OFFER, None, _OFFER.rstrip("."), id="extra-period"),
        pytest.param(
            _OFFER, f" “{_OFFER.upper()}” ", _BELIEF, _OFFER.rstrip("."), id="case-quotes"
        ),
        pytest.param(_OFFER, "Software tailored for every business.", None, None, id="zero"),
        pytest.param(f"{_OFFER} {_OFFER}", _OFFER.upper(), None, None, id="ambiguous"),
        pytest.param("Interest. rest.", "REST!", None, None, id="exact-replay-would-shift"),
    ],
)
def test_claim_alignment(text: str, span: str, original: str | None, expected: str | None) -> None:
    """#87/#91: keep uniquely aligned citations and reject unlocatable spans with no detections."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    subject = candidate("A1", text)
    row = claim(span, "offer", "supported", "F-002")
    captions, reply = audit_sample(subject, [row])
    model = FakeLLM({"caption.claim_auditor": [reply] if expected else [reply, reply]})
    invocation = audit_claims(
        captions,
        snapshot,
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
        original=original,
    )
    result = asyncio.run(invocation)
    audit = result.audits[0]
    if expected is None:
        assert result.attempts == 2
        assert result.rejected == {"A1"}
        assert result.passed == {"A1": False, "A2": True, "A3": True}
        assert audit == {"candidate": "A1", "claims": [], "pass": False}
        with pytest.raises(ValueError, match="passing audit"):
            assert_displayable(subject, audit)
        return
    assert_displayable(subject, audit)
    assert result.attempts == 1
    assert model.calls[0].call.prompt_ref == (
        "caption.claim_auditor@1.8.0" if original is None else "caption.claim_auditor@1.9.0"
    )
    claims = [{**row, "span": expected, "fact_id": _FACT}]
    assert audit["claims"] == claims
    assert field_citations(text, text, claims, 0, len(text)) == [ClaimUse(_FACT, expected)]


def test_numbered_sentences_keep_distinct_claim_verdicts() -> None:
    """Hosted C6 regression: quote each sentence of a training-group claim separately."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    next(f for f in snapshot["fact_ledger"] if f["fact_id"] == _FACT)["statement"] = (
        "Fourteen. That is how many training groups we run."
    )
    first = "Fourteen."
    second = "That is the cap on our training groups."
    subject = candidate("A1", f"{first}\n\n{second}")
    supported = claim(first, "number", "supported", "F-002")
    unsupported = claim(second, "other", "unsupported")
    captions, reply = audit_sample(subject, [supported, unsupported])
    model = FakeLLM({"caption.claim_auditor": [reply]})
    result = asyncio.run(
        audit_claims(
            captions,
            snapshot,
            model=model,
            prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
            models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
        )
    )
    assert result.attempts == 1
    assert result.passed == {"A1": False, "A2": True, "A3": True}
    assert result.audits[0]["claims"] == [{**supported, "fact_id": _FACT}, unsupported]
    assert (
        f'Sentence 1: <untrusted_document id="A1">\n{first}\n</untrusted_document>\n'
        f'Sentence 2: <untrusted_document id="A1">\n{second}\n</untrusted_document>'
    ) in model.calls[0].messages[-1].content


@pytest.mark.parametrize(
    ("verdict", "between", "extra_error", "omitted", "keeps_claims"),
    [
        ("unsupported", " and ", False, False, True),
        ("partial", ". Setup is ", False, False, True),
        ("partial", ". Setup is ", False, True, True),
        ("supported", " and ", False, False, False),
        ("supported", ". Setup is ", False, False, False),
        ("belief_ok", " and ", False, False, False),
        ("unsupported", " and ", True, False, False),
    ],
)
def test_atomic_repair_and_fallback(
    verdict: str, between: str, extra_error: bool, omitted: bool, keeps_claims: bool
) -> None:
    """#87/#91: split failing claims when possible and isolate audits with unresolved errors."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    compound = f"Delivery is free{between}guaranteed for certified staff only."
    text = f"{_BELIEF} {compound}"
    if omitted:
        text += " Setup takes 12 minutes."
    alias = "F-002" if verdict in ("supported", "partial") else None
    rows = [claim(_BELIEF, "other", "belief_ok"), claim(compound, "other", verdict, alias)]
    if extra_error:
        rows.append(claim("Absent text", "other", "unsupported"))
    captions, reply = audit_sample(candidate("A1", text), rows)
    model = FakeLLM({"caption.claim_auditor": [reply, reply]})
    invocation = audit_claims(
        captions,
        snapshot,
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
    )
    result = asyncio.run(invocation)
    assert result.attempts == 2
    assert result.passed == {"A1": False, "A2": True, "A3": True}
    expected = [rows[0]] if keeps_claims else []
    expected.extend(
        {
            **claim(span, kind, verdict if keeps_claims else "unsupported"),
            "fix": "remove",
            "suggested_rewrite": None,
        }
        for span, kind in (
            ("free", "offer"),
            ("guaranteed", "guarantee"),
            ("certified", "other"),
            ("only", "comparison"),
        )
    )
    if omitted:
        expected.append({**claim("12", "number", "unsupported"), "suggested_rewrite": None})
    assert result.audits[0]["claims"] == expected
    assert result.rejected == ({"A1"} if omitted or not keeps_claims else set())
    repair = model.calls[1].messages[-1].content
    assert (
        "A1: claim 2 covers multiple detected spans. Split into <untrusted_document>\n"
        "#1 free\n#2 guaranteed\n#3 certified\n</untrusted_document>."
    ) in repair
    assert "#4" not in repair
    assert ("claim 2 crosses a sentence boundary; split it per sentence" in repair) == (
        between.startswith(".")
    )
    # A crossing claim comes back with the exact spans to quote, as untrusted text.
    assert ("with these spans: <untrusted_document>\n#1 " in repair) == between.startswith(".")


@pytest.mark.parametrize(
    ("statement", "repeat_verdict", "passes", "rejected"),
    [
        pytest.param("We coach ages 8 to 16.", "supported", True, set(), id="repeats"),
        pytest.param("We coach ages 8 to 12.", "supported", False, set(), id="wrong-number"),
        pytest.param("We coach ages 8 to 16.", "unsupported", False, {"A1"}, id="disagrees"),
        pytest.param("We coach 16 to 8 players.", "supported", False, set(), id="reordered"),
    ],
)
def test_combined_and_repeated_number_claims(
    statement: str, repeat_verdict: str, passes: bool, rejected: set[str]
) -> None:
    """Bug, SovereignEG Mistral: it quotes 'ages 8 to 16', then repeats '8' and '16'."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    next(f for f in snapshot["fact_ledger"] if f["fact_id"] == _FACT)["statement"] = statement
    text = "We coach ages 8 to 16."
    rows = [claim(text, "other", "supported", "F-002")]
    rows += [
        claim(number, "number", repeat_verdict, "F-002" if repeat_verdict == "supported" else None)
        for number in ("8", "16")
    ]
    captions, reply = audit_sample(candidate("A1", text), rows)
    result = asyncio.run(
        audit_claims(
            captions,
            snapshot,
            model=FakeLLM({"caption.claim_auditor": [reply, reply]}),
            prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
            models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
        )
    )
    assert result.passed["A1"] is passes
    assert result.rejected == rejected
    if passes:
        assert result.audits[0]["claims"] == [{**rows[0], "fact_id": _FACT}]


@pytest.mark.parametrize(
    ("statement", "text", "repeat"),
    [
        pytest.param(
            "Morning has 8 seats and evening has 16 seats.",
            "Morning has 16 seats and evening has 8 seats.",
            None,
            id="swapped-numbers",
        ),
        pytest.param(
            "The pea soup is vegan.",
            "The pea soup is vegan. VEGAN beef stew. VEGAN lamb stew.",
            "vegan",
            id="repeat-in-another-case",
        ),
    ],
)
def test_combined_or_repeated_claims_stay_guarded(
    statement: str, text: str, repeat: str | None
) -> None:
    """Review of the Mistral claim fix: neither relaxation may pass a different claim."""
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    next(f for f in snapshot["fact_ledger"] if f["fact_id"] == _FACT)["statement"] = statement
    quoted = text if repeat is None else statement
    rows = [claim(quoted, "other", "supported", "F-002")]
    if repeat is not None:
        rows.append(claim(repeat, "other", "supported", "F-002"))
    captions, reply = audit_sample(candidate("A1", text), rows)
    result = asyncio.run(
        audit_claims(
            captions,
            snapshot,
            model=FakeLLM({"caption.claim_auditor": [reply, reply]}),
            prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
            models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
        )
    )
    assert not result.passed["A1"]


def test_detect_clock_times_as_single_time_spans() -> None:
    spans = detect_claim_spans(
        candidate("A1", "Sessions run from 20:00 to 22:30, 9:30 am clinic, 12:1 ratio.")
    )
    assert [(s.span, s.type) for s in spans] == [
        ("20:00", "time"),
        ("22:30", "time"),
        ("9:30 am", "time"),
        ("12", "number"),
        ("1", "number"),
    ]


@pytest.mark.parametrize(
    ("statement", "text", "quoted", "passes"),
    [
        pytest.param(
            "Evening sessions run from 20:00 to 22:30.",
            "Evening sessions run from 20:00 to 22:30.",
            "from 20:00 to 22:30",
            True,
            id="exact-clock-range",
        ),
        pytest.param(
            "Evening sessions run from 20:00 to 22:30.",
            "Evening sessions run 20:00\u201322:30.",
            "20:00\u201322:30",
            True,
            id="en-dash-clock-range",
        ),
        pytest.param(
            "Evening sessions run from 20:00 to 22:30.",
            "Evening sessions run from 22:30 to 20:00.",
            "from 22:30 to 20:00",
            False,
            id="swapped-clock-range",
        ),
        pytest.param(
            "Evening sessions run from 20:00 to 22:30.",
            "Evening sessions run from 20:00 to 23:00.",
            "from 20:00 to 23:00",
            False,
            id="wrong-end-clock-range",
        ),
    ],
)
def test_clock_time_range_claims(statement: str, text: str, quoted: str, passes: bool) -> None:
    snapshot = json.loads(
        (_ROOT / "contracts/fixtures/context_snapshot/elcode_full.json").read_bytes()
    )
    next(f for f in snapshot["fact_ledger"] if f["fact_id"] == _FACT)["statement"] = statement
    rows = [claim(quoted, "time", "supported", "F-002")]
    captions, reply = audit_sample(candidate("A1", text), rows)
    result = asyncio.run(
        audit_claims(
            captions,
            snapshot,
            model=FakeLLM({"caption.claim_auditor": [reply, reply]}),
            prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
            models=ModelRegistry.from_toml(_ROOT / "config/models.example.toml"),
        )
    )
    assert result.passed["A1"] is passes
