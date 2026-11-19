"""Agent views and context budgets (doc 12 §§2.4-2.6)."""

from dataclasses import dataclass, field, replace
from typing import cast

import pytest

from content_gen.prompts.blocks import render
from content_gen.prompts.views import AGENT_VIEWS, DEFAULT_CAPS, ContextBudgetError, compile_context

from .test_blocks import load_input

SYSTEM = "Plan the next post."


@pytest.mark.parametrize(
    ("agent", "expected"),
    [
        (
            "C0",
            {
                "brand_profile": "slice/name_glossary",
                "audience": "slice/selected_summary",
                "pillar": "slice/names",
                "campaign": "slice/names",
                "channel_spec": "full",
            },
        ),
        (
            "C1",
            {
                "brand_profile": "slice/name_glossary",
                "audience": "full",
                "positioning": "full",
                "voice": "slice/tone_hard",
                "pillar": "full",
                "campaign": "slice/selected",
                "fact_ledger": "slice/selected",
                "constraints": "full",
                "channel_spec": "full",
                "learned_rules": "full",
                "recent_posts": "full",
                "evidence": "slice/selected",
            },
        ),
        (
            "C2",
            {
                "pillar": "slice/selected",
                "fact_ledger": "full",
                "constraints": "full",
                "evidence": "full",
                "assets": "full",
            },
        ),
        (
            "C3",
            {
                "brand_profile": "slice/name_glossary",
                "audience": "slice/selected_summary",
                "positioning": "full",
                "voice": "full",
                "pillar": "slice/selected",
                "campaign": "slice/selected",
                "fact_ledger": "full",
                "constraints": "full",
                "channel_spec": "full",
                "learned_rules": "full",
                "exemplars": "full",
                "recent_posts": "full",
                "evidence": "slice/selected",
            },
        ),
        (
            "C5",
            {
                "voice": "full",
                "constraints": "full",
                "channel_spec": "full",
                "learned_rules": "slice/caption",
                "exemplars": "slice/anchors",
                "recent_posts": "slice/openings",
            },
        ),
        ("C6", {"fact_ledger": "full", "constraints": "full"}),
        (
            "C8",
            {
                "voice": "slice/tone_hard",
                "fact_ledger": "slice/selected",
                "constraints": "full",
                "channel_spec": "slice/length",
                "learned_rules": "slice/caption",
            },
        ),
        (
            "V0",
            {
                "voice": "slice/tone_hard",
                "visual_identity": "slice/layout",
                "fact_ledger": "slice/selected",
                "constraints": "full",
                "channel_spec": "slice/length",
            },
        ),
        (
            "V1",
            {
                "brand_profile": "slice/name_glossary",
                "audience": "slice/selected_summary",
                "voice": "slice/mood",
                "pillar": "slice/selected",
                "campaign": "slice/selected",
                "visual_identity": "full",
                "constraints": "slice/visual",
                "channel_spec": "slice/length",
                "learned_rules": "full/visual",
                "exemplars": "slice/visual",
                "recent_posts": "full/visual",
                "assets": "full",
            },
        ),
        (
            "V2",
            {
                "pillar": "slice/selected",
                "visual_identity": "slice/imagery",
                "constraints": "full",
                "assets": "full",
            },
        ),
        (
            "V3",
            {
                "visual_identity": "full",
                "constraints": "slice/visual",
                "learned_rules": "slice/visual",
            },
        ),
        (
            "R1",
            {
                "voice": "slice/tone_hard",
                "pillar": "slice/selected",
                "visual_identity": "slice/layout",
                "learned_rules": "slice/caption",
            },
        ),
    ],
)
def test_agent_views(agent: str, expected: dict[str, str]) -> None:
    """Doc 12 §2.4: each supported agent gets exactly its matrix blocks."""
    assert {
        name: view.mode + (f"/{view.variant}" if view.variant else "")
        for name, view in AGENT_VIEWS[agent].items()
    } == expected
    compiled = compile_context(agent, load_input("elcode_full"), system_text=SYSTEM)
    assert set(compiled.blocks) == expected.keys()


@dataclass
class CountingTokenizer:
    seen: list[str] = field(default_factory=list)

    def count(self, text: str) -> int:
        self.seen.append(text)
        return len(text)


@pytest.mark.parametrize("row", ["recent", "exemplars", "learned", "facts", "impossible"])
def test_truncation(row: str) -> None:
    """Doc 12 §2.5: enforce caps in order without cutting hard constraints or request text."""
    inp = load_input("elcode_full")
    inp = replace(inp, selection=replace(inp.selection, platform="instagram"))
    snapshot = dict(inp.snapshot)
    if row == "learned":
        snapshot["learned_rules"] = [
            {"rule_id": f"rule_{i}", "confidence": confidence, "text": text, "evidence_count": 3}
            for i, (confidence, text) in enumerate(
                [
                    (0.1, "Weak preference."),
                    (0.9, "Strong preference."),
                    (0.5, "Medium preference."),
                ]
            )
        ]
    if row == "facts":
        facts = cast(list[dict[str, object]], snapshot["fact_ledger"])
        facts[0]["always_on"] = True
        inp = replace(
            inp, selection=replace(inp.selection, fact_ids=("fact_elcode_005", "fact_elcode_002"))
        )
    inp = replace(inp, snapshot=snapshot)
    caps = {name: cap * 5 for name, cap in DEFAULT_CAPS.items()}
    tokenizer = CountingTokenizer()
    baseline = compile_context("C3", inp, system_text=SYSTEM, tokenizer=tokenizer, caps=caps)
    if row == "impossible":
        tokenizer.seen.clear()
        with pytest.raises(ContextBudgetError, match=r"channel_spec\+constraints"):
            compile_context(
                "C3",
                inp,
                system_text=SYSTEM,
                tokenizer=tokenizer,
                caps={**caps, "channel_spec+constraints": 0},
            )
        for block in ("constraints", "user_request"):
            original = render(f"{block}@1.0.0", inp).text
            assert {text for text in tokenizer.seen if text.startswith(f"<{block}>")} == {original}
        original_voice = render("voice@1.0.0", inp).text
        assert {
            line
            for text in tokenizer.seen
            if text.startswith("<voice>")
            for line in text.splitlines()
            if line.startswith("HARD:")
        } == {line for line in original_voice.splitlines() if line.startswith("HARD:")}
        return

    if row == "recent":
        caps["total"] = (
            baseline.total
            - baseline.tokens["recent_posts"]
            + len(render("recent_posts@1.0.0", inp, max_recent=9).text)
        )
    elif row == "exemplars":
        caps["total"] = (
            baseline.total
            - baseline.tokens["recent_posts"]
            - baseline.tokens["exemplars"]
            + len(render("recent_posts@1.0.0", inp, max_recent=0).text)
            + len(render("exemplars@1.0.0", inp, max_exemplars=3).text)
        )
    elif row == "learned":
        caps["learned_rules"] = len(render("learned_rules@1.0.0", inp, max_learned=2).text)
    else:
        caps["fact_ledger"] = len(render("fact_ledger@1.0.0", inp, max_facts=1).text)
    compiled = compile_context("C3", inp, system_text=SYSTEM, tokenizer=tokenizer, caps=caps)
    assert compiled.total <= caps["total"]
    if row == "recent":
        assert compiled.truncations == ["recent_posts:9"]
        assert 'id="post_elcode_recent_10"' not in compiled.blocks["recent_posts"].text
        assert compiled.blocks["exemplars"] == baseline.blocks["exemplars"]
    else:
        assert compiled.truncations[:10] == [f"recent_posts:{n}" for n in range(9, -1, -1)]
        if row == "exemplars":
            assert compiled.truncations[10:] == ["exemplars:3"]
            assert 'id="post_elcode_full_4"' not in compiled.blocks["exemplars"].text
        elif row == "learned":
            text = compiled.blocks["learned_rules"].text
            assert len(text) <= caps["learned_rules"]
            assert compiled.truncations[-1] == "learned_rules:2"
            assert "Weak preference." not in text
            assert "Strong preference." in text
            assert "Medium preference." in text
        else:
            assert len(compiled.blocks["fact_ledger"].text) <= caps["fact_ledger"]
            assert compiled.truncations[-1] == "fact_ledger:1"
            assert set(compiled.blocks["fact_ledger"].aliases) == {"F-001", "F-005"}
