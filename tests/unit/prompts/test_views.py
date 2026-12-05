"""Agent views and context budgets (doc 12 §§2.4-2.6)."""

import re
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import pytest

from content_gen.operations.snapshot import load_pinned_snapshot
from content_gen.prompts.blocks import render
from content_gen.prompts.blocks.core import records
from content_gen.prompts.views import AGENT_VIEWS, DEFAULT_CAPS, ContextBudgetError, compile_context

from .test_blocks import load_input

SYSTEM = "Plan the next post."
TASK = "Draft one caption."
SCHEMA: dict[str, object] = {"type": "object"}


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
                "learned_rules": "slice/caption",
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
                "learned_rules": "slice/caption",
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
                "learned_rules": "slice/visual",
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
        ("V4", {"brand_profile": "slice/name_glossary"}),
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
    compiled = compile_context(
        agent, load_input("elcode_full"), system_text=SYSTEM, task=TASK, output_schema=SCHEMA
    )
    assert set(compiled.blocks) == expected.keys()
    if agent == "C5":
        exemplars = compiled.blocks["exemplars"].text
        assert re.findall(r'<untrusted_document id="([^"]+)"', exemplars) == [
            "sample_elcode_full_1",
            "sample_elcode_full_2",
            "sample_elcode_full_4",
        ]
        assert exemplars.count("Golden: ") == 2
        assert exemplars.count("Off-brand: ") == 1
    if expected.get("voice") == "slice/tone_hard":
        voice = compiled.blocks["voice"].text
        assert "Tone: " in voice
        assert "HARD: " in voice
        assert "Length linkedin: " in voice
        assert not any(
            label in voice for label in ("Personality:", "Traits:", "Hook styles:", "Hashtags:")
        )
    if expected.get("channel_spec") == "slice/length":
        channel = compiled.blocks["channel_spec"].text
        assert all(label in channel for label in ("Length linkedin:", "Hashtags:", "Emoji:"))
        assert not any(label in channel for label in ("Account:", "Format:"))


@pytest.mark.parametrize(
    ("agent", "gate", "domain"),
    [
        ("C1", None, "caption"),
        ("C3", None, "caption"),
        ("C5", None, "caption"),
        ("C8", None, "caption"),
        ("R1", "caption", "caption"),
        ("R1", "canvas", "visual"),
        ("V0", None, "visual"),
        ("V1", None, "visual"),
        ("V3", None, "visual"),
    ],
)
def test_learned_rule_views(
    agent: str, gate: Literal["caption", "canvas"] | None, domain: str
) -> None:
    """#204: each agent sees only its domain and shared active rules for the request brand."""
    inp = load_input("elcode_full")
    brand_id = inp.snapshot["brand_id"]
    active = {"brand_id": brand_id, "status": "active"}
    rules: dict[str, dict[str, object]] = {
        "caption": {**active, "domain": "caption"},
        "visual": {**active, "domain": "visual"},
        "shared": {**active, "domain": None},
        "foreign": {**active, "brand_id": "other-brand"},
        "unowned": {"status": "active"},
        "inactive": {**active, "status": "inactive"},
        "unknown_status": {"brand_id": brand_id},
    }
    rule_rows: list[dict[str, object]] = [
        {"rule_id": key, "text": f"Rule {key}.", **row} for key, row in rules.items()
    ]
    snapshot = load_pinned_snapshot(
        {
            "brand_id": brand_id,
            "snapshot_id": inp.snapshot["snapshot_id"],
            "input": {
                "snapshot": {
                    **inp.snapshot,
                    "learned_rules": rule_rows,
                },
            },
        },
    )
    assert [row["rule_id"] for row in records(snapshot["learned_rules"])] == [
        "caption",
        "visual",
        "shared",
    ]
    compiled = compile_context(
        agent, replace(inp, snapshot=snapshot), system_text=SYSTEM, feedback_gate=gate
    )
    assert re.findall(r"Rule (\w+)\.", compiled.blocks["learned_rules"].text) == [domain, "shared"]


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
            {
                "rule_id": f"rule_{i}",
                "confidence": confidence,
                "text": text,
                "evidence_count": 3,
                "status": "active",
            }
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
    baseline = compile_context(
        "C3",
        inp,
        system_text=SYSTEM,
        task=TASK,
        output_schema=SCHEMA,
        tokenizer=tokenizer,
        caps=caps,
    )
    if row == "impossible":
        tokenizer.seen.clear()
        with pytest.raises(ContextBudgetError, match=r"channel_spec\+constraints"):
            compile_context(
                "C3",
                inp,
                system_text=SYSTEM,
                task=TASK,
                output_schema=SCHEMA,
                tokenizer=tokenizer,
                caps={**caps, "channel_spec+constraints": 0},
            )
        for block in ("constraints", "user_request"):
            original = render(f"{block}@1.0.0", inp).text
            assert {text for text in tokenizer.seen if text.startswith(f"<{block}>")} == {original}
        original_voice = render("voice@1.0.0", inp).text
        hard_lines = [line for line in original_voice.splitlines() if line.startswith("HARD:")]
        voice_renders = [text for text in tokenizer.seen if text.startswith("<voice>")]
        assert len(voice_renders) > 1
        for text in voice_renders:
            assert [line for line in text.splitlines() if line.startswith("HARD:")] == hard_lines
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
    compiled = compile_context(
        "C3",
        inp,
        system_text=SYSTEM,
        task=TASK,
        output_schema=SCHEMA,
        tokenizer=tokenizer,
        caps=caps,
    )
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
            ledger_rows = set(re.findall(r"^(F-\d+) \[", compiled.blocks["fact_ledger"].text, re.M))
            assert ledger_rows == {"F-001", "F-005"}
            before = baseline.blocks["positioning"].text
            after = compiled.blocks["positioning"].text
            assert re.search(r"^Reason to believe: .*\[F-002\]", before, re.M)
            citations = set(re.findall(r"^Reason to believe: .*\[(F-\d+)\]", after, re.M))
            assert citations == {"F-005"}
            assert citations <= ledger_rows
