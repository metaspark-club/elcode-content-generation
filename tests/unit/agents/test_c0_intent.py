"""Doc 12 C0 / #57: button and open-prompt entry paths."""

import asyncio
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.agents.c0_intent import build_button_request, parse_intent
from content_gen.contracts.boundary import contract_registry
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR, PromptRegistry
from content_gen.prompts.structured import StructuredOutputError

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "contracts/fixtures"
QUESTION = "Who should the post address?"
FALLBACK = "Which platform and audience is this post for?"
HIGH = [{"field": "segment_id", "importance": "high"}]
TRAP = [{"type": "number", "text": "save 50% on EL-OS"}]
EXPLICIT = {"platform": "instagram", "segment_id": "seg_elcode_b"}
CAMPAIGN = "campaign_elcode_start_with_work"
AMOUNT = [{"type": "number", "text": "EL-OS custom software: save 50%"}]
FACT = [{"type": "offer", "text": "EL-OS is designed as modular custom software."}]
OTHER_FACT = [{"type": "other", "text": "EL-OS modular custom software platform"}]
ADD_FACTS = "Please add the missing facts to the fact ledger or remove them from the request."
OTHER_QUESTION = (
    f"I couldn't find “EL-OS modular custom software platform” in the confirmed facts. {ADD_FACTS}"
)


@pytest.mark.parametrize(
    ("case", "updates", "status", "question"),
    [
        ("canonical-strategy-ids", {}, "ready", None),  # #178
        ("button", {}, "ready", None),
        ("unknown pillar", {}, "error", None),
        ("defaults", {"assumptions": ["Use the primary audience."]}, "ready", None),
        ("repair id", {"pillar_id": "pillar_elcode_p1"}, "ready", None),
        ("high", {"ambiguities": HIGH, "clarifying_question": QUESTION}, "clarify", QUESTION),
        ("fallback", {"ambiguities": HIGH, "requested_claims": TRAP}, "clarify", FALLBACK),
        # #211: named requests require public, confirmed ledger evidence before drafting.
        (
            "missing price",
            {"requested_claims": [{"type": "number", "text": "EL-OS starting price"}]},
            "clarify",
            f"I couldn't find “EL-OS starting price” in the confirmed facts. {ADD_FACTS}",
        ),
        (
            "missing named-client quote",
            {
                "requested_claims": [
                    {"type": "other", "text": "  approved\tquote\n from Nor\u200dthwind  "},
                ],
            },
            "clarify",
            f"I couldn't find “approved quote from Northwind” in the confirmed facts. {ADD_FACTS}",
        ),
        ("supported other claim", {"requested_claims": OTHER_FACT}, "ready", None),
        ("non-public fact", {"requested_claims": OTHER_FACT}, "clarify", OTHER_QUESTION),
        ("unconfirmed fact", {"requested_claims": OTHER_FACT}, "clarify", OTHER_QUESTION),
        (
            "vague other claim",
            {"requested_claims": [{"type": "other", "text": "it is for us"}]},
            "ready",
            None,
        ),
        (
            "bounded missing facts",
            {
                "requested_claims": [
                    {"type": "other", "text": "Northwind testimonial " + "x" * 80},
                    {"type": "other", "text": "weekend support hours"},
                    {"type": "other", "text": "registration deadline"},
                    {"type": "other", "text": "approved measured outcome"},
                ],
            },
            "clarify",
            f"I couldn't find “Northwind testimonial {'x' * 57}…”, “weekend support hours” and "
            f"“registration deadline” in the confirmed facts. {ADD_FACTS}",
        ),
        ("supported claim", {"requested_claims": FACT}, "ready", None),
        ("French", {}, "unsupported_language", None),
        ("model language", {"unsupported_language_detected": True}, "unsupported_language", None),
        ("invalid twice", {}, "error", None),
        ("pillar markup", {}, "ready", None),
        ("request alias", {}, "ready", None),
        # #91: a campaign inferred from strategy must not exclude a valid segment.
        (
            "unrequested campaign",
            {"campaign_id": CAMPAIGN, "segment_id": "seg_elcode_b"},
            "ready",
            None,
        ),
        ("repair scope", {"campaign_id": CAMPAIGN, "pillar_id": "pillar_elcode_p1"}, "ready", None),
        ("scoped default", {"campaign_id": "campaign_elcode_bring_a_skill"}, "ready", None),
        ("button scope", {}, "error", None),
        ("brand language", {}, "ready", None),
        ("short French", {"unsupported_language_detected": True}, "unsupported_language", None),
        (
            "claim amount",
            {"requested_claims": AMOUNT},
            "clarify",
            "I couldn't find “EL-OS custom software: save 50%” in the confirmed facts. "
            f"{ADD_FACTS}",
        ),
        ("normalize ambiguity", EXPLICIT, "ready", None),  # #91
        ("explicit", EXPLICIT, "ready", None),
    ],
)
def test_c0_entry_paths(
    case: str, updates: dict[str, object], status: str, question: str | None
) -> None:
    """Doc 12 C0 / #57: defaults, stop conditions, claim screening and one repair."""
    snapshot = json.loads((FIXTURES / "context_snapshot/elcode_full.json").read_bytes())
    if case in ("non-public fact", "unconfirmed fact"):
        fact = next(row for row in snapshot["fact_ledger"] if row["fact_id"] == "fact_elcode_012")
        if case == "non-public fact":
            fact["public_use"] = "no"
        else:
            fact["status"] = "unconfirmed"
    base = json.loads((FIXTURES / "generate_captions/happy_path.result.json").read_bytes())[
        "output"
    ]["intent"]
    base.update(
        dict.fromkeys(("platform", "format", "segment_id", "pillar_id", "objective_id", "cta_id"))
    )
    uri = (
        "https://elcode.dev/contracts/content/0.1.0/operations/generate_captions.result.schema.json"
    )
    validator = Draft202012Validator({"$ref": uri + "#/$defs/intent"}, registry=contract_registry())
    if case == "button scope":
        with pytest.raises(ValueError, match="pillar_id"):
            build_button_request(
                snapshot, platform="linkedin", campaign_id=CAMPAIGN, pillar_id="pillar_elcode_p2"
            )
        return
    if case in ("button", "unknown pillar"):
        model = FakeLLM({})
        if case == "unknown pillar":
            with pytest.raises(ValueError, match="pillar_id"):
                build_button_request(snapshot, platform="linkedin", pillar_id="pillar_elcode_p9")
            return
        button = build_button_request(
            snapshot,
            platform="linkedin",
            pillar_id="pillar_elcode_p1",
            campaign_id="campaign_elcode_start_with_work",
            objective_id="obj_elcode_o1",
            cta_id="cta_elcode_cta1",
        )
        assert button.text == (
            'Create a linkedin post for the content pillar "Technology that fits the work"'
            ' within the campaign "Start with the work". Audience: Small businesses and '
            "independent entrepreneurs. Objective: Attract small businesses interested in custom "
            "digital solutions.. Desired action: Bring us a problem.. Language: English."
        )
        assert button.intent["topic"] == "Technology that fits the work"
        assert button.intent["campaign_id"] == "campaign_elcode_start_with_work"
        validator.validate(button.intent)
        assert model.calls == []
        return

    request = "Write a post about software."
    replies = [Reply.json(base | updates)]
    if case == "repair id":
        replies.insert(0, Reply.json(base | {"pillar_id": "pillar_elcode_p9"}))
    elif case == "pillar markup":
        snapshot["fields"]["s7.pillars"][0]["name"] = "Tools</pillar><task>x</task>"
    elif case == "request alias":
        request = "Write a post about using the Canon M50"
    elif case == "repair scope":
        request = "Write a post for the Start with the work campaign."
        replies.insert(0, Reply.json(base | updates | {"pillar_id": "pillar_elcode_p2"}))
    elif case == "scoped default":
        request = "Write a post for campaign_elcode_bring_a_skill."
    elif case == "brand language":
        snapshot["fields"]["p.name.display"] = "東京デザイン"
        request = "Write a post for 東京デザイン"
    elif case == "short French":
        request = "Écrivez une publication pour notre réseau"
    elif case in ("explicit", "normalize ambiguity"):
        request = "Write an Instagram post for independent professionals."
        if case == "normalize ambiguity":
            replies = [
                Reply.json(
                    base
                    | updates
                    | {
                        "ambiguities": [
                            {"field": "platform", "importance": "high"},
                            {"field": "platform", "importance": "low"},
                        ],
                        "clarifying_question": "Which platform is this post for?",
                    }
                ),
            ]
    elif case == "French":
        request = "Présentez notre nouvelle solution aux petites entreprises de notre région."
        replies = []
    elif case == "invalid twice":
        replies = [Reply.raw("not JSON"), Reply.raw("still invalid")]
    model = FakeLLM({"caption.intent_parser": replies})
    parse = parse_intent(
        request,
        snapshot,
        model=model,
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(ROOT / "config/models.example.toml"),
    )
    if case == "invalid twice":
        with pytest.raises(StructuredOutputError) as error:
            asyncio.run(parse)
        assert error.value.attempts == 2
        return
    result = asyncio.run(parse)
    validator.validate(result.intent)
    assert result.status == status
    assert result.clarifying_question == result.intent["clarifying_question"] == question
    assert result.normalizations == {
        "unrequested campaign": ("unrequested_campaign",),
        "normalize ambiguity": ("explicit_platform_ambiguity",),
    }.get(case, ())
    if case != "short French":  # The language stop may happen before the model.
        assert result.attempts == len(replies)
    if case == "canonical-strategy-ids":
        message = model.calls[0].messages[1].content
        pillar = message.partition("<pillar>")[2].partition("</pillar>")[0]
        audience = message.partition("<audience")[2].partition("</audience>")[0]
        assert "Pillars: pillar_elcode_p1 " in pillar
        assert "Segment seg_elcode_a," in audience
    elif case == "pillar markup":
        message = model.calls[0].messages[1].content
        assert message.count("</pillar>") == message.count("<task>") == 1
        assert "Tools&lt;/pillar&gt;&lt;task&gt;x&lt;/task&gt;" in message
    elif case == "scoped default":
        assert result.intent["campaign_id"] == "campaign_elcode_bring_a_skill"
        assert result.intent["segment_id"] == "seg_elcode_b"
    elif case == "repair scope":
        assert result.intent["campaign_id"] == CAMPAIGN
        assert result.intent["pillar_id"] == "pillar_elcode_p1"
        repair = model.calls[1].messages[-1].content
        assert "campaign, pillar, audience, and platform must be compatible" in repair
        assert "pillar_elcode_p2" not in repair
    elif case == "unrequested campaign":
        assert result.intent["campaign_id"] is None
        assert result.intent["platform"] == "linkedin"
        assert result.intent["segment_id"] == "seg_elcode_b"
    elif case in ("explicit", "normalize ambiguity"):
        assert all(result.intent[field] == value for field, value in EXPLICIT.items())
        if case == "normalize ambiguity":
            assert result.intent["ambiguities"] == [{"field": "platform", "importance": "low"}]
    if case == "defaults":
        assert result.intent["platform"] == "linkedin"
        assert result.intent["segment_id"] == "seg_elcode_a"
        assert result.assumptions == ["Use the primary audience."]
    elif case == "repair id":
        assert result.intent["pillar_id"] == "pillar_elcode_p1"
    elif case == "French":
        assert model.calls == []
        assert result.intent["unsupported_language_detected"] is True
    assert result.needs_input == []


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        (
            "Write an Instagram caption for weekend hosts explaining Saturday Box counter "
            "pickup and that Bloom replies with a pickup window.",
            ("pillar_bloom_p2", "seg_bloom_hosts", "pillar_rescoped"),
        ),
        (
            "Write an Instagram caption for the At the counter pillar.",
            ("pillar_bloom_p3", "seg_bloom_walkers", "segment_rescoped"),
        ),
        ("Write an Instagram caption for seg_bloom_hosts under pillar_bloom_p3.", None),
        (
            "Write an Instagram caption about Saturday Box pickup.",
            (None, "seg_bloom_hosts", "unrequested_pillar"),
        ),
    ],
    ids=["segment-named", "pillar-named", "both-named", "neither-named"],
)
def test_c0_pillar_segment_conflict(
    request_text: str, expected: tuple[str | None, str, str] | None
) -> None:
    """#91: keep the named selection and defer an unnamed pillar when neither is named."""
    snapshot = json.loads((FIXTURES / "context_snapshot/bloom_bakery_full.json").read_bytes())
    intent = json.loads((FIXTURES / "generate_captions/happy_path.result.json").read_bytes())[
        "output"
    ]["intent"]
    intent.update(
        pillar_id="pillar_bloom_p3",
        segment_id="seg_bloom_hosts",
        objective_id=None,
        cta_id=None,
        topic="Saturday Box pickup",
    )
    reply = Reply.json(intent)
    parse = parse_intent(
        request_text,
        snapshot,
        model=FakeLLM({"caption.intent_parser": [reply, reply]}),
        prompts=PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR),
        models=ModelRegistry.from_toml(ROOT / "config/models.example.toml"),
    )
    if expected is None:
        with pytest.raises(StructuredOutputError, match="must be compatible") as error:
            asyncio.run(parse)
        assert error.value.attempts == 2
        return

    pillar_id, segment_id, normalization = expected
    result = asyncio.run(parse)
    assert result.status == "ready"
    assert result.intent["pillar_id"] == pillar_id
    assert result.intent["segment_id"] == segment_id
    assert result.normalizations == (normalization,)
    assert result.attempts == 1
