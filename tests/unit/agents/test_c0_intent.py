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
FACT = [{"type": "offer", "text": "EL-OS is designed as modular custom software."}]


@pytest.mark.parametrize(
    ("case", "updates", "status", "question"),
    [
        ("button", {}, "ready", None),
        ("unknown pillar", {}, "error", None),
        ("defaults", {"assumptions": ["Use the primary audience."]}, "ready", None),
        ("repair id", {"pillar_id": "pillar_elcode_p1"}, "ready", None),
        ("high", {"ambiguities": HIGH, "clarifying_question": QUESTION}, "clarify", QUESTION),
        ("fallback", {"ambiguities": HIGH, "requested_claims": TRAP}, "clarify", FALLBACK),
        ("claim trap", {"requested_claims": TRAP}, "ready", None),
        ("supported claim", {"requested_claims": FACT}, "ready", None),
        ("French", {}, "unsupported_language", None),
        ("model language", {"unsupported_language_detected": True}, "unsupported_language", None),
        ("invalid twice", {}, "error", None),
    ],
)
def test_c0_entry_paths(
    case: str, updates: dict[str, object], status: str, question: str | None
) -> None:
    """Doc 12 C0 / #57: defaults, stop conditions, claim screening and one repair."""
    snapshot = json.loads((FIXTURES / "context_snapshot/elcode_full.json").read_bytes())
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
    assert result.attempts == len(replies)
    if case == "defaults":
        assert result.intent["platform"] == "linkedin"
        assert result.intent["segment_id"] == "seg_elcode_a"
        assert result.assumptions == ["Use the primary audience."]
    elif case == "repair id":
        assert result.intent["pillar_id"] == "pillar_elcode_p1"
    elif case == "French":
        assert model.calls == []
        assert result.intent["unsupported_language_detected"] is True
    if case == "claim trap":
        (item,) = result.needs_input
        assert "fact_ledger" in item
        assert "save 50% on EL-OS" in item
    else:
        assert result.needs_input == []
