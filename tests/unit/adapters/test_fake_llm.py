"""Scripted model backends and fault injection required by #47."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from content_gen.adapters.fakes import FakeLLM, FakeScriptError, FakeVisionLLM, Reply
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelPort,
    Usage,
    VisionModelPort,
)

_: ModelPort = FakeLLM({})
_vision: VisionModelPort = FakeVisionLLM({})

_CALL = ModelCall(
    agent="C1",
    prompt_ref="example@1.0.0",
    model_alias="text-main",
    model_name="fake-model",
    temperature=0.0,
    top_p=1.0,
    max_tokens=100,
    seed=42,
    reasoning=False,
)
_MESSAGES = (ChatMessage(role="user", content="Return a scripted reply."),)


@pytest.mark.parametrize(
    ("reply", "expected", "error", "retryable"),
    [
        pytest.param(
            Reply.json({"b": 1, "a": "café"}), {"b": 1, "a": "café"}, None, False, id="json"
        ),
        pytest.param(Reply.raw('{"broken":'), '{"broken":', None, False, id="raw"),
        pytest.param(Reply.timeout(), None, "timeout", True, id="timeout"),
        pytest.param(Reply.unavailable(), None, "model unavailable", True, id="unavailable"),
        pytest.param(Reply.error("denied"), None, "denied", False, id="error"),
    ],
)
def test_reply_kinds(
    reply: Reply,
    expected: dict[str, str | int] | str | None,
    error: str | None,
    retryable: bool,
) -> None:
    """#47: raw deterministic answers and transport failures retain retry guidance."""
    fake = FakeLLM({"example": [reply]})
    if error is not None:
        with pytest.raises(ModelError, match=error) as exc:
            asyncio.run(fake.chat(_CALL, _MESSAGES, None))
        assert exc.value.retryable is retryable
    else:
        response = asyncio.run(fake.chat(_CALL, _MESSAGES, None))
        if isinstance(expected, dict):
            assert json.loads(response.content) == expected
            assert response.content == '{"a": "café", "b": 1}'
        else:
            assert response.content == expected
        assert response.model_name == _CALL.model_name
        assert response.latency_ms == 0
        assert response.finish_reason == "stop"
        assert response.usage == Usage(
            prompt_tokens=len(_MESSAGES[0].content) // 4,
            completion_tokens=len(response.content) // 4,
        )
    assert fake.calls[0].images == ()
    fake.assert_exhausted()


def test_script_behaviour() -> None:
    """#47: prompt-local FIFO, loud missing replies, exhaustion and vision recording."""
    fake = FakeVisionLLM(
        {"example": [Reply.raw("a1"), Reply.raw("a2")], "other": [Reply.raw("b1"), Reply.raw("b2")]}
    )
    other = replace(_CALL, prompt_ref="other@2.0.0")
    images = [ImageInput(asset_id="asset-1", s3_key="brand-1/image.png")]
    messages = list(_MESSAGES)
    required = ["answer"]
    schema: dict[str, object] = {
        "required": required,
        "allOf": (MappingProxyType({"type": "object"}),),
    }
    response = asyncio.run(fake.chat(_CALL, messages, images, MappingProxyType(schema)))
    assert response.content == "a1"
    messages.clear()
    images.clear()
    required.append("mutated")
    assert fake.calls[0].call == _CALL
    assert fake.calls[0].messages == _MESSAGES
    assert fake.calls[0].images == (ImageInput(asset_id="asset-1", s3_key="brand-1/image.png"),)
    assert fake.calls[0].json_schema == {"required": ["answer"], "allOf": [{"type": "object"}]}
    assert asyncio.run(fake.chat(other, _MESSAGES, (), None)).content == "b1"
    assert (
        asyncio.run(fake.chat(replace(_CALL, prompt_ref="example@2.0.0"), (), (), None)).content
        == "a2"
    )
    with pytest.raises(FakeScriptError, match=r"example.*3"):
        asyncio.run(fake.chat(_CALL, (), (), None))
    with pytest.raises(FakeScriptError, match=r"unknown.*1"):
        asyncio.run(fake.chat(replace(_CALL, prompt_ref="unknown@1.0.0"), (), (), None))
    with pytest.raises(FakeScriptError, match="other"):
        fake.assert_exhausted()
    assert asyncio.run(fake.chat(other, (), (), None)).content == "b2"
    fake.assert_exhausted()
    assert len(fake.calls) == 6


@pytest.mark.parametrize(
    "invalid_script",
    [
        pytest.param('{"example": [{"kind": "unknown"}]}', id="unknown-kind"),
        pytest.param('{"example": [{"kind": "timeout", "text": "x"}]}', id="extra-field"),
        pytest.param('{"example": []}', id="empty-replies"),
        pytest.param('{"example": [{"kind": "json", "body": []}]}', id="non-object-body"),
        pytest.param('{"example": [{"kind": "json", "body": {"value": NaN}}]}', id="nan-body"),
    ],
)
def test_from_file(tmp_path: Path, invalid_script: str) -> None:
    """#47 review: valid scripts load; malformed scripts fail with their file path."""
    path = Path(__file__).resolve().parents[2] / "fixtures" / "fake_llm" / "example.json"
    fake = FakeLLM.from_file(path)
    response = asyncio.run(fake.chat(_CALL, (), None))
    assert json.loads(response.content) == {"answer": "scripted"}
    assert asyncio.run(fake.chat(_CALL, (), None)).content == '{"answer":'
    with pytest.raises(ModelError, match="timeout") as exc:
        asyncio.run(fake.chat(_CALL, (), None))
    assert exc.value.retryable is True
    fake.assert_exhausted()

    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(invalid_script, encoding="utf-8")
    with pytest.raises(FakeScriptError) as invalid:
        FakeLLM.from_file(invalid_path)
    assert str(invalid_path) in str(invalid.value)
