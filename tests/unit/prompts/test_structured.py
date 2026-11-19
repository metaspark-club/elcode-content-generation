"""Structured-output boundary scenarios (doc 12 §3.2 / #55)."""

import asyncio
from collections.abc import Callable

import pytest

from content_gen.adapters.fakes import FakeLLM, Reply
from content_gen.ports.model import ChatMessage, ModelCall, ModelError
from content_gen.prompts.semantic import not_english, unknown_fact_ids
from content_gen.prompts.structured import StructuredOutputError, call_structured

_CALL = ModelCall(
    agent="C3",
    prompt_ref="example@1.0.0",
    model_alias="text-main",
    model_name="fake",
    temperature=0.0,
    top_p=1.0,
    max_tokens=200,
    seed=1,
    reasoning=False,
)
_MESSAGES = (ChatMessage("system", "Return JSON only."), ChatMessage("user", "Write a caption."))
_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "fact_id": {"type": "string"}},
    "required": ["text", "fact_id"],
    "additionalProperties": False,
}
_GOOD = Reply.json({"text": "This is a caption for you to share today.", "fact_id": "fact-1"})


@pytest.mark.parametrize(
    ("replies", "guided", "semantic", "expected", "error_fragment"),
    [
        pytest.param((_GOOD,), True, None, 1, "", id="valid-first-try"),
        pytest.param((_GOOD,), False, None, 1, "", id="unguided"),
        pytest.param((Reply.raw("not JSON"), _GOOD), True, None, 2, "JSON", id="repair-json"),
        pytest.param((Reply.json([]), _GOOD), True, None, 2, "object", id="repair-array"),
        pytest.param(
            (Reply.json({"text": 5}), Reply.json({"text": 6})),
            True,
            None,
            StructuredOutputError,
            "$.text",
            id="schema-fails-twice",
        ),
        pytest.param(
            (Reply.json({"text": "A caption", "fact_id": "unknown-fact"}), _GOOD),
            True,
            lambda value: unknown_fact_ids([str(value["fact_id"])], ["fact-1"]),
            2,
            "unknown-fact",
            id="repair-unknown-fact",
        ),
        pytest.param(
            (
                Reply.json(
                    {"text": "هذا نص عربي طويل وليس باللغة الإنجليزية", "fact_id": "fact-1"}
                ),
                _GOOD,
            ),
            True,
            lambda value: not_english({"text": str(value["text"])}),
            2,
            "English",
            id="repair-non-english",
        ),
        pytest.param(
            (Reply.timeout(),), True, None, ModelError, "timeout", id="transport-propagates"
        ),
    ],
)
def test_call_structured(
    replies: tuple[Reply, ...],
    guided: bool,
    semantic: Callable[[dict[str, object]], list[str]] | None,
    expected: int | type[StructuredOutputError] | type[ModelError],
    error_fragment: str,
) -> None:
    """Protect doc 12 §3.2 / #55: validate, repair once, never return invalid output."""
    model = FakeLLM({"example": replies})
    invocation = call_structured(model, _CALL, _MESSAGES, _SCHEMA, guided=guided, semantic=semantic)
    if isinstance(expected, int):
        result = asyncio.run(invocation)
        assert result.attempts == expected
        assert result.value == {
            "text": "This is a caption for you to share today.",
            "fact_id": "fact-1",
        }
        assert tuple(response.content for response in result.responses) == tuple(
            reply.content for reply in replies
        )
        if expected == 1:
            assert result.repair_errors == ()
        else:
            assert error_fragment in "; ".join(result.repair_errors)
    else:
        with pytest.raises(expected) as exc_info:
            asyncio.run(invocation)
        if isinstance(exc_info.value, StructuredOutputError):
            assert exc_info.value.attempts == 2
            assert error_fragment in "; ".join(exc_info.value.errors)
            assert exc_info.value.raw_outputs == tuple(reply.content for reply in replies)
        else:
            assert isinstance(exc_info.value, ModelError)
            assert str(exc_info.value) == "timeout"
            assert exc_info.value.retryable

    model.assert_exhausted()
    assert len(model.calls) == len(replies)
    assert all(record.call == _CALL for record in model.calls)
    assert all(record.json_schema == (_SCHEMA if guided else None) for record in model.calls)
    assert model.calls[0].messages == _MESSAGES
    if len(replies) == 2:
        repair_messages = model.calls[1].messages
        assert repair_messages[:-2] == _MESSAGES
        assert repair_messages[-2] == ChatMessage("assistant", replies[0].content)
        assert repair_messages[-1].role == "user"
        assert repair_messages[-1].content.startswith("Your previous output failed:")
        assert repair_messages[-1].content.endswith(". Return corrected JSON only.")
