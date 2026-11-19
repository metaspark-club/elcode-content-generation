"""Deterministic, scripted model ports with transport fault injection (#47)."""

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, field_validator

from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelResponse,
    Usage,
)


class FakeScriptError(AssertionError):
    """A missing reply or invalid script is a test setup error, not a model fault."""


@dataclass(frozen=True, slots=True)
class Reply:
    """Raw answer text or a transport failure; callers own output validation."""

    content: str = ""
    error_message: str | None = None
    retryable: bool = False

    @classmethod
    def json(cls, obj: object) -> Self:
        return cls(content=json.dumps(obj, ensure_ascii=False, sort_keys=True))

    @classmethod
    def raw(cls, text: str) -> Self:
        return cls(content=text)

    @classmethod
    def timeout(cls) -> Self:
        return cls(error_message="timeout", retryable=True)

    @classmethod
    def unavailable(cls) -> Self:
        return cls(error_message="model unavailable", retryable=True)

    @classmethod
    def error(cls, message: str) -> Self:
        return cls(error_message=message)


@dataclass(frozen=True, slots=True)
class RecordedCall:
    call: ModelCall
    messages: tuple[ChatMessage, ...]
    json_schema: Mapping[str, object] | None
    images: tuple[ImageInput, ...]


class _FileReplyBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _JsonReply(_FileReplyBase):
    kind: Literal["json"]
    body: dict[str, JsonValue]

    @field_validator("body")
    @classmethod
    def finite_body(cls, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        # JsonValue permits non-finite floats, including values nested in arrays/objects.
        json.dumps(body, allow_nan=False)
        return body


class _RawReply(_FileReplyBase):
    kind: Literal["raw"]
    text: str


class _TimeoutReply(_FileReplyBase):
    kind: Literal["timeout"]


class _UnavailableReply(_FileReplyBase):
    kind: Literal["unavailable"]


class _ErrorReply(_FileReplyBase):
    kind: Literal["error"]
    message: str


type _FileReply = Annotated[
    _JsonReply | _RawReply | _TimeoutReply | _UnavailableReply | _ErrorReply,
    Field(discriminator="kind"),
]


class _ScriptFile(RootModel[dict[str, Annotated[list[_FileReply], Field(min_length=1)]]]):
    model_config = ConfigDict(strict=True)


def _load_reply(reply: _FileReply) -> Reply:
    if isinstance(reply, _JsonReply):
        return Reply.json(reply.body)
    if isinstance(reply, _RawReply):
        return Reply.raw(reply.text)
    if isinstance(reply, _TimeoutReply):
        return Reply.timeout()
    if isinstance(reply, _UnavailableReply):
        return Reply.unavailable()
    return Reply.error(reply.message)


def _snapshot(value: object) -> object:
    """Snapshot schema containers without invoking arbitrary copy/pickle hooks."""
    if isinstance(value, Mapping):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_snapshot(item) for item in value]
    return value


class _ScriptEngine:
    def __init__(self, script: Mapping[str, Sequence[Reply]]) -> None:
        self._queues = {prompt_id: deque(replies) for prompt_id, replies in script.items()}
        self._call_counts: dict[str, int] = {}
        self.calls: list[RecordedCall] = []

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        """Load a strictly validated script; never turn malformed input into defaults."""
        try:
            script = _ScriptFile.model_validate_json(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FakeScriptError(f"Invalid fake model script {path}: {exc}") from exc
        return cls(
            {
                prompt_id: [_load_reply(reply) for reply in replies]
                for prompt_id, replies in script.root.items()
            }
        )

    def assert_exhausted(self) -> None:
        remaining = sorted(prompt_id for prompt_id, replies in self._queues.items() if replies)
        if remaining:
            raise FakeScriptError(f"Unconsumed replies for prompt_ids: {', '.join(remaining)}")

    def _respond(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
        images: Sequence[ImageInput] = (),
    ) -> ModelResponse:
        self.calls.append(
            RecordedCall(
                call=call,
                messages=tuple(messages),
                json_schema=(
                    {key: _snapshot(value) for key, value in json_schema.items()}
                    if json_schema is not None
                    else None
                ),
                images=tuple(images),
            )
        )
        prompt_id = call.prompt_ref.partition("@")[0]
        count = self._call_counts.get(prompt_id, 0) + 1
        self._call_counts[prompt_id] = count
        replies = self._queues.get(prompt_id)
        if not replies:
            raise FakeScriptError(f"No scripted reply for prompt_id {prompt_id!r} (call {count})")
        # Synchronous consumption: no await can interleave queue lookup and pop.
        reply = replies.popleft()
        if reply.error_message is not None:
            raise ModelError(reply.error_message, retryable=reply.retryable)
        return ModelResponse(
            content=reply.content,
            model_name=call.model_name,
            latency_ms=0,
            finish_reason="stop",
            usage=Usage(
                prompt_tokens=sum(len(message.content) for message in messages) // 4,
                completion_tokens=len(reply.content) // 4,
            ),
        )


class FakeLLM(_ScriptEngine):
    """Text ModelPort backed only by prompt-local scripted queues."""

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        return self._respond(call, messages, json_schema)


class FakeVisionLLM(_ScriptEngine):
    """VisionModelPort using the same script engine and recording input images."""

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        images: Sequence[ImageInput],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        return self._respond(call, messages, json_schema, images)
