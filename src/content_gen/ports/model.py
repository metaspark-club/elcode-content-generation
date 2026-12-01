"""Text and vision model interfaces (decisions #9 and #33)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class ImageInput:
    asset_id: str
    s3_key: str


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cost: float | None = None
    prompt_tokens_reported: bool = field(default=True, compare=False)
    completion_tokens_reported: bool = field(default=True, compare=False)


@dataclass(frozen=True, slots=True)
class ModelCall:
    agent: str
    prompt_ref: str
    model_alias: str
    model_name: str
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    reasoning: bool
    output_schema: str | None = None
    provider: str | None = None


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Raw answer text, excluding reasoning; the caller validates and repairs it."""

    content: str
    usage: Usage
    model_name: str
    latency_ms: int
    finish_reason: str
    cached: bool = False


class ModelFailureReason(StrEnum):
    """Code-owned failure categories safe to put in model call provenance."""

    TIMEOUT = "timeout"
    TRANSPORT = "transport"
    HTTP_STATUS = "http_status"
    INVALID_REQUEST = "invalid_request"
    MALFORMED_RESPONSE = "malformed_response"
    TRUNCATED_ANSWER = "truncated_answer"
    MISSING_ANSWER = "missing_answer"


class ModelError(Exception):
    """Transport failure with retry guidance and optional safe diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        reason: ModelFailureReason | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.reason = reason
        self.http_status = http_status


class ModelPort(Protocol):
    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse: ...


class VisionModelPort(Protocol):
    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        images: Sequence[ImageInput],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse: ...
