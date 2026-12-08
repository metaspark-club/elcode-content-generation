"""Internal operation state, independent of transport and persistence."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

OperationStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
TerminalStatus = Literal["succeeded", "failed", "cancelled"]
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    NEEDS_INPUT = "needs_input"
    UNAVAILABLE = "unavailable"
    INTERNAL = "internal"
    INVALID_OUTPUT = "invalid_output"
    TIMEOUT = "timeout"
    REQUEST_CONFLICT = "request_conflict"
    NOT_FOUND = "not_found"
    UNAUTHORIZED = "unauthorized"


@dataclass(frozen=True)
class TerminalOutcome:
    state: TerminalStatus
    output: dict[str, object] | None = None
    error: dict[str, object] | None = None
    provenance: dict[str, object] = field(default_factory=dict)
    receipts: dict[str, str] = field(default_factory=dict)


def operation_error(
    code: ErrorCode,
    message: str,
    details: dict[str, object] | None = None,
    *,
    retryable: bool | None = None,
) -> dict[str, object]:
    error: dict[str, object] = {
        "code": code.value,
        "message": message[:2000] or code.value,
        "retryable": code in (ErrorCode.UNAVAILABLE, ErrorCode.INTERNAL)
        if retryable is None
        else retryable,
    }
    if details is not None:
        error["details"] = details
    return error


def failed(
    code: ErrorCode,
    message: str,
    details: dict[str, object] | None = None,
    *,
    retryable: bool | None = None,
) -> TerminalOutcome:
    return TerminalOutcome(
        "failed", error=operation_error(code, message, details, retryable=retryable)
    )


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Progress:
    done: int = 0
    total: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.done <= self.total:
            raise ValueError("Progress must satisfy 0 <= done <= total")


@dataclass
class OperationRecord:
    operation_id: str
    request_id: str
    input_hash: str
    operation_type: str
    brand_id: str
    request: dict[str, object]
    status: OperationStatus = "queued"
    stage: str = "queued"
    progress: Progress = field(default_factory=Progress)
    outcome: TerminalOutcome | None = None
    cancel_requested: bool = False
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    attempts: int = 0

    @property
    def error(self) -> dict[str, object] | None:
        return self.outcome.error if self.outcome else None
