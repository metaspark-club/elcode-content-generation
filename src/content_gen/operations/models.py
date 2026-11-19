"""Internal operation state, independent of transport and persistence."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

OperationStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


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
    result: dict[str, object] | None = None
    error: dict[str, object] | None = None
    warnings: list[str] = field(default_factory=list)
    needs_input: list[str] = field(default_factory=list)
    cancel_requested: bool = False
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    attempts: int = 0
