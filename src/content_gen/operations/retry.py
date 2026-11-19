"""Separate budgets for model transport retries and quality loops (#39)."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from math import isfinite

from content_gen.ports.model import ChatMessage, ModelCall, ModelError, ModelPort, ModelResponse


class RetryingModelPort:
    def __init__(
        self,
        inner: ModelPort,
        *,
        max_attempts: int = 3,
        base_delay_s: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("Model attempt limit must be positive")
        if not isfinite(base_delay_s) or base_delay_s < 0:
            raise ValueError("Retry delay must be finite and nonnegative")
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._sleep = sleep

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        delay = self._base_delay_s
        for _ in range(self._max_attempts - 1):
            try:
                return await self._inner.chat(call, messages, json_schema)
            except ModelError as exc:
                if not exc.retryable:
                    raise
            await self._sleep(delay)
            delay *= 2
        return await self._inner.chat(call, messages, json_schema)


# The public name follows the quality-budget interface (#39).
class QualityBudgetExceeded(Exception):  # noqa: N818
    """The quality loop has used all of its retries."""


class QualityBudget:
    def __init__(self, limit: int = 2) -> None:
        if limit < 0:
            raise ValueError("Quality retry limit must be nonnegative")
        self._remaining = limit

    def spend(self) -> None:
        if not self._remaining:
            raise QualityBudgetExceeded("Quality retry budget exhausted")
        self._remaining -= 1
