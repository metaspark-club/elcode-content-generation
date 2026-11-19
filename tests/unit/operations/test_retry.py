"""Retry budget checks for #39, without models or real delays."""

import asyncio
from collections.abc import Iterable, Mapping, Sequence

import pytest

from content_gen.operations.retry import QualityBudget, QualityBudgetExceeded, RetryingModelPort
from content_gen.ports.model import ChatMessage, ModelCall, ModelError, ModelResponse, Usage

CALL = ModelCall("test", "test@1.0.0", "fake", "fake", 0.0, 1.0, 10, None, False)
SUCCESS = ModelResponse("ok", Usage(1, 1), "fake", 0, "stop")
TRANSIENT = ModelError("temporary failure", retryable=True)
PERMANENT = ModelError("permanent failure")
EXHAUSTED = ModelError("last temporary failure", retryable=True)


class ScriptedModel:
    """A local ModelPort fake returning the scripted transport outcomes."""

    def __init__(self, outcomes: Iterable[ModelResponse | ModelError]) -> None:
        self.outcomes = iter(outcomes)
        self.attempts = 0

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        self.attempts += 1
        outcome = next(self.outcomes)
        if isinstance(outcome, ModelError):
            raise outcome
        return outcome


@pytest.mark.parametrize(
    ("outcomes", "expected_error", "attempts", "delays"),
    [
        pytest.param((TRANSIENT, TRANSIENT, SUCCESS), None, 3, [0.5, 1.0], id="recover"),
        pytest.param((PERMANENT,), PERMANENT, 1, [], id="permanent"),
        pytest.param((TRANSIENT, TRANSIENT, EXHAUSTED), EXHAUSTED, 3, [0.5, 1.0], id="exhausted"),
    ],
)
def test_transport_retry(
    outcomes: tuple[ModelResponse | ModelError, ...],
    expected_error: ModelError | None,
    attempts: int,
    delays: list[float],
) -> None:
    """Protects #39: only retryable transport failures get bounded exponential backoff."""
    observed_delays: list[float] = []

    async def record_delay(delay: float) -> None:
        observed_delays.append(delay)

    model = ScriptedModel(outcomes)
    retrying = RetryingModelPort(model, sleep=record_delay)
    if expected_error is None:
        assert asyncio.run(retrying.chat(CALL, (), None)) == SUCCESS
    else:
        with pytest.raises(ModelError) as caught:
            asyncio.run(retrying.chat(CALL, (), None))
        assert caught.value is expected_error
    assert model.attempts == attempts
    assert observed_delays == delays


def test_quality_budget() -> None:
    """Protects #39: the quality loop permits two retries, not a third."""
    budget = QualityBudget(2)
    budget.spend()
    budget.spend()
    with pytest.raises(QualityBudgetExceeded):
        budget.spend()
