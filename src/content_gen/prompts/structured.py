"""Schema and semantic validation with a single output-repair budget (doc 12 §3.2)."""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import cast

from jsonschema import Draft202012Validator

from content_gen.contracts.boundary import contract_registry
from content_gen.ports.model import ChatMessage, ModelCall, ModelPort, ModelResponse

# Validators retain their schema objects, so these identity keys cannot be reused.
_VALIDATORS: dict[int, Draft202012Validator] = {}


def _validator(schema: Mapping[str, object]) -> Draft202012Validator:
    key = id(schema)
    if key not in _VALIDATORS:
        _VALIDATORS[key] = Draft202012Validator(
            schema,
            registry=contract_registry(),
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
    return _VALIDATORS[key]


@dataclass(frozen=True, slots=True)
class StructuredResult:
    value: dict[str, object]
    attempts: int
    repair_errors: tuple[str, ...]
    responses: tuple[ModelResponse, ...]


class StructuredOutputError(ValueError):
    """Both outputs failed validation; no value is safe to pass downstream."""

    def __init__(self, errors: list[str], attempts: int, raw_outputs: tuple[str, ...]) -> None:
        self.errors = errors
        self.attempts = attempts
        self.raw_outputs = raw_outputs
        super().__init__(f"Structured output failed after {attempts} attempts: {'; '.join(errors)}")


def _reject_constant(value: str) -> object:
    # Python's decoder otherwise accepts NaN/Infinity, which are not valid JSON.
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite JSON number: {value[:80]}")
    return result


def _validate(
    raw: str,
    validator: Draft202012Validator,
    semantic: Callable[[dict[str, object]], list[str]] | None,
) -> tuple[dict[str, object] | None, list[str]]:
    try:
        parsed: object = json.loads(raw, parse_constant=_reject_constant, parse_float=_parse_float)
    except RecursionError:
        return None, ["JSON nesting too deep"]
    except ValueError as exc:
        return None, [f"Invalid JSON: {exc}"[:200]]
    if not isinstance(parsed, dict):
        return None, ["Expected a JSON object"]
    # json.loads guarantees string object keys; values remain untrusted until validation.
    value = cast(dict[str, object], parsed)
    errors = [
        f"{error.json_path[:120]}: {error.message[:200]}"
        for error in islice(validator.iter_errors(value), 10)
    ]
    if not errors and semantic is not None:
        errors = [error[:200] for error in semantic(value)]
    return value, errors


async def call_structured(
    model: ModelPort,
    call: ModelCall,
    messages: Sequence[ChatMessage],
    schema: Mapping[str, object],
    *,
    guided: bool,
    semantic: Callable[[dict[str, object]], list[str]] | None = None,
) -> StructuredResult:
    """Return only validated objects, repairing at most once.

    On StructuredOutputError the caller must keep its previous good state and fail
    the node. ModelError propagates unchanged; transport retries belong to the port,
    not this output-repair budget.
    """
    validator = _validator(schema)
    original_messages = tuple(messages)
    request_messages = original_messages
    responses: list[ModelResponse] = []
    repair_errors: tuple[str, ...] = ()
    for attempt in (1, 2):
        response = await model.chat(call, request_messages, json_schema=schema if guided else None)
        responses.append(response)
        value, errors = _validate(response.content, validator, semantic)
        if value is not None and not errors:
            return StructuredResult(value, attempt, repair_errors, tuple(responses))
        if attempt == 1:
            repair_errors = tuple(errors)
            request_messages = (
                *original_messages,
                ChatMessage("assistant", response.content),
                ChatMessage(
                    "user",
                    f"Your previous output failed: {'; '.join(errors)}. "
                    "Return corrected JSON only.",
                ),
            )
    raise StructuredOutputError(errors, attempts=2, raw_outputs=tuple(r.content for r in responses))
