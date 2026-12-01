"""Schema and semantic validation with a single output-repair budget (doc 12 §3.2)."""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice, pairwise
from typing import cast

from jsonschema import Draft202012Validator, ValidationError

from content_gen.contracts.boundary import contract_registry
from content_gen.ports.model import ChatMessage, ModelCall, ModelPort, ModelResponse
from content_gen.prompts.untrusted import contains_hidden_chars, wrap_untrusted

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


class _NonFiniteError(ValueError):
    pass


def _reject_constant(value: str) -> object:
    # Python's decoder otherwise accepts NaN/Infinity, which are not valid JSON.
    raise _NonFiniteError


def _parse_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise _NonFiniteError
    return result


def _schema_diagnostic(error: ValidationError) -> str:
    # Map keys can be model-controlled too. Only spell out properties named by the schema.
    properties = {key for rule, key in pairwise(error.absolute_schema_path) if rule == "properties"}
    path = "$"
    for key in error.absolute_path:
        if isinstance(key, int):
            path += f"[{key}]"
        elif key in properties:
            path += f".{key}"
        else:
            path += "[*]"
    rule = error.validator if isinstance(error.validator, str) else "schema constraint"
    return f"{path[:120]}: Failed schema rule: {rule}"


def _validate(
    raw: str, validator: Draft202012Validator
) -> tuple[dict[str, object] | None, list[str]]:
    try:
        parsed: object = json.loads(raw, parse_constant=_reject_constant, parse_float=_parse_float)
    except RecursionError:
        return None, ["$: JSON nesting too deep"]
    except _NonFiniteError:
        return None, ["$: Non-finite JSON number"]
    except ValueError:
        return None, ["$: Invalid JSON"]
    if not isinstance(parsed, dict):
        return None, ["$: Expected a JSON object"]
    # json.loads guarantees string object keys; values remain untrusted until validation.
    value = cast(dict[str, object], parsed)
    return value, [_schema_diagnostic(error) for error in islice(validator.iter_errors(value), 10)]


async def call_structured(
    model: ModelPort,
    call: ModelCall,
    messages: Sequence[ChatMessage],
    schema: Mapping[str, object],
    *,
    guided: bool,
    semantic: Callable[[dict[str, object]], list[str]] | None = None,
    safe_semantic_error: Callable[[str], bool] | None = None,
) -> StructuredResult:
    """Return only validated objects, repairing at most once.

    On StructuredOutputError the caller must keep its previous good state and fail
    the node. ModelError propagates unchanged; transport retries belong to the port,
    not this output-repair budget.

    An agent may allowlist exact code-authored diagnostics, including templates
    with validated ID or numeric details, for the repair instruction.
    """
    validator = _validator(schema)
    original_messages = tuple(messages)
    request_messages = original_messages
    responses: list[ModelResponse] = []
    repair_errors: tuple[str, ...] = ()
    for attempt in (1, 2):
        response = await model.chat(call, request_messages, json_schema=schema if guided else None)
        responses.append(response)
        value, errors = _validate(response.content, validator)
        prompt_errors = errors
        if value is not None and not errors:
            safe_errors = []
            if contains_hidden_chars(value):
                errors = ["$: Text fields must not contain control or invisible characters"]
            elif semantic is not None:
                # Keep detailed semantic diagnostics locally; callbacks can interpolate text.
                diagnostics = semantic(value)
                errors = [error[:200] for error in diagnostics]
                if safe_semantic_error is not None:
                    safe_errors = [
                        error[:200] for error in diagnostics if safe_semantic_error(error)
                    ]
            prompt_errors = safe_errors or ["$: Failed semantic validation"]
        if value is not None and not errors:
            return StructuredResult(value, attempt, repair_errors, tuple(responses))
        if attempt == 1:
            repair_errors = tuple(errors)
            request_messages = (
                *original_messages,
                ChatMessage("assistant", wrap_untrusted("document", response.content)),
                ChatMessage(
                    "user",
                    f"Your previous output failed: {'; '.join(prompt_errors)}. "
                    "Return corrected JSON only.",
                ),
            )
    raise StructuredOutputError(errors, attempts=2, raw_outputs=tuple(r.content for r in responses))
