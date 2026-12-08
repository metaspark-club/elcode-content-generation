"""Schema and semantic validation with a single output-repair budget (doc 12 §3.2)."""

import json
import logging
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import islice, pairwise
from typing import cast

from jsonschema import Draft202012Validator, ValidationError

from content_gen.contracts.boundary import contract_registry
from content_gen.ports.model import ChatMessage, ModelCall, ModelPort, ModelResponse
from content_gen.prompts.untrusted import contains_hidden_chars, wrap_untrusted

logger = logging.getLogger(__name__)
structured_operation_id: ContextVar[str | None] = ContextVar(
    "structured_operation_id", default=None
)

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


@dataclass(frozen=True, slots=True)
class ValidationDiagnostic:
    """A code-owned failure code, safe JSON path and human-readable message."""

    code: str
    path: str
    message: str

    def report_detail(self) -> str:
        return f"{self.code}@{self.path}"


class StructuredOutputError(ValueError):
    """Both outputs failed validation; no value is safe to pass downstream."""

    def __init__(
        self,
        errors: list[str],
        attempts: int,
        raw_outputs: tuple[str, ...],
        *,
        failure_detail: tuple[str, ...] = (),
    ) -> None:
        self.errors = errors
        self.attempts = attempts
        self.raw_outputs = raw_outputs
        self.failure_detail = failure_detail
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


def _schema_diagnostic(error: ValidationError) -> ValidationDiagnostic:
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
    path = path[:120]
    required = error.validator_value
    if error.validator == "required" and isinstance(required, list):
        # jsonschema emits one error per missing key. Match its diagnostic against
        # the schema's required names so no model-supplied text can enter the repair.
        for key in required:
            if isinstance(key, str) and error.message == f"{key!r} is a required property":
                return ValidationDiagnostic(
                    "schema:required",
                    f"{path}.{key}"[:120],
                    f"{path}: missing required property {key!r}",
                )
    rule = error.validator if isinstance(error.validator, str) else "schema constraint"
    return ValidationDiagnostic(f"schema:{rule}", path, f"{path}: Failed schema rule: {rule}")


def _validate(
    raw: str,
    validator: Draft202012Validator,
    normalize: Callable[[dict[str, object]], None] | None,
) -> tuple[dict[str, object] | None, list[ValidationDiagnostic]]:
    try:
        parsed: object = json.loads(raw, parse_constant=_reject_constant, parse_float=_parse_float)
    except RecursionError:
        return None, [ValidationDiagnostic("json:nesting", "$", "$: JSON nesting too deep")]
    except _NonFiniteError:
        return None, [ValidationDiagnostic("json:non_finite", "$", "$: Non-finite JSON number")]
    except ValueError:
        return None, [ValidationDiagnostic("json:invalid", "$", "$: Invalid JSON")]
    if not isinstance(parsed, dict):
        return None, [ValidationDiagnostic("json:object", "$", "$: Expected a JSON object")]
    # json.loads guarantees string object keys; values remain untrusted until validation.
    value = cast(dict[str, object], parsed)
    if normalize is not None:
        normalize(value)
    return value, [_schema_diagnostic(error) for error in islice(validator.iter_errors(value), 10)]


async def call_structured(
    model: ModelPort,
    call: ModelCall,
    messages: Sequence[ChatMessage],
    schema: Mapping[str, object],
    *,
    guided: bool,
    normalize: Callable[[dict[str, object]], None] | None = None,
    semantic: Callable[[dict[str, object]], Sequence[str | ValidationDiagnostic]] | None = None,
    safe_semantic_error: Callable[[str], bool] | None = None,
    safe_semantic_codes: Collection[str] = (),
) -> StructuredResult:
    """Return only validated objects, repairing at most once.

    On StructuredOutputError the caller must keep its previous good state and fail
    the node. ModelError propagates unchanged; transport retries belong to the port,
    not this output-repair budget.

    An agent may allowlist code-authored diagnostics by message or code for the
    repair instruction. Diagnostic codes and paths must exclude model text.
    Optional normalization runs before the same schema and semantic checks.
    """
    validator = _validator(schema)
    original_messages = tuple(messages)
    request_messages = original_messages
    responses: list[ModelResponse] = []
    failure_detail: list[str] = []
    repair_errors: tuple[str, ...] = ()
    for attempt in (1, 2):
        response = await model.chat(call, request_messages, json_schema=schema if guided else None)
        responses.append(response)
        value, schema_errors = _validate(response.content, validator, normalize)
        errors = [error.message for error in schema_errors]
        prompt_errors = errors
        detail = schema_errors[0].report_detail() if schema_errors else "semantic:validation@$"
        if value is not None and not errors:
            safe_errors = []
            if contains_hidden_chars(value):
                errors = ["$: Text fields must not contain control or invisible characters"]
                detail = "semantic:hidden_characters@$"
            elif semantic is not None:
                # Keep detailed semantic diagnostics locally; callbacks can interpolate text.
                diagnostics = semantic(value)
                if diagnostics and isinstance(first := diagnostics[0], ValidationDiagnostic):
                    detail = first.report_detail()
                for error in diagnostics:
                    if isinstance(error, ValidationDiagnostic):
                        message = error.message[:200]
                        safe = error.code in safe_semantic_codes
                    else:
                        message = error[:200]
                        safe = safe_semantic_error is not None and safe_semantic_error(error)
                    errors.append(message)
                    if safe:
                        safe_errors.append(message)
            prompt_errors = safe_errors or ["$: Failed semantic validation"]
        if value is not None and not errors:
            return StructuredResult(value, attempt, repair_errors, tuple(responses))
        # One primary failure per response, in attempt order. Never store the messages here.
        failure_detail.append(detail)
        code, _, path = detail.partition("@")
        logger.warning(
            "structured_validation_failed",
            extra={
                "operation_id": structured_operation_id.get(),
                "agent": call.agent,
                "attempt": attempt,
                "validation_code": code,
                "validation_path": path,
            },
        )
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
    raise StructuredOutputError(
        errors,
        attempts=2,
        raw_outputs=tuple(r.content for r in responses),
        failure_detail=tuple(failure_detail),
    )
