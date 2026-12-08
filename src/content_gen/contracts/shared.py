"""Offline JSON Schema boundary for the shared operation protocol."""

import json
from functools import cache
from itertools import islice
from pathlib import Path
from typing import Literal, get_args

from elcode_contracts import OperationRequest
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource
from referencing.jsonschema import Schema

from .boundary import ContractViolation

SHARED_CONTRACTS = Path(__file__).resolve().parents[3] / "vendor/elcode-contracts"
ContentOperation = Literal[
    "content.generate_captions",
    "content.rewrite_caption_field",
    "content.clarify",
    "content.generate_visual_draft",
    "content.regenerate_background",
    "content.remove_background",
    "content.interpret_feedback",
]
CONTENT_OPERATIONS: frozenset[str] = frozenset(get_args(ContentOperation))


class UnsupportedLanguageError(ValueError):
    """The content input explicitly requests a language other than English."""


@cache
def _validators() -> dict[str, Draft202012Validator]:
    schemas: dict[str, dict[str, object]] = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((SHARED_CONTRACTS / "schemas").glob("*.json"))
    }
    # Add the scalar constraints omitted by 0.3.0 before registering nested references.
    schemas["content-date"]["format"] = "date"
    for name in (
        "uuid",
        "operation-id",
        "content-id",
        "content-fact-id",
        "content-asset-id",
        "content-hash",
        "input-hash",
    ):
        # Python's $ also matches just before a trailing newline.
        schemas[name]["pattern"] = str(schemas[name]["pattern"]).removesuffix("$") + r"\Z"
    formats = FormatChecker()
    registry = Registry[Schema]().with_resources(
        (f"{name}.json", Resource.from_contents(schema)) for name, schema in schemas.items()
    )
    return {
        name: Draft202012Validator(schema, registry=registry, format_checker=formats)
        for name, schema in schemas.items()
    }


def find_nul(value: object, path: str = "$") -> str | None:
    if isinstance(value, str):
        return path if "\x00" in value else None
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and "\x00" in key:
                return f"{path}.<key>"
            if (found := find_nul(item, f"{path}.{key}")) is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if (found := find_nul(item, f"{path}[{index}]")) is not None:
                return found
    return None


def validate_shared(schema: str, payload: object) -> None:
    """Validate against a shared schema by filename stem, with local references only."""
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ContractViolation(schema, [("$", "Expected valid UTF-8 JSON data")]) from exc
    if (path := find_nul(payload)) is not None:
        raise ContractViolation(schema, [(path, "JSON must not contain NUL characters")])
    errors = [
        (error.json_path, error.message)
        for error in islice(_validators()[schema].iter_errors(payload), 10)
    ]
    if errors:
        raise ContractViolation(schema, errors)


def operation_schema(operation_type: str, direction: Literal["input", "output"]) -> str:
    return operation_type.replace(".", "-").replace("_", "-") + f"-{direction}"


def parse_request(payload: object) -> OperationRequest:
    """Validate both the envelope and its dispatched content input."""
    validate_shared("operation-request", payload)
    request = OperationRequest.model_validate(payload)
    if request.operation_type not in CONTENT_OPERATIONS:
        raise ContractViolation(
            "operation-request", [("$.operation_type", "Operation is not served here")]
        )
    if isinstance(request.input.get("language"), str) and request.input["language"] != "en":
        raise UnsupportedLanguageError("Only English is supported")
    validate_shared(operation_schema(request.operation_type, "input"), request.input)
    return request
