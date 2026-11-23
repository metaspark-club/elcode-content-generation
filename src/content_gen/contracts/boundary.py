"""Offline JSON Schema validation for the service-owned agent shapes."""

import json
from functools import cache
from itertools import islice
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import Schema


# The public exception name is fixed by the contracts boundary API.
class ContractViolation(ValueError):  # noqa: N818
    """A schema violation with at most ten JSON-path/message pairs."""

    def __init__(self, schema: str, errors: list[tuple[str, str]]) -> None:
        self.schema = schema
        self.errors = errors[:10]
        details = "; ".join(f"{path}: {message}" for path, message in self.errors)
        super().__init__(f"Contract violation in {schema}: {details}")


@cache
def _contract_schemas() -> dict[str, dict[str, object]]:
    # The vendored contracts live beside src/, independent of the caller's CWD.
    root = Path(__file__).resolve().parents[3] / "contracts"
    schemas: dict[str, dict[str, object]] = {
        path.relative_to(root).as_posix(): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "schemas").rglob("*.schema.json"))
    }
    return schemas


@cache
def contract_registry() -> Registry[Schema]:
    """Return the shared offline registry of vendored contracts, indexed by $id."""
    # No retrieve callback: references resolve locally by $id, never over the network.
    return Registry[Schema]().with_resources(
        (str(schema["$id"]), Resource.from_contents(schema))
        for schema in _contract_schemas().values()
    )


@cache
def _validator(schema: str, definition: str | None) -> Draft202012Validator:
    document = _contract_schemas()[schema]
    if definition is not None:
        document = {"$ref": f"{document['$id']}#/$defs/{definition}"}
    return Draft202012Validator(document, registry=contract_registry())


def validate_payload(schema: str, payload: object, *, definition: str | None = None) -> None:
    """Validate against a vendored schema path relative to contracts/."""
    errors = [
        (error.json_path, error.message)
        for error in islice(_validator(schema, definition).iter_errors(payload), 10)
    ]
    if errors:
        raise ContractViolation(schema, errors)
