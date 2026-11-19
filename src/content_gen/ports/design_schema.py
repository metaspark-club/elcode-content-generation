"""Validation boundary for editable design documents."""

from collections.abc import Mapping
from typing import Protocol


class DesignSchemaPort(Protocol):
    def validate(self, design: Mapping[str, object]) -> None:
        """Raise content_gen.contracts.ContractViolation if the design is invalid."""
        ...
