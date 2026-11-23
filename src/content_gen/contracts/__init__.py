"""Service-owned schema validation and shared contract violations."""

from .boundary import ContractViolation as ContractViolation
from .boundary import validate_payload as validate_payload

__all__ = ["ContractViolation", "validate_payload"]
