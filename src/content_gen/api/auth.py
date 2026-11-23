"""Pluggable service-to-service authentication for decision #34."""

from dataclasses import dataclass
from hmac import compare_digest
from typing import Protocol, cast

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import SecretStr

from content_gen.api.errors import APIError, error_response
from content_gen.operations.models import ErrorCode


class ServiceAuthenticator(Protocol):
    async def authenticate(self, request: Request) -> None:
        """Authenticate the caller, raising on failure."""
        ...


class ServiceAuthenticationError(Exception):
    """Transport-only authentication failure; never contains caller credentials."""


async def service_auth_error_response(request: Request, exc: Exception) -> JSONResponse:
    return error_response(APIError(ErrorCode.UNAUTHORIZED, "Service authentication required"))


@dataclass(frozen=True)
class SharedSecretAuthenticator:
    current_secret: SecretStr | None
    previous_secret: SecretStr | None = None
    disabled: bool = False

    async def authenticate(self, request: Request) -> None:
        if self.disabled:
            return
        token = request.headers.get("X-Service-Secret", "")
        if not token or any(character.isspace() for character in token):
            raise ServiceAuthenticationError
        candidate = token.encode("utf-8")
        matched = False
        for secret in (self.current_secret, self.previous_secret):
            if secret is not None:
                # Evaluate both secrets even when the current secret matches during rotation.
                matched |= compare_digest(candidate, secret.get_secret_value().encode("utf-8"))
        if not matched:
            raise ServiceAuthenticationError


async def require_service_auth(request: Request) -> None:
    authenticator = cast(ServiceAuthenticator, request.app.state.service_authenticator)
    await authenticator.authenticate(request)
