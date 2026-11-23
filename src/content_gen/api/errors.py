"""Transport errors for the shared operations API."""

import logging

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.responses import Response

from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import validate_shared
from content_gen.operations.models import ErrorCode, operation_error

logger = logging.getLogger(__name__)

HTTP_STATUS = {
    ErrorCode.INVALID_REQUEST: 422,
    ErrorCode.UNSUPPORTED_LANGUAGE: 422,
    ErrorCode.NEEDS_INPUT: 422,
    ErrorCode.UNAVAILABLE: 503,
    ErrorCode.INTERNAL: 500,
    ErrorCode.INVALID_OUTPUT: 500,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.REQUEST_CONFLICT: 409,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.UNAUTHORIZED: 401,
}


class APIError(Exception):
    def __init__(
        self, code: ErrorCode, message: str, details: dict[str, object] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.error = operation_error(code, message, details)


def error_response(exc: APIError) -> JSONResponse:
    validate_shared("error", exc.error)
    return JSONResponse(status_code=HTTP_STATUS[exc.code], content=exc.error)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        return error_response(exc)

    @app.exception_handler(HTTPException)
    async def handle_http_error(request: Request, exc: HTTPException) -> Response:
        if request.url.path != "/v1" and not request.url.path.startswith("/v1/"):
            return await http_exception_handler(request, exc)
        code = ErrorCode.NOT_FOUND if exc.status_code == 404 else ErrorCode.INVALID_REQUEST
        error = operation_error(code, str(exc.detail))
        validate_shared("error", error)
        return JSONResponse(status_code=exc.status_code, content=error, headers=exc.headers)

    @app.exception_handler(ContractViolation)
    async def handle_contract_error(request: Request, exc: ContractViolation) -> JSONResponse:
        logger.warning("Response failed %s validation", exc.schema)
        return error_response(APIError(ErrorCode.INVALID_OUTPUT, "Result failed output validation"))

    @app.exception_handler(RequestValidationError)
    async def handle_request_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(
            APIError(
                ErrorCode.INVALID_REQUEST,
                "Invalid request body",
                {
                    "violations": [
                        {
                            "path": ".".join(str(part) for part in error["loc"]),
                            "message": error["msg"],
                        }
                        for error in exc.errors()[:10]
                    ]
                },
            )
        )

    @app.exception_handler(Exception)
    async def handle_internal_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Internal request error (%s)", type(exc).__name__)
        return error_response(APIError(ErrorCode.INTERNAL, "Internal request error"))
