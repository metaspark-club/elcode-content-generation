"""Transport errors for the operations API.

Status is a local response model until upstream MI-001's operation-status is vendored.
``not_found`` and ``unauthorized`` (HTTP 401) are transport-only, not result-envelope
contract error codes. Authentication failures use the same error envelope with
``retryable=false`` and ``WWW-Authenticate: Bearer``; see ``api.auth``.
"""

from enum import StrEnum

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from content_gen.contracts import ContractViolation


class ErrorCode(StrEnum):
    """Code                 HTTP  Retryable  Meaning
    invalid_input          422   no         Request does not meet the contract
    unsupported_language   422   no         Only English is supported
    needs_input            422   no         Required context is missing
    cancelled              409   no         Work was cancelled
    model_unavailable      503   yes        Model unavailable or internal pipeline error
    output_invalid         500   no         Output failed contract validation
    timeout                504   yes        Execution exceeded its deadline
    idempotency_conflict   409   no         Request ID reused with a different hash
    not_found              404   no         Unknown operation (transport-only)

    Terminal operation errors travel in a result envelope with HTTP 200, not
    these transport statuses. Unexpected pipeline exceptions are logged with a
    traceback and mapped to model_unavailable with message "internal pipeline error".
    """

    INVALID_INPUT = "invalid_input"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    NEEDS_INPUT = "needs_input"
    CANCELLED = "cancelled"
    MODEL_UNAVAILABLE = "model_unavailable"
    OUTPUT_INVALID = "output_invalid"
    TIMEOUT = "timeout"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    NOT_FOUND = "not_found"


HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_INPUT: 422,
    ErrorCode.UNSUPPORTED_LANGUAGE: 422,
    ErrorCode.NEEDS_INPUT: 422,
    ErrorCode.CANCELLED: 409,
    ErrorCode.MODEL_UNAVAILABLE: 503,
    ErrorCode.OUTPUT_INVALID: 500,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.IDEMPOTENCY_CONFLICT: 409,
    ErrorCode.NOT_FOUND: 404,
}


RETRYABLE: dict[ErrorCode, bool] = {
    code: code in (ErrorCode.MODEL_UNAVAILABLE, ErrorCode.TIMEOUT) for code in ErrorCode
}


class ErrorDetail(BaseModel):
    path: str
    message: str


class ErrorBody(BaseModel):
    code: ErrorCode
    message: str
    retryable: bool = False
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class APIError(Exception):
    def __init__(
        self, code: ErrorCode, message: str, details: list[ErrorDetail] | None = None
    ) -> None:
        super().__init__(message)
        self.error = ErrorBody(
            code=code,
            message=message,
            retryable=RETRYABLE[code],
            details=details,
        )


def error_response(exc: APIError) -> JSONResponse:
    return JSONResponse(
        status_code=HTTP_STATUS[exc.error.code],
        content=ErrorResponse(error=exc.error).model_dump(mode="json", exclude_none=True),
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        return error_response(exc)

    @app.exception_handler(ContractViolation)
    async def handle_contract_error(request: Request, exc: ContractViolation) -> JSONResponse:
        return error_response(
            APIError(
                ErrorCode.INVALID_INPUT,
                "Request does not meet the contract",
                [ErrorDetail(path=path, message=message) for path, message in exc.errors[:10]],
            )
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(
            APIError(
                ErrorCode.INVALID_INPUT,
                "Invalid request body",
                [
                    ErrorDetail(
                        path=".".join(str(part) for part in error["loc"]), message=error["msg"]
                    )
                    for error in exc.errors()[:10]
                ],
            )
        )
