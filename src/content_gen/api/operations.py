"""HTTP transport for the shared content operation protocol."""

from typing import Annotated, cast

from fastapi import APIRouter, BackgroundTasks, Body, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from content_gen.api.auth import require_service_auth
from content_gen.api.errors import APIError
from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import UnsupportedLanguageError
from content_gen.operations.executor import Executor, ExecutorFactory
from content_gen.operations.models import ErrorCode, OperationRecord
from content_gen.operations.requests import parse_content_request
from content_gen.operations.serialization import result_body, status_body, submission_body
from content_gen.operations.store import IdempotencyConflict, OperationStore
from content_gen.prompts.untrusted import contains_hidden_chars

v1_router = APIRouter(prefix="/v1", dependencies=[Depends(require_service_auth)])


def get_store(request: Request) -> OperationStore:
    return cast(OperationStore, request.app.state.operation_store)


StoreDependency = Annotated[OperationStore, Depends(get_store)]


def get_executor(request: Request, tasks: BackgroundTasks, store: StoreDependency) -> Executor:
    factory = cast(ExecutorFactory, request.app.state.executor_factory)
    return factory(store, tasks)


async def require_operation(store: OperationStore, operation_id: str) -> OperationRecord:
    record = await store.get(operation_id)
    if record is None or record.request.get("schema_version") != 2:
        raise APIError(ErrorCode.NOT_FOUND, "Operation not found")
    return record


def _find_nul(value: object, path: str = "$") -> str | None:
    if isinstance(value, str):
        return path if "\u0000" in value else None
    if isinstance(value, dict):
        for key, item in value.items():
            if "\u0000" in key:
                return f"{path}.<key>"
            found = _find_nul(item, f"{path}.{key}")
            if found is not None:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _find_nul(item, f"{path}[{index}]")
            if found is not None:
                return found
    return None


@v1_router.post("/operations", status_code=202)
async def submit_operation(
    payload: Annotated[object, Body()],
    response: Response,
    store: StoreDependency,
    executor: Annotated[Executor, Depends(get_executor)],
) -> dict[str, object]:
    nul_path = _find_nul(payload)
    if nul_path is not None:
        raise APIError(ErrorCode.INVALID_REQUEST, f"Request contains a NUL character at {nul_path}")
    if isinstance(payload, dict) and contains_hidden_chars(payload.get("input")):
        raise APIError(
            ErrorCode.INVALID_REQUEST,
            "Text fields must not contain control or invisible characters",
        )
    try:
        request = parse_content_request(payload)
    except UnsupportedLanguageError as exc:
        raise APIError(ErrorCode.UNSUPPORTED_LANGUAGE, str(exc)) from exc
    except ContractViolation as exc:
        raise APIError(
            ErrorCode.INVALID_REQUEST,
            "Request does not meet the contract",
            {"violations": [{"path": path, "message": message} for path, message in exc.errors]},
        ) from exc
    except ValidationError as exc:
        raise APIError(
            ErrorCode.INVALID_REQUEST,
            "Request does not meet the contract",
            {
                "violations": [
                    {
                        "path": ".".join(str(part) for part in error["loc"]),
                        "message": error["msg"],
                    }
                    for error in exc.errors()[:10]
                ]
            },
        ) from exc
    except ValueError as exc:
        raise APIError(ErrorCode.INVALID_REQUEST, str(exc)) from exc
    try:
        record, created = await store.create_or_get(
            request_id=request.request_id.root,
            input_hash=request.input_hash.root,
            operation_type=request.operation_type,
            brand_id=request.brand_id.root,
            request=cast(dict[str, object], payload),
        )
    except IdempotencyConflict as exc:
        raise APIError(ErrorCode.REQUEST_CONFLICT, str(exc)) from exc
    body = submission_body(record, created=created)
    if created:
        executor.schedule(record.operation_id)
    else:
        response.status_code = 200
    return body


@v1_router.get("/operations/{operation_id}")
async def get_operation(operation_id: str, store: StoreDependency) -> dict[str, object]:
    return status_body(await require_operation(store, operation_id))


@v1_router.get("/operations/{operation_id}/result")
async def get_result(operation_id: str, store: StoreDependency) -> JSONResponse:
    record = await require_operation(store, operation_id)
    if record.status == "succeeded":
        try:
            return JSONResponse(content=result_body(record))
        except ContractViolation:
            repaired = await store.repair_invalid_result(operation_id)
            if repaired is None:
                raise APIError(ErrorCode.NOT_FOUND, "Operation not found") from None
            record = repaired
        if record.status == "succeeded":
            return JSONResponse(content=result_body(record))
    code = 202 if record.status in ("queued", "running") else 409
    return JSONResponse(status_code=code, content=status_body(record))


@v1_router.post("/operations/{operation_id}/cancel")
async def cancel_operation(
    operation_id: str, response: Response, store: StoreDependency
) -> dict[str, object]:
    record, accepted = await store.request_cancel(operation_id)
    if record is None or record.request.get("schema_version") != 2:
        raise APIError(ErrorCode.NOT_FOUND, "Operation not found")
    response.status_code = 202 if accepted else 200
    return status_body(record)
