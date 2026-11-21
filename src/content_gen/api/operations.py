"""Operations transport. Upstream MI-001 owns the future operation-status contract."""

from typing import Annotated, cast

from fastapi import APIRouter, BackgroundTasks, Body, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from content_gen.api.auth import require_service_auth
from content_gen.api.errors import APIError, ErrorBody, ErrorCode, ErrorDetail
from content_gen.contracts import (
    ClarifyRequest,
    GenerateCaptionsRequest,
    GenerateVisualDraftRequest,
    InterpretFeedbackRequest,
    RegenerateBackgroundRequest,
    RewriteCaptionFieldRequest,
    parse,
)
from content_gen.operations.executor import Executor, ExecutorFactory
from content_gen.operations.models import (
    TERMINAL_STATUSES,
    OperationRecord,
    OperationStatus,
    Progress,
)
from content_gen.operations.store import IdempotencyConflict, OperationStore
from content_gen.operations.stubs import finalize_result
from content_gen.prompts.untrusted import contains_hidden_chars

v1_router = APIRouter(prefix="/v1", dependencies=[Depends(require_service_auth)])

REQUEST_MODELS: dict[str, type[BaseModel]] = {
    "generate_captions": GenerateCaptionsRequest,
    "rewrite_caption_field": RewriteCaptionFieldRequest,
    "clarify": ClarifyRequest,
    "generate_visual_draft": GenerateVisualDraftRequest,
    "regenerate_background": RegenerateBackgroundRequest,
    "interpret_feedback": InterpretFeedbackRequest,
}


class OperationStatusBody(BaseModel):
    operation_id: str
    request_id: str
    operation_type: str
    brand_id: str
    status: OperationStatus
    stage: str
    progress: Progress
    warnings: list[str]
    needs_input: list[str]
    error: ErrorBody | None = None


def status_body(record: OperationRecord) -> OperationStatusBody:
    error = None
    if record.error is not None:
        error = ErrorBody(
            code=ErrorCode(cast(str, record.error["code"])),
            message=cast(str, record.error["message"]),
            retryable=cast(bool, record.error["retryable"]),
        )
    return OperationStatusBody(
        operation_id=record.operation_id,
        request_id=record.request_id,
        operation_type=record.operation_type,
        brand_id=record.brand_id,
        status=record.status,
        stage=record.stage,
        progress=record.progress,
        warnings=record.warnings,
        needs_input=record.needs_input,
        error=error,
    )


def get_store(request: Request) -> OperationStore:
    return cast(OperationStore, request.app.state.operation_store)


StoreDependency = Annotated[OperationStore, Depends(get_store)]


def get_executor(request: Request, tasks: BackgroundTasks, store: StoreDependency) -> Executor:
    factory = cast(ExecutorFactory, request.app.state.executor_factory)
    return factory(store, tasks)


async def require_operation(store: OperationStore, operation_id: str) -> OperationRecord:
    record = await store.get(operation_id)
    if record is None:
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


@v1_router.post("/operations", status_code=202, response_model_exclude_none=True)
async def submit_operation(
    payload: Annotated[object, Body()],
    response: Response,
    store: StoreDependency,
    executor: Annotated[Executor, Depends(get_executor)],
) -> OperationStatusBody:
    operation_type = payload.get("operation_type") if isinstance(payload, dict) else None
    if not isinstance(operation_type, str) or operation_type not in REQUEST_MODELS:
        raise APIError(ErrorCode.INVALID_INPUT, "Missing or unknown operation_type")
    nul_path = _find_nul(payload)
    if nul_path is not None:
        raise APIError(ErrorCode.INVALID_INPUT, f"Request contains a NUL character at {nul_path}")
    request = cast(dict[str, object], payload)
    context = request.get("context")
    if contains_hidden_chars(request.get("input")) or contains_hidden_chars(context):
        raise APIError(
            ErrorCode.INVALID_INPUT, "Text fields must not contain control or invisible characters"
        )
    try:
        parse(REQUEST_MODELS[operation_type], request)
    except ValidationError as exc:
        raise APIError(
            ErrorCode.INVALID_INPUT,
            "Request does not meet the contract",
            [
                ErrorDetail(path=".".join(str(part) for part in error["loc"]), message=error["msg"])
                for error in exc.errors()[:10]
            ],
        ) from exc
    if isinstance(context, dict) and context["brand_id"] != request["brand_id"]:
        raise APIError(ErrorCode.INVALID_INPUT, "Inline context brand_id does not match request")
    try:
        record, created = await store.create_or_get(
            request_id=cast(str, request["request_id"]),
            input_hash=cast(str, request["input_hash"]),
            operation_type=operation_type,
            brand_id=cast(str, request["brand_id"]),
            request=request,
        )
    except IdempotencyConflict as exc:
        raise APIError(ErrorCode.IDEMPOTENCY_CONFLICT, str(exc)) from exc
    if created:
        executor.schedule(record.operation_id)
    else:
        response.status_code = 200
    return status_body(record)


@v1_router.get("/operations/{operation_id}", response_model_exclude_none=True)
async def get_operation(operation_id: str, store: StoreDependency) -> OperationStatusBody:
    return status_body(await require_operation(store, operation_id))


@v1_router.get("/operations/{operation_id}/result")
async def get_result(operation_id: str, store: StoreDependency) -> JSONResponse:
    record = await require_operation(store, operation_id)
    if record.status not in TERMINAL_STATUSES:
        return JSONResponse(
            status_code=202, content=status_body(record).model_dump(mode="json", exclude_none=True)
        )
    if finalize_result(record, record.result):
        await store.update(record)
    return JSONResponse(content=record.result)


@v1_router.post("/operations/{operation_id}/cancel", response_model_exclude_none=True)
async def cancel_operation(
    operation_id: str, response: Response, store: StoreDependency
) -> OperationStatusBody:
    record, accepted = await store.request_cancel(operation_id)
    if record is None:
        raise APIError(ErrorCode.NOT_FOUND, "Operation not found")
    response.status_code = 202 if accepted else 200
    return status_body(record)
