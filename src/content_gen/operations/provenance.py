"""Operation-local recording of model attempts, without retaining prompt or reply text."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from time import monotonic
from typing import Protocol
from uuid import UUID, uuid4

from content_gen import __version__
from content_gen.operations.models import utc_now
from content_gen.operations.snapshot import snapshot_provenance
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelFailureReason,
    ModelPort,
    ModelResponse,
    VisionModelPort,
)
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.core_rules import CORE_RULES, CORE_RULES_REF
from content_gen.prompts.structured import StructuredOutputError, StructuredResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LlmCallRecord:
    agent: str
    node: str
    prompt_ref: str
    model_alias: str
    model_name: str
    seed: int | None
    input_hash: str
    params: Mapping[str, object]
    latency_ms: int
    status: str
    attempt: int
    transport_attempt: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_code: str | None = None
    schema_failures: int = 0
    bundle_version: int | None = None
    content_hash: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    call_key: UUID = field(default_factory=uuid4)
    output_schema: str | None = None

    def metadata(self) -> dict[str, object]:
        """Fields shared by the JSON event and the database row (besides timestamps)."""
        data: dict[str, object] = asdict(self)
        del data["created_at"]
        del data["output_schema"]
        return data


class ProvenanceSink(Protocol):
    async def write(self, operation_id: str, records: Sequence[LlmCallRecord]) -> None: ...


class InMemoryProvenanceSink:
    def __init__(self) -> None:
        self.records: dict[str, list[LlmCallRecord]] = {}
        self._keys: set[UUID] = set()

    async def write(self, operation_id: str, records: Sequence[LlmCallRecord]) -> None:
        for row in records:
            if row.call_key not in self._keys:
                self.records.setdefault(operation_id, []).append(row)
                self._keys.add(row.call_key)


@dataclass(frozen=True, slots=True)
class _ImageNode:
    node: str
    prompt_ref: str | None
    model_name: str


class ProvenanceRecorder:
    """Track physical sends and validation within each logical-call scope."""

    def __init__(
        self, operation_id: str, request: Mapping[str, object], sink: ProvenanceSink
    ) -> None:
        self._operation_id = operation_id
        self._sink = sink
        self._snapshot = mapping(mapping(request.get("input")).get("snapshot"))
        self._active_call: ContextVar[UUID | None] = ContextVar("logical_call", default=None)
        self._pending: dict[UUID, list[LlmCallRecord]] = {}
        self._unwritten: dict[UUID, list[LlmCallRecord]] = {}
        self._calls: list[LlmCallRecord | _ImageNode | None] = []

    @asynccontextmanager
    async def logical_call(self) -> AsyncIterator[None]:
        """Enclose structured validation, repair and retries; give fallbacks a new scope."""
        call_id = uuid4()
        token = self._active_call.set(call_id)
        self._pending[call_id] = []
        # Reserve a slot before any I/O so completion order does not reorder the receipt.
        index = len(self._calls)
        self._calls.append(None)
        try:
            yield
        finally:
            self._active_call.reset(token)
            pending = self._pending.pop(call_id)
            if pending:
                self._calls[index] = pending[-1]
                self._unwritten[call_id] = pending
                for row in pending:
                    logger.info(
                        "llm_call", extra={"operation_id": self._operation_id, **row.metadata()}
                    )
                await self._write(call_id)

    def _current_attempts(self) -> list[LlmCallRecord]:
        call_id = self._active_call.get()
        if call_id is None or call_id not in self._pending:
            raise RuntimeError("Model calls must be enclosed in a logical_call scope")
        return self._pending[call_id]

    def check_scope(self) -> None:
        self._current_attempts()

    def record_call(self, row: LlmCallRecord) -> None:
        pending = self._current_attempts()
        if pending:
            last = pending[-1]
            if last.status == "error":
                row = replace(
                    row,
                    attempt=last.attempt,
                    transport_attempt=last.transport_attempt + 1,
                    schema_failures=last.schema_failures,
                )
            else:
                # A new send after a response, before validation completes, is a repair.
                row = replace(row, attempt=last.attempt + 1)
                pending[:] = [replace(prior, schema_failures=1) for prior in pending]
                row = replace(row, schema_failures=1)
        version = self._snapshot.get("package_version")
        content_hash = self._snapshot.get("content_hash")
        pending.append(
            replace(
                row,
                bundle_version=version if isinstance(version, int) else None,
                content_hash=content_hash if isinstance(content_hash, str) else None,
            )
        )

    def record_validation(
        self, node: str, result_or_error: StructuredResult | StructuredOutputError
    ) -> None:
        pending = self._current_attempts()
        if not pending or pending[-1].node != node:
            raise RuntimeError("Validation must match an attempt in the current logical call")
        succeeded = isinstance(result_or_error, StructuredResult)
        failures = result_or_error.attempts - int(succeeded)
        pending[:] = [replace(row, schema_failures=failures) for row in pending]

    def record_image(self, node: str, prompt_ref: str | None, model: str, seed: int) -> None:
        """Append an image node to the result, never to the LLM-call sink."""
        if type(seed) is not int or seed < 0:
            raise InvalidModelSeedError("Image seed must be a nonnegative integer")
        if (
            not re.fullmatch(r"\S+", node)
            or (
                prompt_ref is not None
                and not re.fullmatch(r"\S+@\d+\.\d+\.\d+(?:[-+][\w.+-]+)?", prompt_ref)
            )
            or not model
        ):
            raise ValueError("Invalid image node provenance")
        self._calls.append(_ImageNode(node, prompt_ref, model))

    def result_provenance(
        self,
        supplied: Mapping[str, object] | None = None,
        *,
        output: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        supplied = supplied or {}
        calls = [call for call in self._calls if call is not None]
        last = calls[-1] if calls else None
        assets = records(mapping(output).get("generated_assets"))
        if mask := mapping(mapping(output).get("mask_asset")):
            assets.append(mask)
        image_seeds = list(
            dict.fromkeys(
                seed for asset in assets if isinstance(seed := asset.get("seed"), (int, float))
            )
        )
        provenance: dict[str, object] = {
            "pipeline_version": supplied.get("pipeline_version", __version__),
            "prompt_version": last.prompt_ref if last else None,
            "model": last.model_name if last else None,
            "calls": [
                {
                    "node": call.node,
                    "prompt": call.prompt_ref,
                    "model": call.model_name,
                    "output_schema": call.output_schema
                    if isinstance(call, LlmCallRecord)
                    else None,
                    "attempts": call.attempt if isinstance(call, LlmCallRecord) else 1,
                }
                for call in calls
            ],
            "seeds": image_seeds,
        }
        if (snapshot := snapshot_provenance(self._snapshot)) is not None:
            provenance["snapshot"] = snapshot
        return provenance

    async def flush(self) -> None:
        """Retry only settled batches not acknowledged by the sink."""
        for call_id in tuple(self._unwritten):
            await self._write(call_id)

    async def _write(self, call_id: UUID) -> None:
        try:
            await self._sink.write(self._operation_id, self._unwritten[call_id])
        except Exception:
            logger.warning(
                "Could not flush model provenance",
                extra={"operation_id": self._operation_id},
                exc_info=True,
            )
        else:
            del self._unwritten[call_id]


class InvalidModelSeedError(ValueError):
    """Negative seeds cannot be represented in result provenance."""


def _json_mapping(value: object) -> dict[object, object]:
    # JSON Schema is exposed through Mapping, not necessarily dict.
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("Expected JSON schema data")


def _input_hash(messages: Sequence[ChatMessage], schema: Mapping[str, object] | None) -> str:
    canonical = json.dumps(
        {"messages": [[m.role, m.content] for m in messages], "json_schema": schema},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_json_mapping,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _call_params(call: ModelCall, messages: Sequence[ChatMessage]) -> dict[str, object]:
    params: dict[str, object] = {
        "temperature": call.temperature,
        "top_p": call.top_p,
        "max_tokens": call.max_tokens,
        "reasoning": call.reasoning,
    }
    if call.provider is not None:
        params["provider"] = call.provider
    if messages and messages[0].role == "system":
        system = messages[0].content
        if system == CORE_RULES or system.startswith(CORE_RULES + "\n\n"):
            params["core_rules_ref"] = CORE_RULES_REF
    return params


def _record_usage(row: LlmCallRecord, response: ModelResponse) -> LlmCallRecord:
    usage = response.usage
    return replace(
        row,
        latency_ms=response.latency_ms,
        input_tokens=usage.prompt_tokens if usage.prompt_tokens_reported else None,
        output_tokens=usage.completion_tokens if usage.completion_tokens_reported else None,
        params={
            **row.params,
            **({"cost": usage.cost} if usage.cost is not None else {}),
            **({"cached": True} if response.cached else {}),
            **({"finish_reason": "length"} if response.finish_reason == "length" else {}),
        },
    )


def _record_error(row: LlmCallRecord, exc: BaseException, start: float) -> LlmCallRecord:
    params = dict(row.params)
    timed_out = isinstance(exc, TimeoutError)
    if isinstance(exc, ModelError):
        timed_out = (
            exc.reason is ModelFailureReason.TIMEOUT
            or exc.args == ("timeout",)
            or isinstance(exc.__cause__, TimeoutError)
        )
        if exc.reason is not None:
            params["model_error_reason"] = exc.reason.value
            params["retryable"] = exc.retryable
        if exc.http_status is not None:
            params["http_status"] = exc.http_status
    if isinstance(exc, asyncio.CancelledError):
        error_code = "cancelled"
    else:
        error_code = "timeout" if timed_out else "unavailable"
    return replace(
        row,
        status="error",
        error_code=error_code,
        latency_ms=int((monotonic() - start) * 1000),
        params=params,
    )


class RecordingModelPort:
    """Place inside RetryingModelPort to capture every physical send."""

    def __init__(
        self,
        inner: ModelPort,
        recorder: ProvenanceRecorder,
        *,
        node: str,
        checkpoint: Callable[[], Awaitable[None]],
    ) -> None:
        self._inner = inner
        self._recorder = recorder
        self._node = node
        self._checkpoint = checkpoint

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        if call.seed is not None and call.seed < 0:
            raise InvalidModelSeedError("Model seed must be nonnegative")
        self._recorder.check_scope()
        await self._checkpoint()
        row = LlmCallRecord(
            agent=call.agent,
            node=self._node,
            prompt_ref=call.prompt_ref,
            output_schema=call.output_schema,
            model_alias=call.model_alias,
            model_name=call.model_name,
            seed=call.seed,
            input_hash=_input_hash(messages, json_schema),
            params=_call_params(call, messages),
            status="ok",
            attempt=1,
            transport_attempt=1,
            latency_ms=0,
        )
        start = monotonic()
        try:
            response = await self._inner.chat(call, messages, json_schema)
        except (Exception, asyncio.CancelledError) as exc:
            self._recorder.record_call(_record_error(row, exc, start))
            raise
        self._recorder.record_call(_record_usage(row, response))
        return response


class RecordingVisionModelPort:
    """Record a physical vision send with the same metadata as a text send."""

    def __init__(
        self,
        inner: VisionModelPort,
        recorder: ProvenanceRecorder,
        *,
        node: str,
        checkpoint: Callable[[], Awaitable[None]],
    ) -> None:
        self._inner = inner
        self._recorder = recorder
        self._node = node
        self._checkpoint = checkpoint

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        images: Sequence[ImageInput],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        if call.seed is not None and call.seed < 0:
            raise InvalidModelSeedError("Model seed must be nonnegative")
        self._recorder.check_scope()
        await self._checkpoint()
        vision_input = json.dumps(
            [
                _input_hash(messages, json_schema),
                [(image.asset_id, image.s3_key) for image in images],
            ],
            separators=(",", ":"),
        )
        row = LlmCallRecord(
            agent=call.agent,
            node=self._node,
            prompt_ref=call.prompt_ref,
            output_schema=call.output_schema,
            model_alias=call.model_alias,
            model_name=call.model_name,
            seed=call.seed,
            input_hash=sha256(vision_input.encode()).hexdigest(),
            params=_call_params(call, messages),
            status="ok",
            attempt=1,
            transport_attempt=1,
            latency_ms=0,
        )
        start = monotonic()
        try:
            response = await self._inner.chat(call, messages, images, json_schema)
        except (Exception, asyncio.CancelledError) as exc:
            self._recorder.record_call(_record_error(row, exc, start))
            raise
        self._recorder.record_call(_record_usage(row, response))
        return response
