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
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelPort,
    ModelResponse,
    VisionModelPort,
)
from content_gen.prompts.structured import StructuredOutputError, StructuredResult

logger = logging.getLogger(__name__)
_HASH = re.compile(r"[0-9a-f]{64}")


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
    prompt_ref: str
    model_name: str
    seed: int


class ProvenanceRecorder:
    """Track physical sends and validation within each logical-call scope."""

    def __init__(
        self, operation_id: str, request: Mapping[str, object], sink: ProvenanceSink
    ) -> None:
        self._operation_id = operation_id
        self._sink = sink
        self._snapshot: dict[str, object] = {}
        data = request.get("input")
        context = data.get("snapshot") if isinstance(data, Mapping) else None
        if isinstance(context, Mapping):
            self.pin_snapshot(context.get("package_version"), context.get("content_hash"))
        self._active_call: ContextVar[UUID | None] = ContextVar("logical_call", default=None)
        self._pending: dict[UUID, list[LlmCallRecord]] = {}
        self._unwritten: dict[UUID, list[LlmCallRecord]] = {}
        self._calls: list[LlmCallRecord | _ImageNode] = []

    def pin_snapshot(self, version: object, content_hash: object) -> None:
        """Pin resolved snapshot metadata before the first call (inline pins win)."""
        if isinstance(version, int) and not isinstance(version, bool) and version >= 1:
            self._snapshot.setdefault("bundle_version", version)
        if isinstance(content_hash, str) and _HASH.fullmatch(content_hash):
            self._snapshot.setdefault("content_hash", content_hash)

    @asynccontextmanager
    async def logical_call(self) -> AsyncIterator[None]:
        """Enclose structured validation, repair and retries; give fallbacks a new scope."""
        call_id = uuid4()
        token = self._active_call.set(call_id)
        self._pending[call_id] = []
        try:
            yield
        finally:
            self._active_call.reset(token)
            pending = self._pending.pop(call_id)
            if pending:
                self._calls.append(pending[-1])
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
        version = self._snapshot.get("bundle_version")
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

    def record_image(self, node: str, prompt_ref: str, model: str, seed: int) -> None:
        """Append an image node to the result, never to the LLM-call sink."""
        if type(seed) is not int or seed < 0:
            raise InvalidModelSeedError("Image seed must be a nonnegative integer")
        if (
            not re.fullmatch(r"\S+", node)
            or not re.fullmatch(r"\S+@\d+\.\d+\.\d+(?:[-+][\w.+-]+)?", prompt_ref)
            or not model
        ):
            raise ValueError("Invalid image node provenance")
        self._calls.append(_ImageNode(node, prompt_ref, model, seed))

    def result_provenance(self, supplied: Mapping[str, object] | None = None) -> dict[str, object]:
        supplied = supplied or {}
        calls = self._calls
        last = calls[-1] if calls else None
        image_seeds = list(
            dict.fromkeys(call.seed for call in calls if isinstance(call, _ImageNode))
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
            "seeds": image_seeds or supplied.get("seeds", []),
        }
        if "bundle_version" in self._snapshot and "content_hash" in self._snapshot:
            provenance["snapshot"] = {
                "package_version": self._snapshot["bundle_version"],
                "content_hash": f"sha256:{self._snapshot['content_hash']}",
            }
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
            params={
                "temperature": call.temperature,
                "top_p": call.top_p,
                "max_tokens": call.max_tokens,
                "reasoning": call.reasoning,
            },
            status="ok",
            attempt=1,
            transport_attempt=1,
            latency_ms=0,
        )
        start = monotonic()
        try:
            response = await self._inner.chat(call, messages, json_schema)
        except (Exception, asyncio.CancelledError) as exc:
            # ModelError has no code yet; FakeLLM's timeout has a stable message.
            timed_out = isinstance(exc, TimeoutError) or (
                isinstance(exc, ModelError)
                and (exc.args == ("timeout",) or isinstance(exc.__cause__, TimeoutError))
            )
            self._recorder.record_call(
                replace(
                    row,
                    status="error",
                    error_code="timeout" if timed_out else "unavailable",
                    latency_ms=int((monotonic() - start) * 1000),
                )
            )
            raise
        self._recorder.record_call(
            replace(
                row,
                latency_ms=response.latency_ms,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )
        )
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
            params={
                "temperature": call.temperature,
                "top_p": call.top_p,
                "max_tokens": call.max_tokens,
                "reasoning": call.reasoning,
            },
            status="ok",
            attempt=1,
            transport_attempt=1,
            latency_ms=0,
        )
        start = monotonic()
        try:
            response = await self._inner.chat(call, messages, images, json_schema)
        except (Exception, asyncio.CancelledError) as exc:
            timed_out = isinstance(exc, TimeoutError) or (
                isinstance(exc, ModelError)
                and (exc.args == ("timeout",) or isinstance(exc.__cause__, TimeoutError))
            )
            self._recorder.record_call(
                replace(
                    row,
                    status="error",
                    error_code="timeout" if timed_out else "unavailable",
                    latency_ms=int((monotonic() - start) * 1000),
                )
            )
            raise
        self._recorder.record_call(
            replace(
                row,
                latency_ms=response.latency_ms,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )
        )
        return response
