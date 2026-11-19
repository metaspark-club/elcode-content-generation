"""Operation-local recording of model attempts, without retaining prompt or reply text."""

import asyncio
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from time import monotonic
from typing import Protocol

from content_gen.operations.models import utc_now
from content_gen.ports.model import ChatMessage, ModelCall, ModelError, ModelPort, ModelResponse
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

    def metadata(self) -> dict[str, object]:
        """Fields shared by the JSON event and the database row (besides timestamps)."""
        data: dict[str, object] = asdict(self)
        del data["created_at"]
        return data


class ProvenanceSink(Protocol):
    async def write(self, operation_id: str, records: Sequence[LlmCallRecord]) -> None: ...


class InMemoryProvenanceSink:
    def __init__(self) -> None:
        self.records: dict[str, list[LlmCallRecord]] = {}

    async def write(self, operation_id: str, records: Sequence[LlmCallRecord]) -> None:
        self.records.setdefault(operation_id, []).extend(records)


class ProvenanceRecorder:
    """An operation attempt's calls; each node runs at most one logical call at a time."""

    def __init__(self, request: Mapping[str, object]) -> None:
        self._snapshot: dict[str, object] = {}
        context = request.get("context")
        if isinstance(context, Mapping):
            version: object = context.get("package_version")
            content_hash: object = context.get("content_hash")
            if isinstance(version, int) and not isinstance(version, bool) and version >= 1:
                self._snapshot["bundle_version"] = version
            if isinstance(content_hash, str) and _HASH.fullmatch(content_hash):
                self._snapshot["content_hash"] = content_hash
        self._records: list[LlmCallRecord] = []
        self._pending: dict[str, list[int]] = {}
        self._validated: list[int] = []

    def record_call(self, row: LlmCallRecord) -> None:
        pending = self._pending.setdefault(row.node, [])
        if pending:
            last = self._records[pending[-1]]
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
                for index in pending:
                    self._records[index] = replace(self._records[index], schema_failures=1)
                row = replace(row, schema_failures=1)
        pending.append(len(self._records))
        self._records.append(row)

    def record_validation(
        self, node: str, result_or_error: StructuredResult | StructuredOutputError
    ) -> None:
        pending = self._pending.pop(node)
        succeeded = isinstance(result_or_error, StructuredResult)
        failures = result_or_error.attempts - int(succeeded)
        for index in pending:
            self._records[index] = replace(self._records[index], schema_failures=failures)
        if succeeded:
            self._validated.append(pending[-1])

    def result_provenance(self) -> dict[str, object]:
        calls = [self._records[index] for index in sorted(self._validated)]
        return {
            "nodes": [
                {
                    "node": call.node,
                    "prompt": call.prompt_ref,
                    "model": call.model_name,
                    "seed": call.seed,
                }
                for call in calls
            ],
            "models": list(dict.fromkeys(call.model_name for call in calls)),
            "seeds": list(dict.fromkeys(call.seed for call in calls if call.seed is not None)),
        }

    def snapshot_provenance(self) -> dict[str, object]:
        return self._snapshot.copy()

    async def flush(
        self, operation_id: str, provenance: Mapping[str, object], sink: ProvenanceSink
    ) -> None:
        if not self._records:
            return
        # Inline snapshot pins win; for snapshot IDs keep the envelope's bundle metadata.
        version = self._snapshot.get("bundle_version", provenance.get("bundle_version"))
        content_hash = self._snapshot.get("content_hash", provenance.get("content_hash"))
        records = [
            replace(
                row,
                bundle_version=version if isinstance(version, int) else None,
                content_hash=content_hash if isinstance(content_hash, str) else None,
            )
            for row in self._records
        ]
        for row in records:
            logger.info("llm_call", extra={"operation_id": operation_id, **row.metadata()})
        await sink.write(operation_id, records)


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

    def __init__(self, inner: ModelPort, recorder: ProvenanceRecorder, *, node: str) -> None:
        self._inner = inner
        self._recorder = recorder
        self._node = node

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        row = LlmCallRecord(
            agent=call.agent,
            node=self._node,
            prompt_ref=call.prompt_ref,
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
                    error_code="timeout" if timed_out else "model_unavailable",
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
