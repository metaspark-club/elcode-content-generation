"""#40 / doc 12 §3.1 / decision #13: operation and per-attempt model provenance."""

import asyncio
import io
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine, select

from content_gen.adapters.fakes.llm import FakeLLM, Reply
from content_gen.logging import JsonFormatter
from content_gen.operations.models import OperationRecord, TerminalOutcome
from content_gen.operations.provenance import (
    InMemoryProvenanceSink,
    ProvenanceRecorder,
    RecordingModelPort,
)
from content_gen.operations.retry import RetryingModelPort
from content_gen.operations.runner import OperationRunner, RunnerConfig, StageContext
from content_gen.operations.store import InMemoryOperationStore
from content_gen.operations.stubs import run_stub
from content_gen.persistence import PostgresOperationStore, upgrade_database
from content_gen.persistence.provenance import PostgresProvenanceSink
from content_gen.persistence.tables import llm_calls
from content_gen.ports.model import (
    ChatMessage,
    ModelCall,
    ModelError,
    ModelFailureReason,
    ModelResponse,
    Usage,
)
from content_gen.prompts.registry import PromptVersion, Sampling
from content_gen.prompts.structured import StructuredOutputError, call_structured

pytestmark = pytest.mark.xdist_group("postgres")

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "contracts/fixtures/generate_captions/low_voice_confidence.request.json"
)
OP = "content.generate_captions"
REPLY_TEXT = '{"answer":"private reply — café"}'
INVALID_TEXT = "unparseable private reply"
PROMPT_TEXT = "private system prompt — café"
REQUEST_SENTINEL = f"private request field {uuid4().hex}"
MESSAGES = (ChatMessage("system", PROMPT_TEXT),)
SCHEMA: dict[str, object] = {"type": "object", "required": ["answer"]}
INPUT_HASH = sha256(
    '{"json_schema":{"required":["answer"],"type":"object"},'
    '"messages":[["system","private system prompt — café"]]}'.encode()
).hexdigest()
DB_URL = os.environ.get("CONTENT_GEN_TEST_DATABASE_URL")
if DB_URL is None and os.environ.get("CI"):
    raise RuntimeError("CI must set CONTENT_GEN_TEST_DATABASE_URL; provenance tests may not skip")


async def _no_delay(_: float) -> None:
    pass


async def _no_checkpoint() -> None:
    pass


@pytest.mark.parametrize(
    ("scenario", "strategist", "copywriter", "postgres"),
    [
        pytest.param("happy", [], [], False, id="happy"),
        pytest.param("repair", [], [Reply.raw(INVALID_TEXT)], False, id="repair"),
        pytest.param("retry", [Reply.timeout()], [], False, id="transport-retry"),
        pytest.param(
            "failure", [], [Reply.raw(INVALID_TEXT), Reply.raw(INVALID_TEXT)], False, id="failure"
        ),
        pytest.param("privacy", [], [Reply.raw(INVALID_TEXT)], False, id="no-text-leak"),
        pytest.param("incremental-flush", [], [], False, id="incremental-flush"),
        pytest.param("cancel-keeps-provenance", [], [], False, id="cancel-keeps-provenance"),
        pytest.param("request-sentinel", [], [], False, id="request-sentinel"),
        pytest.param(
            "fallback-call-scope", [Reply.timeout()] * 3, [], False, id="fallback-call-scope"
        ),
        pytest.param(
            "happy",
            [],
            [],
            True,
            id="postgres-happy",
            marks=pytest.mark.skipif(
                DB_URL is None, reason="CONTENT_GEN_TEST_DATABASE_URL not set"
            ),
        ),
    ],
)
def test_provenance(
    scenario: str, strategist: list[Reply], copywriter: list[Reply], postgres: bool
) -> None:
    """#40: capture real transport attempts, but publish only validated logical calls."""
    reply = Reply.raw(REPLY_TEXT)
    model = FakeLLM(
        {
            "caption.strategist": [*strategist, reply],
            "caption.copywriter": copywriter if scenario == "failure" else [*copywriter, reply],
        }
    )

    memory = InMemoryProvenanceSink()

    async def run() -> tuple[OperationRecord, list[dict[str, object]]]:
        request = cast(dict[str, object], json.loads(FIXTURE.read_text("utf-8")))
        request["request_id"] = str(uuid4())
        fixture_request = json.loads(FIXTURE.read_text("utf-8"))
        data = cast(dict[str, object], request["input"])
        context = cast(dict[str, object], data["snapshot"])
        if scenario == "request-sentinel":
            cast(dict[str, object], context["fields"])["p.offer.oneliner"] = REQUEST_SENTINEL
        db_url = DB_URL if postgres else None
        engine = create_engine(db_url, hide_parameters=True) if db_url is not None else None
        store = PostgresOperationStore(engine) if engine is not None else InMemoryOperationStore()

        async def pipeline(record: OperationRecord, ctx: StageContext) -> TerminalOutcome:
            for step, (node, agent) in enumerate((("strategist", "C1"), ("copywriter", "C3")), 1):
                await ctx.stage(node, step, 2)
                if scenario == "incremental-flush" and node == "copywriter":
                    assert [row.node for row in memory.records.get(record.operation_id, [])] == [
                        "strategist"
                    ]
                try:
                    await run_node(ctx, node, agent)
                except ModelError:
                    if scenario != "fallback-call-scope" or node != "strategist":
                        raise
                    await run_node(ctx, node, agent)
                if scenario == "cancel-keeps-provenance":
                    # Deliberately return the successful proposal without visiting another stage:
                    # only the store's terminal-commit cancellation check can win here.
                    _, accepted = await store.request_cancel(record.operation_id)
                    assert accepted
                    break
            return run_stub(replace(record, request=fixture_request))

        try:
            sink = PostgresProvenanceSink(engine) if engine is not None else memory
            runner = OperationRunner(store, {OP: pipeline}, RunnerConfig(), provenance_sink=sink)
            record, _ = await store.create_or_get(
                str(request["request_id"]),
                str(request["input_hash"]),
                OP,
                str(request["brand_id"]),
                request,
            )
            await runner.start()
            try:
                runner.schedule(record.operation_id)
                await asyncio.wait_for(runner.drain(), timeout=10)
            finally:
                await runner.stop()
            final = await store.get(record.operation_id)
            assert final is not None
            if engine is not None:
                with engine.connect() as conn:
                    rows = [
                        dict(row)
                        for row in conn.execute(
                            select(llm_calls)
                            .where(llm_calls.c.operation_id == UUID(record.operation_id))
                            .order_by(llm_calls.c.id)
                        ).mappings()
                    ]
            else:
                rows = [row.metadata() for row in memory.records[record.operation_id]]
            return final, rows
        finally:
            if engine is not None:
                engine.dispose()

    async def run_node(ctx: StageContext, node: str, agent: str) -> None:
        prompt = PromptVersion(
            prompt_id=f"caption.{node}",
            version="1.0.0",
            agent=agent,
            model_alias="fake",
            reasoning=False,
            output_schema="unused.schema.json",
            renderers={},
            changelog="Initial version",
            sampling=Sampling(0.5, 0.9, 100, 17),
            system_text=PROMPT_TEXT,
            user_template="",
            content_hash="unused",
        )
        call = ModelCall(
            agent=prompt.agent,
            prompt_ref=prompt.ref,
            model_alias=prompt.model_alias,
            model_name="fake-model",
            temperature=prompt.sampling.temperature,
            top_p=prompt.sampling.top_p,
            max_tokens=prompt.sampling.max_tokens,
            seed=prompt.sampling.seed,
            reasoning=prompt.reasoning,
        )
        port = RetryingModelPort(
            RecordingModelPort(model, ctx.provenance, node=node, checkpoint=_no_checkpoint),
            sleep=_no_delay,
        )
        async with ctx.provenance.logical_call():
            try:
                result = await call_structured(port, call, MESSAGES, SCHEMA, guided=True)
            except StructuredOutputError as exc:
                ctx.provenance.record_validation(node, exc)
                raise
            ctx.provenance.record_validation(node, result)

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("content_gen")
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        if postgres:
            assert DB_URL is not None
            upgrade_database(DB_URL)
        final, rows = asyncio.run(run())
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)

    cancelled = scenario == "cancel-keeps-provenance"
    nodes = ["strategist"] if cancelled else ["strategist", "copywriter"]
    if scenario == "fallback-call-scope":
        nodes.insert(0, "strategist")
    assert final.status == {"cancel-keeps-provenance": "cancelled", "failure": "failed"}.get(
        scenario, "succeeded"
    )
    assert final.outcome is not None
    provenance = final.outcome.provenance
    assert provenance["calls"] == [
        {
            "node": node,
            "prompt": f"caption.{node}@1.0.0",
            "model": "fake-model",
            "output_schema": None,
            "attempts": 2
            if node == "copywriter" and scenario in {"failure", "repair", "privacy"}
            else 1,
        }
        for node in nodes
    ]
    assert provenance["model"] == "fake-model"
    assert provenance["prompt_version"] == f"caption.{nodes[-1]}@1.0.0"
    assert provenance["seeds"] == []
    snapshot = cast(dict[str, object], provenance["snapshot"])
    assert len(rows) == {
        "happy": 2,
        "incremental-flush": 2,
        "cancel-keeps-provenance": 1,
        "request-sentinel": 2,
        "fallback-call-scope": 5,
    }.get(scenario, 3)
    for row in rows:
        assert row["prompt_ref"] == f"caption.{row['node']}@1.0.0"
        assert (row["model_alias"], row["model_name"], row["seed"]) == ("fake", "fake-model", 17)
        assert row["bundle_version"] == snapshot["package_version"]
        assert f"sha256:{row['content_hash']}" == snapshot["content_hash"]
        assert row["agent"] == ("C1" if row["node"] == "strategist" else "C3")
        assert row["params"] == {
            "temperature": 0.5,
            "top_p": 0.9,
            "max_tokens": 100,
            "reasoning": False,
        }
        assert re.fullmatch(r"[0-9a-f]{64}", str(row["input_hash"]))
        assert isinstance(row["latency_ms"], int)
        assert row["latency_ms"] >= 0
        if row["status"] == "ok":
            assert isinstance(row["input_tokens"], int)
            assert row["input_tokens"] > 0
            assert isinstance(row["output_tokens"], int)
            assert row["output_tokens"] > 0
        if scenario == "happy":
            assert (row["attempt"], row["transport_attempt"], row["schema_failures"]) == (1, 1, 0)
            assert row["status"] == "ok"
            assert row["error_code"] is None
    assert rows[0]["input_hash"] == INPUT_HASH
    if scenario in {"repair", "failure"}:
        assert [row["attempt"] for row in rows[1:]] == [1, 2]
        assert [row["schema_failures"] for row in rows[1:]] == [
            2 if scenario == "failure" else 1
        ] * 2
        assert rows[1]["input_hash"] != rows[2]["input_hash"]
    if scenario == "retry":
        assert [row["transport_attempt"] for row in rows[:2]] == [1, 2]
        assert [row["attempt"] for row in rows[:2]] == [1, 1]
        assert [row["input_hash"] for row in rows[:2]] == [INPUT_HASH, INPUT_HASH]
        assert [row["status"] for row in rows[:2]] == ["error", "ok"]
        assert [row["error_code"] for row in rows[:2]] == ["timeout", None]
    if scenario == "fallback-call-scope":
        strategist_rows = [row for row in rows if row["node"] == "strategist"]
        assert [row["transport_attempt"] for row in strategist_rows] == [1, 2, 3, 1]
        assert [row["status"] for row in strategist_rows] == ["error", "error", "error", "ok"]
    if scenario == "request-sentinel":
        assert REQUEST_SENTINEL not in stream.getvalue()
        assert REQUEST_SENTINEL not in json.dumps(rows, default=str)
    if scenario == "privacy":
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        calls = [event for event in events if event["msg"] == "llm_call"]
        assert len(calls) == len(rows)
        for event, row in zip(calls, rows, strict=True):
            assert {"ts", "level", "logger", "msg"} <= event.keys()
            assert event["operation_id"] == final.operation_id
            assert all(
                event[key] == (str(value) if isinstance(value, UUID) else value)
                for key, value in row.items()
            )
        log = str(events)
        assert all(text not in log for text in (PROMPT_TEXT, "private reply", INVALID_TEXT))


@pytest.mark.parametrize("scenario", ["cancelled", "http-status", "partial-answer"])
def test_model_failure_provenance(scenario: str) -> None:
    """#91: distinguish peer cancellation and provider errors without recording text."""

    async def run() -> None:
        started = asyncio.Event()

        class Model:
            async def chat(
                self,
                call: ModelCall,
                messages: Sequence[ChatMessage],
                json_schema: Mapping[str, object] | None,
            ) -> ModelResponse:
                if scenario == "http-status":
                    raise ModelError(
                        INVALID_TEXT, reason=ModelFailureReason.HTTP_STATUS, http_status=400
                    )
                if scenario == "cancelled":
                    started.set()
                    await asyncio.Future[None]()
                return ModelResponse(INVALID_TEXT, Usage(3, 10), "fake", 1, "length")

        sink = InMemoryProvenanceSink()
        recorder = ProvenanceRecorder("op", {}, sink)
        port = RecordingModelPort(Model(), recorder, node="claim_audit", checkpoint=_no_checkpoint)
        call = ModelCall("C6", "caption.claim_audit@1.0.0", "fake", "fake", 0, 1, 10, None, True)

        async def send() -> ModelResponse:
            async with recorder.logical_call():
                return await port.chat(call, MESSAGES, SCHEMA)

        if scenario == "cancelled":
            task = asyncio.create_task(send())
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif scenario == "http-status":
            with pytest.raises(ModelError):
                await send()
        else:
            assert (await send()).content == INVALID_TEXT

        (row,) = sink.records["op"]
        if scenario == "cancelled":
            assert (row.status, row.error_code) == ("error", "cancelled")
            assert "model_error_reason" not in row.params
        elif scenario == "http-status":
            assert (row.status, row.error_code) == ("error", "unavailable")
            assert row.params["model_error_reason"] == "http_status"
            assert row.params["http_status"] == 400
            assert row.params["retryable"] is False
        else:
            assert row.params["finish_reason"] == "length"
        assert INVALID_TEXT not in str(row.metadata())

    asyncio.run(run())
