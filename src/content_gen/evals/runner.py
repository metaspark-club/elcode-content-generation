"""Sequential offline and explicit live evaluations through the same operation API."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from itertools import batched
from math import isfinite
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic, sleep
from typing import TYPE_CHECKING, Annotated
from uuid import uuid4

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import Field, JsonValue, SecretStr

from content_gen.agents.c4_checks import ISSUE_ORDER, IssueCode
from content_gen.config import Settings
from content_gen.contracts import ContractViolation
from content_gen.contracts.shared import CONTENT_OPERATIONS
from content_gen.evals.replay import ReplayArm, ReplayCase, ReplayResult
from content_gen.evals.scorers import (
    CaseResult,
    FinalBackgroundReview,
    ScoreRow,
    final_generated_background,
    score,
)
from content_gen.evals.sets import JSON_OBJECT, EvalCase, EvalSet, OperationType
from content_gen.main import create_app
from content_gen.operations.models import TERMINAL_STATUSES, ErrorCode
from content_gen.operations.provenance import InMemoryProvenanceSink, LlmCallRecord
from content_gen.operations.requests import parse_content_request
from content_gen.operations.serialization import STAGE_NAME
from content_gen.operations.store import InMemoryOperationStore

if TYPE_CHECKING:
    from content_gen.ports.model import ImageInput, ModelPort, VisionModelPort
    from content_gen.ports.registry import ModelRegistry
    from content_gen.wiring import ImageModelConfig, ImageWorkerConfig


def require_live_keys(
    registry: ModelRegistry,
    env: Mapping[str, str],
    image: ImageModelConfig | ImageWorkerConfig | None = None,
) -> None:
    names = {
        endpoint.api_key_env
        for endpoint in registry.endpoints.values()
        if endpoint.api_key_env is not None
    }
    if image is not None and image.api_key_env is not None:
        names.add(image.api_key_env)
    if any(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) is None for name in names):
        raise ValueError("Live credential settings require environment variable names")
    missing = sorted(name for name in names if not env.get(name, "").strip())
    if missing:
        raise ValueError(f"Set {', '.join(missing)} to configure live evaluations")


@dataclass(frozen=True)
class LiveConfig:
    registry: ModelRegistry
    env: Mapping[str, str]
    workdir: Path
    image: ImageModelConfig | None = None
    transport: httpx.AsyncBaseTransport | None = None
    wrap_model: Callable[[ModelPort], ModelPort] | None = None
    wrap_vision: Callable[[VisionModelPort], VisionModelPort] | None = None
    before_case: Callable[[EvalCase], bool] | None = None
    case_interrupted: Callable[[], bool] | None = None
    review_final_background: Callable[[ImageInput], bool | None] | None = None
    capture_final_background: Callable[[str, ImageInput], None] | None = None
    image_worker: ImageWorkerConfig | None = None
    objects_dir: Path | None = None
    parity: bool = False
    operation_timeout_s: float | None = None


def _live_app(
    settings: Settings,
    live: LiveConfig,
    sink: InMemoryProvenanceSink,
    image_seed_keys: Mapping[str, str],
) -> FastAPI:
    from content_gen.wiring import build_live_pipelines

    client = httpx.AsyncClient(transport=live.transport) if live.transport is not None else None
    wiring = build_live_pipelines(
        live.registry,
        env=live.env,
        workdir=live.workdir,
        image=live.image,
        image_worker=live.image_worker,
        objects_dir=live.objects_dir,
        client=client,
        wrap_model=live.wrap_model,
        wrap_vision=live.wrap_vision,
    )
    app = create_app(
        settings,
        store=InMemoryOperationStore(),
        pipelines=wiring.pipelines,
        provenance_sink=sink,
        image_seed_keys=image_seed_keys,
        operation_timeouts=(
            dict.fromkeys(CONTENT_OPERATIONS, live.operation_timeout_s)
            if live.operation_timeout_s is not None
            else None
        ),
    )
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            async with original_lifespan(app):
                yield
        finally:
            try:
                await wiring.aclose()
            finally:
                if client is not None:
                    await client.aclose()

    app.router.lifespan_context = lifespan
    return app


@dataclass(frozen=True)
class CaseFailure:
    code: str | None
    stage: str | None

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> CaseFailure:
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        stage = payload.get("stage")
        return cls(
            code if isinstance(code, str) and code in ErrorCode else None,
            stage if isinstance(stage, str) and STAGE_NAME.fullmatch(stage) else None,
        )


@dataclass(frozen=True)
class CaseRun:
    id: str
    operation_type: OperationType
    status: str
    metrics: list[ScoreRow]
    passed: bool
    call_records: tuple[LlmCallRecord, ...] = ()
    failure: CaseFailure | None = None
    lint_issue_codes: Annotated[
        tuple[IssueCode, ...], Field(exclude_if=lambda codes: not codes)
    ] = ()


def _rank_failure_lint_codes(result: CaseResult) -> tuple[IssueCode, ...] | None:
    """Rank failures expose hard codes from the final round in the operation error."""
    error = result.payload.get("error")
    if not isinstance(error, dict) or error.get("code") != ErrorCode.INVALID_OUTPUT:
        return None
    message = error.get("message")
    prefix = "Fewer than two valid captions: "
    if not isinstance(message, str) or not message.startswith(prefix):
        return None
    reasons = re.split(r"(?:^|; )A[1-3]: |, ", message.removeprefix(prefix))
    known = {f"lint:{code}": code for code in ISSUE_ORDER}
    return tuple(known[reason] for reason in reasons if reason in known)


def _execute(
    client: TestClient, case: EvalCase, request_id: str, timeout_s: float
) -> tuple[CaseResult, str | None]:
    request = case.payload()
    request["request_id"] = request_id
    started = monotonic()
    submitted = client.post("/v1/operations", json=request)
    if submitted.status_code == 422:
        error = JSON_OBJECT.validate_json(submitted.content, strict=True)
        return CaseResult("failed", {"error": error}, (monotonic() - started) * 1000), None
    submitted.raise_for_status()
    body = JSON_OBJECT.validate_json(submitted.content, strict=True)
    operation_id = body.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("Submission did not return an operation_id")
    path = f"/v1/operations/{operation_id}"
    cancel_deadline: float | None = None
    while True:
        if cancel_deadline is None and monotonic() - started >= timeout_s:
            client.post(f"{path}/cancel").raise_for_status()
            cancel_deadline = monotonic() + 10
        response = client.get(path)
        response.raise_for_status()
        body = JSON_OBJECT.validate_json(response.content, strict=True)
        state = body.get("state")
        if cancel_deadline is not None:
            if (isinstance(state, str) and state in TERMINAL_STATUSES) or (
                monotonic() >= cancel_deadline
            ):
                return CaseResult(
                    "failed",
                    {"error": {"code": "timeout"}, "stage": body.get("stage")},
                    (monotonic() - started) * 1000,
                ), operation_id
            sleep(0.01)
        elif isinstance(state, str) and state in TERMINAL_STATUSES:
            break
    response = client.get(f"{path}/result")
    expected_status = 200 if state == "succeeded" else 409
    if response.status_code != expected_status:
        raise ValueError("Unexpected terminal operation response")
    return CaseResult(
        state,
        JSON_OBJECT.validate_json(response.content, strict=True),
        (monotonic() - started) * 1000,
    ), operation_id


def run_set(
    eval_set: EvalSet,
    *,
    backend: str = "fake",
    timeout_s: float = 30.0,
    live: LiveConfig | None = None,
) -> list[CaseRun]:
    """Exercise the real operation API with fixture stubs by default."""
    return [run for run, _ in _run_cases(eval_set.cases, backend, timeout_s, live)]


def _run_cases(
    cases: list[EvalCase],
    backend: str,
    timeout_s: float,
    live: LiveConfig | None,
    *,
    paired: bool = False,
) -> Iterator[tuple[CaseRun, CaseResult]]:
    if backend not in {"fake", "live"}:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "live":
        if live is None:
            raise ValueError("Live backend requires a model configuration")
        if (
            live.parity
            and any(
                case.operation_type
                in {"content.generate_visual_draft", "content.regenerate_background"}
                for case in cases
            )
            and live.image_worker is None
        ):
            raise ValueError("Visual parity requires --image-worker and --objects-dir")
        require_live_keys(live.registry, live.env, live.image_worker or live.image)
    else:
        live = None
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Case timeout must be finite and positive")
    secret = token_urlsafe(32)
    # Override environment-backed persistence/auth settings to guarantee an offline run.
    settings = Settings(
        service_secret=SecretStr(secret),
        service_secret_previous=None,
        environment="local",
        store_backend="memory",
        auth_disabled=False,
        runner_workers=1,
        pipeline_backend="stub",
    )
    sink = InMemoryProvenanceSink()
    requests = [(case, str(uuid4())) for case in cases]
    image_seed_keys = {
        request_id: f"eval-replay:{case.id}"
        for case, request_id in requests
        if paired and case.operation_type == "content.generate_visual_draft"
    }
    app = (
        _live_app(settings, live, sink, image_seed_keys)
        if live is not None
        else create_app(settings, store=InMemoryOperationStore(), image_seed_keys=image_seed_keys)
    )
    with TestClient(app, headers={"X-Service-Secret": secret}) as client:
        for case, request_id in requests:
            if live is not None and live.before_case is not None and not live.before_case(case):
                break
            result, operation_id = _execute(client, case, request_id, timeout_s)
            if paired and operation_id is None:
                raise ValueError(f"Replay request for case {case.id} was rejected")
            if live is not None and live.case_interrupted is not None and live.case_interrupted():
                break
            if live is not None and (live.capture_final_background or live.review_final_background):
                final = final_generated_background(case, result)
                if final is not None:
                    if live.capture_final_background is not None:
                        live.capture_final_background(case.id, final)
                    review = live.review_final_background
                    if review is not None and (baked_text := review(final)) is not None:
                        result = replace(
                            result,
                            final_background_review=FinalBackgroundReview(
                                final.asset_id, baked_text
                            ),
                        )
            rows = score(case, result)
            yield (
                CaseRun(
                    id=case.id,
                    operation_type=case.operation_type,
                    status=result.state,
                    metrics=rows,
                    passed=all(row.passed is not False for row in rows),
                    call_records=tuple(sink.records.get(operation_id, ())) if operation_id else (),
                    failure=CaseFailure.from_payload(result.payload)
                    if result.state == "failed"
                    else None,
                    lint_issue_codes=(_rank_failure_lint_codes(result) or ())
                    if live is not None
                    and case.operation_type == "content.generate_captions"
                    and result.state == "failed"
                    else (),
                ),
                result,
            )


SnapshotTreatment = Callable[[EvalCase, dict[str, JsonValue]], dict[str, JsonValue]]
DEFAULT_VOICE_MARGIN = 2.5


def run_paired(
    eval_set: EvalSet,
    treatment: list[JsonValue] | SnapshotTreatment,
    *,
    backend: str = "fake",
    timeout_s: float = 30.0,
    live: LiveConfig | None = None,
    voice_margin: float = DEFAULT_VOICE_MARGIN,
) -> ReplayResult:
    """Run adjacent control/treatment arms with a shared visual seed key per case."""
    if not isfinite(voice_margin) or not 0 <= voice_margin <= 100:
        raise ValueError("Voice margin must be finite and between 0 and 100")
    cases = eval_set.cases
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("Replay requires a nonempty set of unique case IDs")

    variants = []
    for case in cases:
        if case.operation_type not in {
            "content.generate_captions",
            "content.generate_visual_draft",
        }:
            raise ValueError(f"Replay does not support {case.operation_type} (case {case.id})")
        payload = case.payload()
        data = payload.get("input")
        snapshot = data.get("snapshot") if isinstance(data, dict) else None
        if not isinstance(data, dict) or not isinstance(snapshot, dict):
            raise ValueError(f"Replay case {case.id} has no snapshot")
        data["snapshot"] = (
            treatment(case, snapshot)
            if callable(treatment)
            else {**snapshot, "learned_rules": treatment}
        )
        try:
            parse_content_request(payload)
        except ContractViolation as exc:
            if isinstance(treatment, list):
                raise ValueError(
                    f"Learned rules for case {case.id} violate the shared snapshot contract"
                ) from exc
            raise ValueError(f"Invalid treatment snapshot for case {case.id}") from exc
        variants.append(case.model_copy(update={"request": payload, "request_fixture": None}))

    paired_cases = [arm for pair in zip(cases, variants, strict=True) for arm in pair]
    arms = []
    for run, result in _run_cases(paired_cases, backend, timeout_s, live, paired=True):
        lint = (
            _rank_failure_lint_codes(result)
            if run.operation_type == "content.generate_captions"
            else None
        )
        arms.append(ReplayArm.observe(result, run.metrics, lint))
    if len(arms) != len(paired_cases):
        raise ValueError("Replay interrupted before all arms completed")
    return ReplayResult(
        eval_set.name,
        backend,
        voice_margin,
        eval_set.request_fingerprint(),
        EvalSet(eval_set.name, variants).request_fingerprint(),
        tuple(
            ReplayCase.compare(case.id, case.operation_type, control, variant, voice_margin)
            for case, (control, variant) in zip(cases, batched(arms, 2), strict=True)
        ),
    )
