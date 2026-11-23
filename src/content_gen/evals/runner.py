"""Sequential evaluations through the app's real transport and default pipelines."""

from dataclasses import dataclass
from math import isfinite
from secrets import token_urlsafe
from time import monotonic
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen.config import Settings
from content_gen.evals.scorers import CaseResult, ScoreRow, score
from content_gen.evals.sets import JSON_OBJECT, EvalCase, EvalSet, OperationType
from content_gen.main import create_app
from content_gen.operations.models import TERMINAL_STATUSES
from content_gen.operations.store import InMemoryOperationStore

VLLM_UNCONFIGURED = "vllm backend not configured yet (see #9 / ModelRegistry)"


@dataclass(frozen=True)
class CaseRun:
    id: str
    operation_type: OperationType
    status: str
    metrics: list[ScoreRow]
    passed: bool


def _execute(client: TestClient, case: EvalCase, timeout_s: float) -> CaseResult:
    request = case.payload()
    request["request_id"] = str(uuid4())
    started = monotonic()
    submitted = client.post("/v1/operations", json=request)
    if submitted.status_code == 422:
        error = JSON_OBJECT.validate_json(submitted.content, strict=True)
        return CaseResult("failed", {"error": error}, (monotonic() - started) * 1000)
    submitted.raise_for_status()
    body = JSON_OBJECT.validate_json(submitted.content, strict=True)
    operation_id = body.get("operation_id")
    if not isinstance(operation_id, str):
        raise ValueError("Submission did not return an operation_id")
    path = f"/v1/operations/{operation_id}"
    while True:
        if monotonic() - started >= timeout_s:
            client.post(f"{path}/cancel").raise_for_status()
            return CaseResult(
                "failed",
                {"error": {"code": "timeout"}},
                (monotonic() - started) * 1000,
            )
        response = client.get(path)
        response.raise_for_status()
        body = JSON_OBJECT.validate_json(response.content, strict=True)
        state = body.get("state")
        if isinstance(state, str) and state in TERMINAL_STATUSES:
            break
    response = client.get(f"{path}/result")
    expected_status = 200 if state == "succeeded" else 409
    if response.status_code != expected_status:
        raise ValueError("Unexpected terminal operation response")
    return CaseResult(
        state,
        JSON_OBJECT.validate_json(response.content, strict=True),
        (monotonic() - started) * 1000,
    )


def run_set(eval_set: EvalSet, *, backend: str = "fake", timeout_s: float = 30.0) -> list[CaseRun]:
    """Run only in-process; fake uses create_app's defaults, never an alternate executor."""
    if backend == "vllm":
        raise ValueError(VLLM_UNCONFIGURED)
    if backend != "fake":
        raise ValueError(f"Unknown backend: {backend}")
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
    )
    app = create_app(settings, store=InMemoryOperationStore())
    runs: list[CaseRun] = []
    with TestClient(app, headers={"X-Service-Secret": secret}) as client:
        for case in eval_set.cases:
            result = _execute(client, case, timeout_s)
            rows = score(case, result)
            runs.append(
                CaseRun(
                    id=case.id,
                    operation_type=case.operation_type,
                    status=result.state,
                    metrics=rows,
                    passed=all(row.passed is not False for row in rows),
                )
            )
    return runs
