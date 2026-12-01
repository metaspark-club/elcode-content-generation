"""Run and rank one-role-at-a-time comparisons against a shared baseline."""

import asyncio
import json
import tomllib
from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from math import isfinite
from os import replace as replace_file
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from typing import Annotated, Literal, Self

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from content_gen.adapters.real.openai_compat import _ChatBody
from content_gen.adapters.real.sovereign_image import (
    _MAX_BASE64_BYTES,
    _MAX_GENERATION_BYTES,
    _MAX_IMAGE_BYTES,
    _GenerationResponse,
    _read_bounded,
)
from content_gen.evals.gates import GATES, GateResult, compute_gates
from content_gen.evals.report import Aggregate, aggregate_scores
from content_gen.evals.runner import CaseFailure, CaseRun, LiveConfig, run_set
from content_gen.evals.sets import JSON_OBJECT, EvalCase, EvalSet
from content_gen.operations.provenance import LlmCallRecord
from content_gen.ports.model import (
    ChatMessage,
    ImageInput,
    ModelCall,
    ModelError,
    ModelPort,
    ModelResponse,
    VisionModelPort,
)
from content_gen.ports.registry import (
    AgentBinding,
    Endpoint,
    JsonMode,
    ModelRegistry,
    ModelRegistryError,
    _Config,
)
from content_gen.wiring import ImageModelConfig, load_default_prompts

NonBlank = Annotated[str, Field(pattern=r"\S")]
AgentCode = Annotated[str, Field(pattern=r"^(C[0-9]|V[0-4]|R1)$")]
Rate = Annotated[float, Field(ge=0, le=1)]


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    model: NonBlank
    json_mode: JsonMode | None = None
    supports_guided_json: bool | None = None
    supports_reasoning: bool | None = None
    reasoning_request: dict[str, object] | None = None
    reasoning_off_request: dict[str, object] | None = None
    max_tokens_headroom: int | None = Field(default=None, ge=0)
    timeout_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Role(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    name: NonBlank
    kind: Literal["agents", "image"] = "agents"
    agents: list[AgentCode] = Field(default_factory=list)
    candidates: list[NonBlank | Candidate] = Field(min_length=1)
    min_pass_rate: Rate | None = None
    min_schema_valid: Rate = 0.95

    @model_validator(mode="after")
    def validate_role(self) -> Self:
        if bool(self.agents) == (self.kind == "image"):
            raise ValueError("Specify agents or kind = 'image'")
        if self.kind == "image" and any(
            isinstance(candidate, Candidate) and candidate.model_fields_set - {"model"}
            for candidate in self.candidates
        ):
            raise ValueError("Image candidates may only specify a model")
        names = {item if isinstance(item, str) else item.model for item in self.candidates}
        if len(set(self.agents)) != len(self.agents) or len(names) != len(self.candidates):
            raise ValueError("Agents and candidates must each be unique within a role")
        return self


class Matrix(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    baseline: NonBlank
    sets: list[NonBlank] = Field(min_length=1)
    image: ImageModelConfig | None = None
    roles: list[Role] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_roles(self) -> Self:
        if len({role.name for role in self.roles}) != len(self.roles):
            raise ValueError("Matrix role names must be unique")
        if self.image is None and any(role.kind == "image" for role in self.roles):
            raise ValueError("Image comparisons require an [image] table")
        return self


def read_matrix(path: Path) -> tuple[Matrix, str]:
    source = path.read_bytes()
    return Matrix.model_validate(tomllib.loads(source.decode("utf-8"))), sha256(source).hexdigest()


def read_image_config(path: Path) -> ImageModelConfig | None:
    with path.open("rb") as source:
        image = tomllib.load(source).get("image")
    return ImageModelConfig.model_validate(image) if image is not None else None


@dataclass(frozen=True)
class Cell:
    role: Role | None
    candidate: str
    registry: ModelRegistry
    image: ImageModelConfig | None

    @property
    def role_name(self) -> str:
        return self.role.name if self.role is not None else "baseline"


def _agent_endpoint(registry: ModelRegistry, binding: AgentBinding) -> Endpoint:
    if binding.model_alias is not None:
        return registry.endpoint(binding.model_alias)
    prompts = load_default_prompts()
    aliases = {
        prompt.model_alias
        for ref in prompts.refs()
        if (prompt := prompts.resolve(ref)).agent == binding.agent
    }
    if len(aliases) != 1:
        raise ModelRegistryError(f"{binding.agent} needs an unambiguous baseline model alias")
    return registry.endpoint(aliases.pop())


def _with_candidate(
    registry: ModelRegistry, agents: list[str], candidate: Candidate
) -> ModelRegistry:
    endpoints = dict(registry.endpoints)
    bindings = dict(registry.bindings)
    overrides = candidate.model_dump(exclude={"model"}, exclude_unset=True)
    cloned: dict[str, Endpoint] = {}
    index = len(endpoints)
    for agent in agents:
        binding = bindings.get(agent, AgentBinding(agent))
        endpoint = _agent_endpoint(registry, binding)
        if endpoint.alias not in cloned:
            while f"eval-candidate-{index}" in endpoints:
                index += 1
            alias = f"eval-candidate-{index}"
            endpoint_clone = replace(endpoint, alias=alias, model_name=candidate.model, **overrides)
            endpoints[alias] = endpoint_clone
            cloned[endpoint.alias] = endpoint_clone
        bindings[agent] = replace(binding, model_alias=cloned[endpoint.alias].alias)
    # ModelRegistry's constructor takes its validated config; reuse its validation and routing.
    return ModelRegistry(
        _Config.model_validate(
            {
                "endpoints": [asdict(endpoint) for endpoint in endpoints.values()],
                "agents": [asdict(binding) for binding in bindings.values()],
            }
        )
    )


def expand_cells(matrix: Matrix, baseline: ModelRegistry) -> list[Cell]:
    cells: list[Cell] = []
    for role in matrix.roles:
        for item in role.candidates:
            candidate = Candidate(model=item) if isinstance(item, str) else item
            if role.kind == "image":
                assert matrix.image is not None
                image = matrix.image.model_copy(update={"model": candidate.model})
                cells.append(Cell(role, candidate.model, baseline, image))
            else:
                registry = _with_candidate(baseline, role.agents, candidate)
                cells.append(Cell(role, candidate.model, registry, matrix.image))
    return cells


StopReason = Literal["max_requests", "max_cost"]


class BudgetExhaustedError(ModelError):
    """A request refused by the comparison budget."""


@dataclass(frozen=True)
class BudgetState:
    max_requests: int
    max_cost: float
    requests: int
    cached_requests: int
    known_cost: float
    unknown_cost_requests: int


@dataclass
class Budget:
    max_requests: int
    max_cost: float
    requests: int = field(default=0, init=False)
    cached_requests: int = field(default=0, init=False)
    unknown_cost_requests: int = field(default=0, init=False)
    reason: StopReason | None = field(default=None, init=False)
    denied: bool = field(default=False, init=False)
    _cost: Decimal = field(default=Decimal(0), init=False)

    def __post_init__(self) -> None:
        if self.max_requests < 0 or not isfinite(self.max_cost) or self.max_cost < 0:
            raise ValueError("Request and cost budgets must be finite and nonnegative")

    def check_stopped(self) -> None:
        if self.reason is not None:
            self.denied = True
            raise BudgetExhaustedError("Comparison budget exhausted")

    def reserve(self) -> None:
        if self.reason is None and self.requests >= self.max_requests:
            self.reason = "max_requests"
        self.check_stopped()
        self.requests += 1

    def settle(self, cost: float | None) -> None:
        if cost is None:
            self.unknown_cost_requests += 1
        else:
            self._cost += Decimal(str(cost))
            if self.reason is None and self._cost > Decimal(str(self.max_cost)):
                self.reason = "max_cost"

    def snapshot(self) -> BudgetState:
        return BudgetState(
            self.max_requests,
            self.max_cost,
            self.requests,
            self.cached_requests,
            float(self._cost),
            self.unknown_cost_requests,
        )


@dataclass(frozen=True)
class CellResult:
    cases: list[CaseRun]
    image_calls: tuple[LlmCallRecord, ...] = ()
    complete: bool = True
    stopped_at: str | None = None


@dataclass(frozen=True)
class CellMetrics:
    pass_rate: float | None
    case_checks: dict[str, Aggregate]
    cases: int
    calls: int
    cached_calls: int
    schema_valid_rate: float | None
    repair_rate: float | None
    transport_failures: int
    cancelled_calls: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    cost: float | None
    gates: dict[str, GateResult]


@dataclass(frozen=True)
class FailedCase:
    id: str
    status: str
    failure: CaseFailure | None
    failed_checks: tuple[str, ...]


@dataclass(frozen=True)
class ScoredCell:
    candidate: str
    complete: bool
    metrics: CellMetrics
    failed_hard_gates: list[str]
    failed_cases: tuple[FailedCase, ...] = ()


@dataclass(frozen=True)
class RoleComparison:
    name: str
    baseline: ScoredCell
    candidates: list[ScoredCell]
    min_pass_rate: float | None
    min_schema_valid: float
    qualified: list[str]
    recommendation: str | None
    top_scorer: str | None


@dataclass(frozen=True)
class Stopped:
    reason: StopReason
    role: str
    candidate: str
    stopped_at: str | None


@dataclass(frozen=True)
class Comparison:
    roles: list[RoleComparison]
    budget: BudgetState
    stop: Stopped | None


def _reported_cost(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value < float("inf"):
        return float(value)
    return None


def _totals(values: Sequence[int | None]) -> int | None:
    measured = [value for value in values if value is not None]
    return sum(measured) if measured else None


def _score_cell(role: Role, candidate: str, result: CellResult) -> ScoredCell:
    calls = (
        list(result.image_calls)
        if role.kind == "image"
        else [row for case in result.cases for row in case.call_records if row.agent in role.agents]
    )
    # The sink appends each logical call as a contiguous batch. A retry increments
    # transport_attempt and a structured repair increments attempt.
    finals = [
        row
        for i, row in enumerate(calls)
        if (i + 1 == len(calls) or (calls[i + 1].attempt, calls[i + 1].transport_attempt) == (1, 1))
        and row.error_code != "cancelled"
    ]
    latencies = [row.latency_ms for row in calls]
    measured_costs = [_reported_cost(row.params.get("cost")) for row in calls]
    costs = [Decimal(str(value)) for value in measured_costs if value is not None]
    metrics = CellMetrics(
        pass_rate=mean(case.passed for case in result.cases) if result.cases else None,
        case_checks=aggregate_scores(result.cases),
        cases=len(result.cases),
        calls=len(calls),
        cached_calls=sum(row.params.get("cached") is True for row in calls),
        schema_valid_rate=(
            mean(row.status == "ok" and row.schema_failures < row.attempt for row in finals)
            if finals
            else None
        ),
        repair_rate=mean(row.attempt > 1 for row in finals) if finals else None,
        transport_failures=sum(
            row.status == "error" and row.error_code != "cancelled" for row in calls
        ),
        cancelled_calls=sum(row.error_code == "cancelled" for row in calls),
        latency_p50_ms=median(latencies) if latencies else None,
        latency_p95_ms=(
            quantiles(latencies, n=100, method="inclusive")[94]
            if len(latencies) > 1
            else latencies[0]
            if latencies
            else None
        ),
        input_tokens=_totals([row.input_tokens for row in calls]),
        output_tokens=_totals([row.output_tokens for row in calls]),
        cost=float(sum(costs)) if costs and len(costs) == len(calls) else None,
        gates=compute_gates(result.cases, live=True),
    )
    failed_hard_gates = [
        key for key, gate in metrics.gates.items() if GATES[key].hard and gate.passed is False
    ]
    failed_cases = tuple(
        FailedCase(
            case.id,
            case.status,
            case.failure,
            tuple(row.metric for row in case.metrics if row.passed is False),
        )
        for case in result.cases
        if not case.passed
    )
    return ScoredCell(candidate, result.complete, metrics, failed_hard_gates, failed_cases)


def _cost_rank(cell: ScoredCell) -> tuple[float, float]:
    cost, latency = cell.metrics.cost, cell.metrics.latency_p95_ms
    return (float("inf") if cost is None else cost, float("inf") if latency is None else latency)


def _quality_rank(cell: ScoredCell) -> tuple[float, float]:
    score, schema = cell.metrics.pass_rate, cell.metrics.schema_valid_rate
    return (-1 if score is None else score, -1 if schema is None else schema)


def _recommend(role: Role, baseline: ScoredCell, candidates: list[ScoredCell]) -> RoleComparison:
    threshold = role.min_pass_rate
    if threshold is None and baseline.complete:
        threshold = baseline.metrics.pass_rate
    completed = [cell for cell in candidates if cell.complete and cell.metrics.calls]
    qualified = [
        cell
        for cell in completed
        if threshold is not None
        and not cell.failed_hard_gates
        and cell.metrics.pass_rate is not None
        and cell.metrics.pass_rate >= threshold
        and cell.metrics.schema_valid_rate is not None
        and cell.metrics.schema_valid_rate >= role.min_schema_valid
    ]
    cheapest = min(
        (cell for cell in qualified if cell.metrics.cost is not None),
        key=_cost_rank,
        default=None,
    )
    top = max(completed, key=_quality_rank, default=None)
    return RoleComparison(
        role.name,
        baseline,
        candidates,
        threshold,
        role.min_schema_valid,
        [cell.candidate for cell in qualified],
        cheapest.candidate if cheapest is not None else None,
        top.candidate if top is not None else None,
    )


def compare_cells(
    matrix: Matrix, baseline: ModelRegistry, run_cell: Callable[[Cell], CellResult], budget: Budget
) -> Comparison:
    cells = expand_cells(matrix, baseline)
    baseline_cell = Cell(None, "baseline", baseline, matrix.image)
    baseline_result = run_cell(baseline_cell)
    scored: dict[str, list[ScoredCell]] = {role.name: [] for role in matrix.roles}
    current, result = baseline_cell, baseline_result
    for cell in cells:
        if budget.reason is not None:
            break
        current, result = cell, run_cell(cell)
        assert cell.role is not None
        scored[cell.role_name].append(_score_cell(cell.role, cell.candidate, result))
    stopped = (
        Stopped(budget.reason, current.role_name, current.candidate, result.stopped_at)
        if budget.reason is not None
        else None
    )
    return Comparison(
        [
            _recommend(role, _score_cell(role, "baseline", baseline_result), scored[role.name])
            for role in matrix.roles
        ],
        budget.snapshot(),
        stopped,
    )


@dataclass
class _RequestTiming:
    latency_ms: int | None = None
    cached: bool = False

    def apply(self, response: ModelResponse) -> ModelResponse:
        if self.latency_ms is None:
            return response
        return replace(response, latency_ms=self.latency_ms, cached=self.cached)


_active_model_request: ContextVar[tuple[Budget, _RequestTiming] | None] = ContextVar(
    "comparison_model_request", default=None
)


@contextmanager
def _model_request(budget: Budget) -> Iterator[_RequestTiming]:
    budget.check_stopped()
    timing = _RequestTiming()
    token = _active_model_request.set((budget, timing))
    try:
        yield timing
    finally:
        _active_model_request.reset(token)


@dataclass(frozen=True)
class _BudgetedText:
    inner: ModelPort
    budget: Budget

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        with _model_request(self.budget) as timing:
            return timing.apply(await self.inner.chat(call, messages, json_schema))


@dataclass(frozen=True)
class _BudgetedVision:
    inner: VisionModelPort
    budget: Budget

    async def chat(
        self,
        call: ModelCall,
        messages: Sequence[ChatMessage],
        images: Sequence[ImageInput],
        json_schema: Mapping[str, object] | None,
    ) -> ModelResponse:
        with _model_request(self.budget) as timing:
            return timing.apply(await self.inner.chat(call, messages, images, json_schema))


class _CachedResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    body: dict[str, JsonValue]
    latency_ms: int = Field(ge=0)


@dataclass
class _ResponseCache:
    directory: Path
    secrets: tuple[str, ...]

    def read(self, key: str) -> _CachedResponse | None:
        try:
            return _CachedResponse.model_validate_json(
                (self.directory / f"{key}.json").read_bytes()
            )
        except (FileNotFoundError, ValidationError):
            return None

    def write(self, key: str, response: _CachedResponse) -> None:
        data = json.dumps(response.model_dump(), ensure_ascii=False, allow_nan=False)
        if any(
            secret in data or json.dumps(secret, ensure_ascii=False)[1:-1] in data
            for secret in self.secrets
        ):
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data.encode("utf-8"))
            replace_file(temporary, self.directory / f"{key}.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _json_body(data: bytes) -> dict[str, JsonValue] | None:
    try:
        return JSON_OBJECT.validate_json(data)
    except ValidationError:
        return None


def _response_cost(body: dict[str, JsonValue] | None) -> float | None:
    if body is None:
        return None
    usage = body.get("usage")
    return _reported_cost(usage.get("cost")) if isinstance(usage, dict) else None


def _image_body(body: dict[str, JsonValue] | None) -> _GenerationResponse | None:
    try:
        return _GenerationResponse.model_validate(body)
    except ValidationError:
        return None


def _usable_chat(body: dict[str, JsonValue]) -> bool:
    try:
        return _ChatBody.model_validate(body).choices[0].message.content is not None
    except ValidationError:
        return False


def _image_decodes(data: bytes) -> bool:
    if not data or len(data) > _MAX_IMAGE_BYTES:
        return False
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False
    return True


def _decode_base64_image(encoded: str) -> bool:
    if len(encoded) > _MAX_BASE64_BYTES:
        return False
    try:
        return _image_decodes(b64decode(encoded, validate=True))
    except Base64Error:
        return False


def _download_url(address: str) -> httpx.URL | None:
    try:
        url = httpx.URL(address)
    except httpx.InvalidURL:
        return None
    return url if url.scheme in {"http", "https"} and url.host and not url.userinfo else None


@dataclass
class _ImageCall:
    model: str
    key: str
    start: float
    cost: float | None = None


class ComparisonTransport(httpx.AsyncBaseTransport):
    """Cache the exact serialized request at the dispatch point of each port attempt."""

    def __init__(
        self,
        budget: Budget,
        cache_dir: Path | None,
        *,
        secrets: tuple[str, ...] = (),
        inner: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._budget = budget
        self._inner = inner if inner is not None else httpx.AsyncHTTPTransport()
        self._cache = _ResponseCache(cache_dir, secrets) if cache_dir is not None else None
        self._pending_images: dict[asyncio.Task[object], _ImageCall] = {}
        self.image_calls: list[LlmCallRecord] = []

    async def aclose(self) -> None:
        await self._inner.aclose()

    def _record_image(
        self,
        call: _ImageCall,
        outcome: Literal["ok", "error", "invalid_schema"],
    ) -> None:
        self.image_calls.append(
            LlmCallRecord(
                agent="image",
                node="image.generate",
                prompt_ref="",
                model_alias="image",
                model_name=call.model,
                seed=None,
                input_hash=call.key,
                params={"cost": call.cost} if call.cost is not None else {},
                status="error" if outcome == "error" else "ok",
                attempt=1,
                transport_attempt=1,
                schema_failures=int(outcome != "ok"),
                latency_ms=int((monotonic() - call.start) * 1000),
            )
        )

    async def _send(self, request: httpx.Request, limit: int | None = None) -> httpx.Response:
        response = await self._inner.handle_async_request(request)
        try:
            raw = await response.aread() if limit is None else await _read_bounded(response, limit)
            headers = response.headers.copy()
            if limit is None:
                # aread() has already decoded any HTTP compression.
                headers.pop("Content-Encoding", None)
            return httpx.Response(response.status_code, headers=headers, content=raw)
        finally:
            await response.aclose()

    def _abandoned_image(self, task: asyncio.Task[object]) -> None:
        if call := self._pending_images.pop(task, None):
            self._record_image(call, "error")

    async def _generate(
        self, request: httpx.Request, budget: Budget, call: _ImageCall
    ) -> httpx.Response:
        budget.reserve()
        outcome: Literal["ok", "error", "invalid_schema"] = "error"
        deferred = False
        try:
            try:
                response = await self._send(request, _MAX_GENERATION_BYTES)
                image = (
                    _image_body(_json_body(response.content))
                    if response.status_code == 200
                    else None
                )
                if image is not None:
                    call.cost = _reported_cost(image.image_cost())
            finally:
                budget.settle(call.cost)

            if image is None:
                if response.status_code == 200:
                    outcome = "invalid_schema"
            else:
                (item,) = image.data
                if item.b64_json:
                    decodes = await asyncio.to_thread(_decode_base64_image, item.b64_json)
                    outcome = "ok" if decodes else "invalid_schema"
                elif item.url:
                    if _download_url(item.url) is not None and (task := asyncio.current_task()):
                        # A generation and its download run in the same adapter task.
                        self._pending_images[task] = call
                        task.add_done_callback(self._abandoned_image)
                        deferred = True
                else:
                    outcome = "invalid_schema"
            return response
        finally:
            if not deferred:
                self._record_image(call, outcome)

    async def _download(self, request: httpx.Request, budget: Budget) -> httpx.Response:
        task = asyncio.current_task()
        call = self._pending_images.pop(task, None) if task is not None else None
        ok = False
        try:
            budget.reserve()
            try:
                response = await self._send(request, _MAX_IMAGE_BYTES)
            finally:
                budget.settle(0)
            if call is not None and response.status_code == 200:
                content_type = response.headers.get("Content-Type", "").lower()
                ok = content_type.startswith("image/") and await asyncio.to_thread(
                    _image_decodes, response.content
                )
            return response
        finally:
            if call is not None:
                self._record_image(call, "ok" if ok else "error")

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        active = _active_model_request.get()
        budget, timing = active if active is not None else (self._budget, _RequestTiming())
        if request.method == "GET":
            return await self._download(request, budget)
        budget.check_stopped()
        body = _json_body(request.content)
        model = str(body.get("model", "")) if body is not None else ""
        key = sha256(
            json.dumps([str(request.url), body], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        start = monotonic()
        if request.url.path.endswith("/images/generations"):
            return await self._generate(request, budget, _ImageCall(model, key, start))

        chat = request.url.path.endswith("/chat/completions")
        cache = (
            self._cache
            if request.method == "POST"
            and body is not None
            and (chat or request.url.path.endswith("/embeddings"))
            else None
        )
        if cache is not None and (cached := cache.read(key)) is not None:
            budget.cached_requests += 1
            timing.latency_ms = cached.latency_ms
            timing.cached = True
            return httpx.Response(200, json=cached.body)

        budget.reserve()
        provider_body: dict[str, JsonValue] | None = None
        try:
            response = await self._send(request)
            timing.latency_ms = int((monotonic() - start) * 1000)
            if response.is_success:
                provider_body = _json_body(response.content)
        finally:
            budget.settle(_response_cost(provider_body))
        if (
            cache is not None
            and provider_body is not None
            and (not chat or _usable_chat(provider_body))
        ):
            cache.write(key, _CachedResponse(body=provider_body, latency_ms=timing.latency_ms))
        return response


def run_live_cell(
    cell: Cell,
    *,
    sets: Sequence[EvalSet],
    env: Mapping[str, str],
    budget: Budget,
    cache_dir: Path | None,
    timeout_s: float = 120,
) -> CellResult:
    cases: list[CaseRun] = []
    image_calls: list[LlmCallRecord] = []
    stopped_at: str | None = None
    key_names = {
        endpoint.api_key_env
        for endpoint in cell.registry.endpoints.values()
        if endpoint.api_key_env is not None
    }
    if cell.image is not None:
        key_names.add(cell.image.api_key_env)
    secrets = tuple(env[name] for name in key_names if env.get(name))
    with TemporaryDirectory(prefix="content-gen-evals-") as workdir:
        for eval_set in sets:
            transport = ComparisonTransport(budget, cache_dir, secrets=secrets)
            image_cursor = 0

            def before_case(
                case: EvalCase,
                set_name: str = eval_set.name,
                image_transport: ComparisonTransport = transport,
            ) -> bool:
                nonlocal stopped_at, image_cursor
                if budget.reason is not None:
                    return False
                stopped_at = f"{set_name}/{case.id}"
                image_cursor = len(image_transport.image_calls)
                return True

            runs = run_set(
                eval_set,
                backend="live",
                timeout_s=timeout_s,
                live=LiveConfig(
                    cell.registry,
                    env,
                    Path(workdir),
                    cell.image,
                    transport,
                    wrap_model=lambda port: _BudgetedText(port, budget),
                    wrap_vision=lambda port: _BudgetedVision(port, budget),
                    before_case=before_case,
                    case_interrupted=lambda: budget.denied,
                ),
            )
            cases.extend(runs)
            image_calls.extend(
                transport.image_calls[:image_cursor] if budget.denied else transport.image_calls
            )
            if budget.reason is not None:
                break
    return CellResult(
        cases,
        tuple(image_calls),
        len(cases) == sum(len(eval_set.cases) for eval_set in sets),
        stopped_at,
    )
