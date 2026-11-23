"""Run and rank one-role-at-a-time comparisons against a shared baseline."""

import json
import tomllib
from base64 import b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from hashlib import sha256
from math import isfinite
from os import replace as replace_file
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from typing import Annotated, Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from content_gen.adapters.real.sovereign_image import (
    _MAX_GENERATION_BYTES,
    _MAX_IMAGE_BYTES,
    _GenerationResponse,
)
from content_gen.evals.report import Aggregate, aggregate_scores
from content_gen.evals.runner import CaseRun, LiveConfig, run_set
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
    ModelRegistry,
    ModelRegistryError,
    _Config,
)
from content_gen.wiring import ImageModelConfig, load_default_prompts

NonBlank = Annotated[str, Field(pattern=r"\S")]
AgentCode = Annotated[str, Field(pattern=r"^(C[0-9]|V[0-4]|R1)$")]
Rate = Annotated[float, Field(ge=0, le=1)]


class Role(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    name: NonBlank
    kind: Literal["agents", "image"] = "agents"
    agents: list[AgentCode] = Field(default_factory=list)
    candidates: list[NonBlank] = Field(min_length=1)
    min_pass_rate: Rate | None = None
    min_schema_valid: Rate = 0.95

    @model_validator(mode="after")
    def validate_role(self) -> Self:
        if bool(self.agents) == (self.kind == "image"):
            raise ValueError("Specify agents or kind = 'image'")
        if len(set(self.agents)) != len(self.agents) or len(set(self.candidates)) != len(
            self.candidates
        ):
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


def _with_candidate(registry: ModelRegistry, agents: list[str], candidate: str) -> ModelRegistry:
    endpoints = dict(registry.endpoints)
    bindings = dict(registry.bindings)
    cloned: dict[str, Endpoint] = {}
    index = len(endpoints)
    for agent in agents:
        binding = bindings.get(agent, AgentBinding(agent))
        endpoint = _agent_endpoint(registry, binding)
        if endpoint.alias not in cloned:
            while f"eval-candidate-{index}" in endpoints:
                index += 1
            alias = f"eval-candidate-{index}"
            endpoint_clone = replace(endpoint, alias=alias, model_name=candidate)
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
        for candidate in role.candidates:
            if role.kind == "image":
                assert matrix.image is not None
                image = matrix.image.model_copy(update={"model": candidate})
                cells.append(Cell(role, candidate, baseline, image))
            else:
                registry = _with_candidate(baseline, role.agents, candidate)
                cells.append(Cell(role, candidate, registry, matrix.image))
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
    schema_valid_rate: float | None
    repair_rate: float | None
    transport_failures: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    cost: float | None


@dataclass(frozen=True)
class ScoredCell:
    candidate: str
    complete: bool
    metrics: CellMetrics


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
        if i + 1 == len(calls) or (calls[i + 1].attempt, calls[i + 1].transport_attempt) == (1, 1)
    ]
    latencies = [row.latency_ms for row in calls]
    measured_costs = [_reported_cost(row.params.get("cost")) for row in calls]
    costs = [Decimal(str(value)) for value in measured_costs if value is not None]
    # schema_failures is cumulative across the logical call. A successful repair
    # has one earlier schema failure and no failure on its final attempt.
    metrics = CellMetrics(
        pass_rate=mean(case.passed for case in result.cases) if result.cases else None,
        case_checks=aggregate_scores(result.cases),
        cases=len(result.cases),
        calls=len(calls),
        schema_valid_rate=(
            mean(row.status == "ok" and row.schema_failures < row.attempt for row in finals)
            if finals
            else None
        ),
        repair_rate=mean(row.attempt > 1 for row in finals) if finals else None,
        transport_failures=sum(row.status == "error" for row in calls),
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
    )
    return ScoredCell(candidate, result.complete, metrics)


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
    completed = [cell for cell in candidates if cell.complete]
    qualified = [
        cell
        for cell in completed
        if threshold is not None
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


_active_model_budget: ContextVar[Budget | None] = ContextVar(
    "comparison_model_budget", default=None
)


@contextmanager
def _model_request(budget: Budget) -> Iterator[None]:
    budget.check_stopped()
    token = _active_model_budget.set(budget)
    try:
        yield
    finally:
        _active_model_budget.reset(token)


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
        with _model_request(self.budget):
            return await self.inner.chat(call, messages, json_schema)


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
        with _model_request(self.budget):
            return await self.inner.chat(call, messages, images, json_schema)


@dataclass
class _ResponseCache:
    directory: Path
    secrets: tuple[str, ...]

    def read(self, key: str) -> dict[str, JsonValue] | None:
        try:
            return JSON_OBJECT.validate_json((self.directory / f"{key}.json").read_bytes())
        except (FileNotFoundError, ValidationError):
            return None

    def write(self, key: str, body: dict[str, JsonValue]) -> None:
        data = json.dumps(body, ensure_ascii=False, allow_nan=False)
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


def _free_response(body: dict[str, JsonValue], *, image: bool) -> dict[str, JsonValue]:
    if image:
        items = body.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict):
            items[0]["cost"] = 0
    else:
        usage = body.get("usage")
        body["usage"] = {**(usage if isinstance(usage, dict) else {}), "cost": 0}
    return body


async def _buffer_response(response: httpx.Response, limit: int | None) -> bytes:
    if limit is None:
        return await response.aread()
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        return b""  # The image adapter rejects encoded responses before it reads them.
    data = bytearray()
    async for chunk in response.aiter_bytes():
        if len(data) + len(chunk) > limit:
            raise httpx.ReadError("Provider image response exceeded the size limit")
        data.extend(chunk)
    return bytes(data)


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
        self._pending_downloads: dict[str, tuple[str, dict[str, JsonValue]]] = {}
        self.image_calls: list[LlmCallRecord] = []

    async def aclose(self) -> None:
        await self._inner.aclose()

    def _record_image(
        self,
        model: str,
        key: str,
        start: float,
        cost: float | None,
        *,
        transport_failed: bool,
        schema_valid: bool,
        cached: bool = False,
    ) -> None:
        self.image_calls.append(
            LlmCallRecord(
                agent="image",
                node="image.generate",
                prompt_ref="",
                model_alias="image",
                model_name=model,
                seed=None,
                input_hash=key,
                params={"cost": cost} if cost is not None else {},
                status="error" if transport_failed else "ok",
                attempt=1,
                transport_attempt=1,
                schema_failures=int(not schema_valid),
                latency_ms=0 if cached else int((monotonic() - start) * 1000),
            )
        )

    def _cache_provider_response(
        self,
        key: str,
        body: dict[str, JsonValue],
        image: _GenerationResponse | None,
    ) -> None:
        assert self._cache is not None
        if image is not None:
            item = image.data[0]
            if item.b64_json:
                # Keep only the fields needed to replay. Provider URLs can carry signed tokens.
                self._store_image(key, body, item.b64_json)
            elif item.url:
                self._pending_downloads[str(httpx.URL(item.url))] = (key, body)
        else:
            self._cache.write(key, body)

    def _store_image(self, key: str, body: dict[str, JsonValue], b64: str) -> None:
        assert self._cache is not None
        image = _image_body(body)
        assert image is not None
        self._cache.write(
            key,
            {
                "model": image.model,
                "data": [{"b64_json": b64, "cost": image.image_cost()}],
            },
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        budget = _active_model_budget.get() or self._budget
        budget.check_stopped()
        url = str(request.url)
        download = request.method == "GET"
        image = not download and request.url.path.endswith("/images/generations")
        body = _json_body(request.content) if not download else None
        model = str(body.get("model", "")) if body is not None else ""
        suffix = "/images/generations" if image else "/chat/completions"
        if request.url.path.endswith("/embeddings"):
            suffix = "/embeddings"
        key = sha256(
            json.dumps(
                [url.removesuffix(suffix), model, body],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        start = monotonic()
        if self._cache is not None and body is not None:
            cached = self._cache.read(key)
            if cached is not None:
                budget.cached_requests += 1
                if image:
                    self._record_image(
                        model,
                        key,
                        start,
                        0,
                        transport_failed=False,
                        schema_valid=True,
                        cached=True,
                    )
                return httpx.Response(200, json=_free_response(cached, image=image))

        budget.reserve()
        limit = _MAX_IMAGE_BYTES if download else _MAX_GENERATION_BYTES if image else None
        provider_body: dict[str, JsonValue] | None = None
        parsed_image: _GenerationResponse | None = None
        transport_failed = True
        cost: float | None = 0 if download else None
        try:
            response = await self._inner.handle_async_request(request)
            try:
                raw = await _buffer_response(response, limit)
                headers = response.headers.copy()
                transport_failed = (
                    response.status_code != 200 if image or download else not response.is_success
                )
                if not transport_failed and not download:
                    provider_body = _json_body(raw)
                    parsed_image = _image_body(provider_body) if image else None
                    cost = (
                        _reported_cost(parsed_image.image_cost())
                        if parsed_image is not None
                        else None
                        if image
                        else _response_cost(provider_body)
                    )
            finally:
                await response.aclose()
        finally:
            budget.settle(cost)
            if image:
                self._record_image(
                    model,
                    key,
                    start,
                    cost,
                    transport_failed=transport_failed,
                    schema_valid=bool(
                        parsed_image and (parsed_image.data[0].url or parsed_image.data[0].b64_json)
                    ),
                )

        if self._cache is not None and not transport_failed:
            if download:
                pending = self._pending_downloads.pop(url, None)
                if (
                    pending is not None
                    and raw
                    and headers.get("Content-Type", "").lower().startswith("image/")
                ):
                    self._store_image(*pending, b64encode(raw).decode("ascii"))
            elif provider_body is not None and (not image or parsed_image is not None):
                self._cache_provider_response(key, provider_body, parsed_image)
        if limit is None:
            # aread() has already decoded any HTTP compression.
            headers.pop("Content-Encoding", None)
        return httpx.Response(response.status_code, headers=headers, content=raw)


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
