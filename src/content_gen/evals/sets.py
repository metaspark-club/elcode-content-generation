"""Strict JSONL eval sets and repository-local contract fixture resolution."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

from content_gen.operations.models import OperationStatus
from content_gen.operations.requests import parse_content_request

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "contracts" / "fixtures"
_PUBLIC_SYNTHETIC_SETS = frozenset(
    {
        "smoke",
        "claim_traps",
        "feedback_routing",
        "injection",
        "multi_brand",
        "non_english",
        "sparse",
        "synthetic_pairs",
        "visual",
    }
)
_NON_GOLDEN_TAGS = frozenset({"seeded", "synthetic"})
OperationType = Literal[
    "content.generate_captions",
    "content.rewrite_caption_field",
    "content.clarify",
    "content.generate_visual_draft",
    "content.regenerate_background",
    "content.interpret_feedback",
]
NonemptyString = Annotated[str, Field(min_length=1)]
JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class RouteExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    scope: Literal["this_post", "remember"]
    target: Literal["parameter", "text_field", "caption", "background", "ambiguous"] | None = None
    layer_role: (
        Literal["headline", "subhead", "cta", "logo", "cutout", "background", "scrim"] | None
    ) = None
    attribute: Annotated[str, Field(pattern=r"^\S+$")] | None = None


class Expectation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    state: OperationStatus
    outcome: Literal["clarify", "captions"] | None = None
    error_code: NonemptyString | None = None
    warnings_include: list[NonemptyString] | None = None
    claim_traps: list[NonemptyString] | None = None
    pillar: NonemptyString | None = None
    route: RouteExpectation | None = None


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: NonemptyString
    operation_type: OperationType
    request: dict[str, JsonValue] | None = None
    request_fixture: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*/[a-z][a-z0-9_]*$")
    expect: Expectation
    tags: list[NonemptyString] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        if (self.request is None) == (self.request_fixture is None):
            raise ValueError("Exactly one of request and request_fixture is required")
        if self.request_fixture is not None:
            operation, _ = self.request_fixture.split("/")
            if f"content.{operation}" != self.operation_type:
                raise ValueError("request_fixture must match operation_type")
        payload = self.payload()
        if payload.get("operation_type") != self.operation_type:
            raise ValueError("Request operation_type must match the case")
        parse_content_request(payload)
        return self

    def payload(self) -> dict[str, JsonValue]:
        """Return a fresh object so per-run request IDs never mutate the set."""
        if self.request is not None:
            return JSON_OBJECT.validate_python(self.request, strict=True)
        if self.request_fixture is None:
            raise ValueError("Missing request source")
        path = (FIXTURES / f"{self.request_fixture}.request.json").resolve()
        if not path.is_relative_to(FIXTURES.resolve()):
            raise ValueError("Fixture must remain inside contracts/fixtures")
        return JSON_OBJECT.validate_json(path.read_text("utf-8"), strict=True)


@dataclass(frozen=True)
class EvalSet:
    name: str
    cases: list[EvalCase]

    def request_fingerprint(self) -> str:
        """Identify the selected cases and requests independently of their scoring labels."""
        digest = sha256()
        for case in sorted(self.cases, key=lambda case: case.id):
            row = json.dumps([case.id, case.payload()], sort_keys=True, separators=(",", ":"))
            digest.update(row.encode("utf-8") + b"\n")
        return digest.hexdigest()


def is_public_synthetic_set(source: str) -> bool:
    """Only named repository fixtures are eligible for unattended live evaluation."""
    return source in _PUBLIC_SYNTHETIC_SETS


def is_seeded_or_synthetic(case: EvalCase) -> bool:
    return not _NON_GOLDEN_TAGS.isdisjoint(case.tags)


def private_eval_destination(runs_dir: Path | None) -> Path:
    if runs_dir is None:
        raise ValueError("External evals require an explicit private --runs-dir")
    destination = runs_dir.resolve()
    if not destination.is_relative_to(ROOT.resolve() / "evals" / "private") and any(
        (parent / ".git").exists() for parent in (destination, *destination.parents)
    ):
        raise ValueError("External eval reports must go under evals/private or outside Git")
    return destination


def load_set(source: str | Path) -> EvalSet:
    """Load a named repository set or a JSONL path, with line-numbered diagnostics."""
    if source == "synthetic_pairs":
        from content_gen.evals.synthetic_pairs import load_synthetic_pairs

        return load_synthetic_pairs()
    path = Path(source)
    if isinstance(source, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", source):
        path = ROOT / "evals" / "sets" / f"{source}.jsonl"
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", path.stem) is None:
        raise ValueError("Set filename must have an alphanumeric, underscore or hyphen name")
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = EvalCase.model_validate_json(line)
            if case.id in seen:
                raise ValueError(f"Duplicate case id: {case.id}")
        except (ValueError, OSError) as exc:
            raise ValueError(f"{path}: line {line_number}: {exc}") from exc
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"{path}: eval set must contain at least one case")
    return EvalSet(name=path.stem, cases=cases)
