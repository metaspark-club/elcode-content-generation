"""Immutable C3 output shared by caption agents (doc 12 C3 / #61)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict


class _Boundary(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _Claim(_Boundary):
    fact_id: str
    text_span: str


class _Candidate(_Boundary):
    angle_id: str
    title: str
    hook: str
    caption: str
    cta: str
    cta_id: str
    hashtags: list[str]
    claims_used: list[_Claim]
    assumptions: list[str]
    language: str
    char_count: int


class _Set(_Boundary):
    candidates: list[_Candidate]
    warnings: list[str]
    needs_input: list[str]


@dataclass(frozen=True)
class ClaimUse:
    fact_id: str
    text_span: str

    @classmethod
    def from_dict(cls, value: object) -> Self:
        claim = _Claim.model_validate(value)
        return cls(fact_id=claim.fact_id, text_span=claim.text_span)


@dataclass(frozen=True)
class CaptionCandidate:
    angle_id: str
    title: str
    hook: str
    caption: str
    cta: str
    cta_id: str
    hashtags: tuple[str, ...]
    claims_used: tuple[ClaimUse, ...]
    assumptions: tuple[str, ...]
    language: str
    char_count: int

    @classmethod
    def from_dict(cls, value: object) -> Self:
        return cls._from_validated(_Candidate.model_validate(value))

    @classmethod
    def _from_validated(cls, value: _Candidate) -> Self:
        return cls(
            angle_id=value.angle_id,
            title=value.title,
            hook=value.hook,
            caption=value.caption,
            cta=value.cta,
            cta_id=value.cta_id,
            hashtags=tuple(value.hashtags),
            claims_used=tuple(ClaimUse(c.fact_id, c.text_span) for c in value.claims_used),
            assumptions=tuple(value.assumptions),
            language=value.language,
            char_count=len(value.caption),
        )


@dataclass(frozen=True)
class CaptionSet:
    candidates: tuple[CaptionCandidate, ...]
    warnings: tuple[str, ...]
    needs_input: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.candidates) != 3:
            raise ValueError("C3 must return exactly three caption candidates")

    @classmethod
    def from_dict(cls, value: object) -> Self:
        result = _Set.model_validate(value)
        return cls(
            candidates=tuple(CaptionCandidate.from_dict(c.model_dump()) for c in result.candidates),
            warnings=tuple(result.warnings),
            needs_input=tuple(result.needs_input),
        )
