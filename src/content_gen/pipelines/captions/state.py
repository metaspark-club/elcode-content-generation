"""Public graph inputs and results, plus operation-local LangGraph state."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from content_gen.agents.c0_intent import C0Result
from content_gen.agents.c1_strategist import C1Result
from content_gen.agents.c2_evidence import C2Result
from content_gen.agents.c3_copywriter import C3Result
from content_gen.agents.c4_checks import BriefPrice
from content_gen.agents.c4_lint import LintReport
from content_gen.agents.c5_voice import C5Result
from content_gen.agents.c6_claims import C6Result
from content_gen.agents.caption_types import CaptionCandidate, CaptionSet
from content_gen.operations.retry import QualityBudget, QualityBudgetExceeded
from content_gen.ports.embedding import EmbeddingPort
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.registry import PromptRegistry


@dataclass(frozen=True)
class CaptionRequest:
    snapshot: Mapping[str, object]
    brand_id: str
    platform: str
    request_text: str | None = None
    button: Mapping[str, str | None] | None = None
    previous: tuple[CaptionCandidate, ...] | None = None
    revision_instructions: str | None = None
    prices: tuple[BriefPrice, ...] = ()


@dataclass(frozen=True)
class CaptionGraphDeps:
    model: ModelPort
    prompts: PromptRegistry
    models: ModelRegistry
    embedder: EmbeddingPort


@dataclass(frozen=True)
class CaptionGraphResult:
    status: Literal["ready", "clarify", "unsupported_language", "failed"]
    output: dict[str, object] | None = None
    warnings: tuple[str, ...] = ()
    needs_input: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None
    injection_suspected: bool = False
    stages: tuple[str, ...] = ()
    budget: Mapping[str, int] = field(default_factory=dict)


type Loop = Literal["lint", "critics"]


@dataclass
class RunProgress:
    stages: list[str] = field(default_factory=list)
    done: int = 0
    counts: dict[Loop, int] = field(default_factory=lambda: {"lint": 0, "critics": 0})
    _revisions: QualityBudget = field(default_factory=lambda: QualityBudget(2))

    def try_revision(self, loop: Loop) -> bool:
        try:
            self._revisions.spend()
        except QualityBudgetExceeded:
            return False
        self.counts[loop] += 1
        return True


@dataclass(frozen=True)
class CriticRound:
    captions: CaptionSet
    lint: LintReport
    voice: C5Result
    claims: C6Result

    def lint_passed(self) -> set[str]:
        return {item.angle_id for item in self.lint.results if not item.hard}

    def eligible(self) -> set[str]:
        return {
            str(score["candidate"]) for score in self.voice.scores if not score["hard_fail"]
        } & self.lint_passed()


class CaptionUpdate(TypedDict, total=False):
    intent: C0Result
    plan: C1Result
    evidence: C2Result
    draft: C3Result
    lint: LintReport
    revision: str | None
    revision_loop: Loop | None
    history: tuple[CriticRound, ...]
    settled: CriticRound
    prior_audits: list[dict[str, object]]
    warnings: list[str]
    result: CaptionGraphResult


class CaptionState(CaptionUpdate):
    progress: RunProgress
    prices: tuple[BriefPrice, ...]
