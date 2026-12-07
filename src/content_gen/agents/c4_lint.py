"""C4 pure-code lint orchestration; retry budgets belong to the graph."""

import math
from dataclasses import dataclass, replace
from html import escape

from content_gen.agents.c4_checks import (
    ISSUE_ORDER,
    CandidateLint,
    Issue,
    LintContext,
    check_candidate,
)
from content_gen.agents.caption_types import CaptionSet
from content_gen.ports.embedding import EmbeddingPort

__all__ = ["CandidateLint", "Issue", "LintContext", "LintReport", "lint"]


# BGE-M3 scores distinct captions about one offer up to 0.93 and copies with swapped
# synonyms or reordered sentences from 0.95 (measured on live drafts, 2026-12-07).
NEAR_DUPLICATE = 0.94


@dataclass(frozen=True)
class LintReport:
    results: tuple[CandidateLint, ...]
    passed: bool
    revision_instructions: str | None


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    left_norm, right_norm = math.hypot(*left), math.hypot(*right)
    if not left_norm or not right_norm:
        return 0.0
    return sum((a / left_norm) * (b / right_norm) for a, b in zip(left, right, strict=True))


async def lint(candidates: CaptionSet, ctx: LintContext, embedder: EmbeddingPort) -> LintReport:
    results = [check_candidate(candidate, ctx) for candidate in candidates.candidates]
    embeddings = await embedder.embed([result.fixed.caption for result in results])
    if len(embeddings) != len(results):
        raise ValueError("Embedding port must return one vector per caption")
    dimension = len(embeddings[0])
    if not dimension or any(
        len(vector) != dimension or any(not math.isfinite(value) for value in vector)
        for vector in embeddings
    ):
        raise ValueError("Embedding port must return finite, same-dimensional nonempty vectors")
    for later, vector in enumerate(embeddings):
        hard = results[later].hard
        if any(cosine(earlier, vector) >= NEAR_DUPLICATE for earlier in embeddings[:later]):
            hard += (
                Issue("near_duplicate", "Make this candidate distinct from earlier candidates."),
            )
        results[later] = replace(
            results[later],
            hard=tuple(sorted(hard, key=lambda issue: ISSUE_ORDER.index(issue.code))),
        )
    # Static messages deliberately never echo caption text into model instructions.
    lines = [
        f"{escape(result.angle_id)}: {issue.code}: {issue.message}"
        for result in results
        for issue in result.hard
    ]
    revision = (
        "\n".join(["<revision_instructions>", *lines, "</revision_instructions>"])
        if lines
        else None
    )
    return LintReport(tuple(results), not lines, revision)
