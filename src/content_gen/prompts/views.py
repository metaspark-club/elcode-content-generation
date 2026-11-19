"""Compile the release-1 agent views and enforce doc 12 §§2.4-2.6 budgets."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Protocol

from .assemble import DYNAMIC_ORDER, STATIC_ORDER
from .blocks import Rendered, RenderInput, render
from .blocks.core import VERSION, RenderOptions, mapping, records
from .core_rules import CORE_RULES_V1


@dataclass(frozen=True, slots=True)
class BlockView:
    mode: Literal["full", "slice"]
    variant: str | None = None


_FULL = BlockView("full")
_NAME = BlockView("slice", "name_glossary")
_AUDIENCE = BlockView("slice", "selected_summary")
_TONE = BlockView("slice", "tone_hard")
_SELECTED = BlockView("slice", "selected")
_LENGTH = BlockView("slice", "length")
_LAYOUT = BlockView("slice", "layout")
_VISUAL = BlockView("slice", "visual")
_CAPTION = BlockView("slice", "caption")

AGENT_VIEWS: Mapping[str, Mapping[str, BlockView]] = MappingProxyType(
    {
        agent: MappingProxyType(blocks)
        for agent, blocks in {
            "C0": {
                "brand_profile": _NAME,
                "audience": _AUDIENCE,
                "pillar": BlockView("slice", "names"),
                "campaign": BlockView("slice", "names"),
                "channel_spec": _FULL,
            },
            "C1": {
                "brand_profile": _NAME,
                "audience": _FULL,
                "positioning": _FULL,
                "voice": _TONE,
                "pillar": _FULL,
                "campaign": _SELECTED,
                "fact_ledger": _SELECTED,
                "constraints": _FULL,
                "channel_spec": _FULL,
                "learned_rules": _FULL,
                "recent_posts": _FULL,
                "evidence": _SELECTED,
            },
            "C2": {
                "pillar": _SELECTED,
                "fact_ledger": _FULL,
                "constraints": _FULL,
                "evidence": _FULL,
                "assets": _FULL,
            },
            "C3": {
                "brand_profile": _NAME,
                "audience": _AUDIENCE,
                "positioning": _FULL,
                "voice": _FULL,
                "pillar": _SELECTED,
                "campaign": _SELECTED,
                "fact_ledger": _FULL,
                "constraints": _FULL,
                "channel_spec": _FULL,
                "learned_rules": _FULL,
                "exemplars": _FULL,
                "recent_posts": _FULL,
                "evidence": _SELECTED,
            },
            "C5": {
                "voice": _FULL,
                "constraints": _FULL,
                "channel_spec": _FULL,
                "learned_rules": _CAPTION,
                "exemplars": BlockView("slice", "anchors"),
                "recent_posts": BlockView("slice", "openings"),
            },
            "C6": {"fact_ledger": _FULL, "constraints": _FULL},
            "C8": {
                "voice": _TONE,
                "fact_ledger": _SELECTED,
                "constraints": _FULL,
                "channel_spec": _LENGTH,
                "learned_rules": _CAPTION,
            },
            "V0": {
                "voice": _TONE,
                "visual_identity": _LAYOUT,
                "fact_ledger": _SELECTED,
                "constraints": _FULL,
                "channel_spec": _LENGTH,
            },
            "V1": {
                "brand_profile": _NAME,
                "audience": _AUDIENCE,
                "voice": BlockView("slice", "mood"),
                "pillar": _SELECTED,
                "campaign": _SELECTED,
                "visual_identity": _FULL,
                "constraints": _VISUAL,
                "channel_spec": _LENGTH,
                "learned_rules": BlockView("full", "visual"),
                "exemplars": _VISUAL,
                "recent_posts": BlockView("full", "visual"),
                "assets": _FULL,
            },
            "V2": {
                "pillar": _SELECTED,
                "visual_identity": BlockView("slice", "imagery"),
                "constraints": _FULL,
                "assets": _FULL,
            },
            "V3": {
                "visual_identity": _FULL,
                "constraints": _VISUAL,
                "learned_rules": _VISUAL,
            },
            "R1": {
                "voice": _TONE,
                "pillar": _SELECTED,
                "visual_identity": _LAYOUT,
                "learned_rules": _CAPTION,
            },
        }.items()
    }
)

DEFAULT_CAPS: Mapping[str, int] = MappingProxyType(
    {
        "brand_profile": 400,
        "audience": 600,
        "positioning": 800,
        "voice": 1_100,
        "pillar+campaign": 700,
        "visual_identity": 1_000,
        "fact_ledger": 600,
        "learned_rules": 400,
        "exemplars": 900,
        "recent_posts": 400,
        "channel_spec+constraints": 400,
        "evidence": 900,
        "system": 1_200,
        "total": 8_500,
    }
)

_Limit = Literal["max_recent", "max_exemplars", "max_learned", "max_facts", "max_voc", "max_hooks"]
_TRUNCATION_ORDER: tuple[tuple[str, _Limit], ...] = (
    ("recent_posts", "max_recent"),
    ("exemplars", "max_exemplars"),
    ("learned_rules", "max_learned"),
    ("fact_ledger", "max_facts"),
    ("audience", "max_voc"),
    ("voice", "max_hooks"),
)


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...


class ApproxTokenizer:
    """Release-1 approximation: ceil(character count / 4)."""

    def count(self, text: str) -> int:
        return (len(text) + 3) // 4


_APPROX_TOKENIZER = ApproxTokenizer()


class ContextBudgetError(ValueError):
    """The context cannot fit the named token budget without cutting protected text."""


@dataclass(frozen=True, slots=True)
class CompiledContext:
    blocks: dict[str, Rendered]
    tokens: dict[str, int]
    total: int
    truncations: list[str]


def compile_context(
    agent: str,
    inp: RenderInput,
    *,
    system_text: str,
    tokenizer: Tokenizer = _APPROX_TOKENIZER,
    caps: Mapping[str, int] = DEFAULT_CAPS,
) -> CompiledContext:
    """Budget the system, matrix blocks and request; return only the matrix blocks.

    system_text is the agent's system text, excluding CORE_RULES. The caller
    assembles the same rendered user_request separately with the task and schema.
    """
    if agent not in AGENT_VIEWS:
        raise ValueError(f"Unsupported context agent: {agent}")
    views = AGENT_VIEWS[agent]
    budgets = {**DEFAULT_CAPS, **caps}
    system = f"{CORE_RULES_V1}\n\n{system_text.strip()}".rstrip()
    request = render(f"user_request@{VERSION}", inp).text
    tokens = {"system": tokenizer.count(system), "user_request": tokenizer.count(request)}
    blocks: dict[str, Rendered] = {}
    limits = {name: RenderOptions(variant=view.variant) for name, view in views.items()}
    fact_scope: RenderOptions = {}
    if "fact_ledger" in views:
        fact_scope = {
            "max_facts": 8,
            "selected_facts_only": views["fact_ledger"].variant == "selected",
        }
    if "voice" in views and views["voice"].mode == "full":
        fields = mapping(inp.snapshot.get("fields"))
        limits["voice"]["max_hooks"] = len(records(fields.get("s5.hooks.library")))
    if "learned_rules" in views:
        limits["learned_rules"]["max_learned"] = 8

    def refresh(name: str) -> None:
        options: RenderOptions = {**fact_scope, **limits[name]}
        block = render(f"{name}@{VERSION}", inp, **options)
        blocks[name] = block
        tokens[name] = tokenizer.count(block.text)

    for name in views:
        refresh(name)

    def measure() -> tuple[int, tuple[str, int, int] | None]:
        # Count the assembled context string (including separators) rather than
        # assuming a real tokenizer is additive across block boundaries.
        user = "\n\n".join(
            request if name == "user_request" else blocks[name].text
            for name in (*STATIC_ORDER, *DYNAMIC_ORDER)
            if name == "user_request" or name in blocks
        )
        total = tokens["system"] + tokenizer.count(user)
        for group, cap in budgets.items():
            used = total if group == "total" else sum(tokens.get(n, 0) for n in group.split("+"))
            if used > cap:
                return total, (group, used, cap)
        return total, None

    truncations: list[str] = []
    total, exceeded = measure()
    for name, knob in _TRUNCATION_ORDER:
        while exceeded is not None and name in blocks and blocks[name].removable > 0:
            block = blocks[name]
            keep = block.removable - 1
            if knob == "max_facts":
                fact_scope["max_facts"] = keep
                dropped = block.removable_fact_ids[-1]
                # Citation-bearing blocks affected by the drop must share the
                # reduced ledger, so the compiler never leaves a dangling citation.
                for other, rendered in blocks.items():
                    if other not in (name, "constraints") and dropped in rendered.fact_dependencies:
                        refresh(other)
            else:
                limits[name][knob] = keep
            refresh(name)
            truncations.append(f"{name}:{keep}")
            total, exceeded = measure()
    if exceeded is not None:
        group, used, cap = exceeded
        raise ContextBudgetError(f"{group} exceeds context budget: {used} tokens (cap {cap})")
    return CompiledContext(blocks, tokens, total, truncations)
