"""Prompt assembly in the fixed doc 12 §1.3 order, with the §3.3 calling conventions.

    SYSTEM   CORE_RULES + the locked prompt file's role and agent rules (static; no brand data)
    USER     static context blocks, dynamic context blocks, task, output spec, "Return JSON only."

Brand data never goes in the system message, so system prompts stay identical across tenants and
cacheable, and untrusted text can never sit above the rules.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from content_gen.ports.model import ChatMessage

from .blocks import Rendered
from .core_rules import CORE_RULES_V1, FINAL_REMINDER
from .registry import PromptVersion

# Blocks whose content comes from the brand package or the request (doc 12 §2.2).
BRAND_BLOCKS: frozenset[str] = frozenset(
    {
        "brand_profile",
        "audience",
        "positioning",
        "voice",
        "pillar",
        "campaign",
        "visual_identity",
        "fact_ledger",
        "constraints",
        "channel_spec",
        "learned_rules",
        "exemplars",
        "recent_posts",
        "evidence",
        "assets",
        "missing_context",
        "user_request",
    }
)
# §1.3: static context (changes only with the package version) precedes dynamic context,
# each in a fixed order; the user request (rank 3) sits directly above the task.
STATIC_ORDER = ("brand_profile", "voice", "positioning", "audience", "fact_ledger", "constraints")
DYNAMIC_ORDER = (
    "pillar",
    "campaign",
    "channel_spec",
    "visual_identity",
    "learned_rules",
    "exemplars",
    "recent_posts",
    "evidence",
    "assets",
    "missing_context",
    "user_request",
)
assert set(STATIC_ORDER) | set(DYNAMIC_ORDER) == BRAND_BLOCKS

# A closing tag means block *content* is embedded; mentioning a tag by name (as CORE_RULES
# does with <fact_ledger>) is allowed.
_CLOSING_TAG = re.compile(r"<\s*/\s*([a-z_*]+)\s*>", re.IGNORECASE)


class PromptAssemblyError(ValueError):
    """The prompt would break the §1.3 order or the §3.3 conventions."""


@dataclass(frozen=True, slots=True)
class PromptParts:
    prompt: PromptVersion  # locked prompt file: its system_text is platform-written, static
    blocks: Mapping[str, Rendered]
    task: str
    output_schema: Mapping[str, object]


def render_system_message(system_text: str) -> str:
    """Format and validate the system message shared by budgeting and assembly."""
    # Role and agent rules come only from the locked prompt file (never tenant data); CORE_RULES
    # leads so the precedence rule is read first. The scan below is defence in depth.
    system = f"{CORE_RULES_V1}\n\n{system_text.strip()}".rstrip()
    for match in _CLOSING_TAG.finditer(system):
        tag = match.group(1).lower()
        if tag in BRAND_BLOCKS or tag.startswith("untrusted_"):
            raise PromptAssemblyError(
                f"system message must not contain the <{tag}> block (doc 12 §3.3)"
            )
    return system


def _ordered(blocks: Mapping[str, Rendered]) -> Sequence[str]:
    unknown = sorted(set(blocks) - BRAND_BLOCKS)
    if unknown:
        raise PromptAssemblyError(f"unknown prompt blocks: {', '.join(unknown)}")
    return [blocks[name].text for name in (*STATIC_ORDER, *DYNAMIC_ORDER) if name in blocks]


def render_user_message(
    blocks: Mapping[str, Rendered], task: str, output_schema: Mapping[str, object]
) -> str:
    """Format the exact user message shared by budgeting and assembly."""
    schema = json.dumps(dict(output_schema), ensure_ascii=False, sort_keys=True, indent=1)
    return "\n\n".join(
        [
            *_ordered(blocks),
            f"<task>\n{task.strip()}\n</task>",
            f"<output_schema>\n{schema}\n</output_schema>",
            FINAL_REMINDER,
        ]
    )


def assemble(parts: PromptParts) -> list[ChatMessage]:
    """Build [system, user] messages in the fixed order; the output spec is always last."""
    return [
        ChatMessage(role="system", content=render_system_message(parts.prompt.system_text)),
        ChatMessage(
            role="user", content=render_user_message(parts.blocks, parts.task, parts.output_schema)
        ),
    ]
