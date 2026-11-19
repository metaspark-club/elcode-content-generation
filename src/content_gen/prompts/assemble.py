"""Prompt assembly in the fixed doc 12 §1.3 order, with the §3.3 calling conventions.

    SYSTEM   role + CORE_RULES + agent rules (static; no brand data)
    USER     static context blocks, dynamic context blocks, task, output spec, "Return JSON only."

Brand data never goes in the system message, so system prompts stay identical across tenants and
cacheable, and untrusted text can never sit above the rules.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from content_gen.ports.model import ChatMessage

from .core_rules import CORE_RULES_V1, FINAL_REMINDER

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
# §1.3: static context (changes only with the package version) precedes dynamic context.
STATIC_ORDER = ("brand_profile", "voice", "positioning", "audience", "fact_ledger", "constraints")

# A closing tag means block *content* is embedded; mentioning a tag by name (as CORE_RULES
# does with <fact_ledger>) is allowed.
_CLOSING_TAG = re.compile(r"<\s*/\s*([a-z_*]+)\s*>", re.IGNORECASE)


class PromptAssemblyError(ValueError):
    """The prompt would break the §1.3 order or the §3.3 conventions."""


@dataclass(frozen=True, slots=True)
class PromptParts:
    role: str
    agent_rules: str
    blocks: Mapping[str, str]  # block name -> rendered block text (from prompts.blocks)
    task: str
    output_schema: Mapping[str, object]


def _system_text(role: str, agent_rules: str) -> str:
    system = f"{role.strip()}\n\n{CORE_RULES_V1}\n\n{agent_rules.strip()}".rstrip()
    for match in _CLOSING_TAG.finditer(system):
        tag = match.group(1).lower()
        if tag in BRAND_BLOCKS or tag.startswith("untrusted_"):
            raise PromptAssemblyError(
                f"system message must not contain the <{tag}> block (doc 12 §3.3)"
            )
    return system


def _ordered(blocks: Mapping[str, str]) -> Sequence[str]:
    unknown = sorted(set(blocks) - BRAND_BLOCKS)
    if unknown:
        raise PromptAssemblyError(f"unknown prompt blocks: {', '.join(unknown)}")
    static = [name for name in STATIC_ORDER if name in blocks]
    dynamic = sorted(n for n in blocks if n not in STATIC_ORDER and n != "user_request")
    # The user request (rank 3) sits directly above the task, after all package context.
    request = ["user_request"] if "user_request" in blocks else []
    return [blocks[name].strip() for name in (*static, *dynamic, *request)]


def assemble(parts: PromptParts) -> list[ChatMessage]:
    """Build [system, user] messages in the fixed order; the output spec is always last."""
    system = _system_text(parts.role, parts.agent_rules)
    schema = json.dumps(parts.output_schema, ensure_ascii=False, sort_keys=True, indent=1)
    sections = [
        *_ordered(parts.blocks),
        f"<task>\n{parts.task.strip()}\n</task>",
        f"<output_schema>\n{schema}\n</output_schema>",
        FINAL_REMINDER,
    ]
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content="\n\n".join(sections)),
    ]
