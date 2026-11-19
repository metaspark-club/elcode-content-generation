"""Deterministic, version-pinned prompt block renderers (doc 12 §2.2)."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Unpack

from .brand import (
    audience,
    brand_profile,
    campaign,
    channel_spec,
    constraints,
    pillar,
    positioning,
    voice,
)
from .core import Rendered, Renderer, RenderInput, RenderOptions, Selection
from .missing import missing_context
from .retrieved import (
    assets,
    evidence,
    exemplars,
    fact_ledger,
    learned_rules,
    recent_posts,
    user_request,
)
from .visual import visual_identity

__all__ = ["RENDERERS", "RenderInput", "Rendered", "Renderer", "Selection", "render"]

RENDERERS: Mapping[str, Renderer] = MappingProxyType(
    {
        "brand_profile@1.0.0": brand_profile,
        "audience@1.0.0": audience,
        "positioning@1.0.0": positioning,
        "voice@1.0.0": voice,
        "pillar@1.0.0": pillar,
        "campaign@1.0.0": campaign,
        "visual_identity@1.0.0": visual_identity,
        "fact_ledger@1.0.0": fact_ledger,
        "constraints@1.0.0": constraints,
        "channel_spec@1.0.0": channel_spec,
        "learned_rules@1.0.0": learned_rules,
        "exemplars@1.0.0": exemplars,
        "recent_posts@1.0.0": recent_posts,
        "evidence@1.0.0": evidence,
        "assets@1.0.0": assets,
        "missing_context@1.0.0": missing_context,
        "user_request@1.0.0": user_request,
    }
)


def render(block_ref: str, inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """Render exactly the requested version; unknown refs deliberately raise KeyError."""
    return RENDERERS[block_ref](inp, **options)
