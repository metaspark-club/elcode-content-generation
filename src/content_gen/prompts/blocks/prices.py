"""Render the brief's ordered prices for C3 and C6."""

import json
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

from content_gen.prompts.blocks.core import Context, strings
from content_gen.prompts.untrusted import wrap_untrusted

if TYPE_CHECKING:
    from content_gen.agents.c4_checks import BriefPrice


def _canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def render_prices(prices: Sequence["BriefPrice"], ctx: Context) -> str:
    if not prices:
        return "No prices were supplied for this post."
    # A legacy snapshot can still contain private facts. Reject the whole brief
    # so a hidden item cannot reach either model or acquire a new price index.
    private = {
        _canonical(value)
        for fact in ctx.withheld
        for value in (
            str(fact["statement"]),
            str(fact["fact_id"]),
            *strings(fact.get("evidence_ids")),
        )
        if value
    }
    for price in prices:
        item = _canonical(price.item)
        if ctx.blocked_text(item) or any(value in item for value in private):
            raise ValueError("A brief price item contains withheld information")
    return "\n".join(
        f"{index} | {format(price.amount, 'f')} {price.currency} | "
        + wrap_untrusted("note", json.dumps(price.item, ensure_ascii=False))
        for index, price in enumerate(prices)
    )
