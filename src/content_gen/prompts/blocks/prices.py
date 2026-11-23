"""Render the brief's ordered prices for C3 and C6."""

import json
import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

from content_gen.prompts.blocks.core import Context, strings
from content_gen.prompts.untrusted import wrap_untrusted

if TYPE_CHECKING:
    from content_gen.agents.c4_checks import BriefPrice


class WithheldPriceItemError(ValueError):
    """A brief price item contains a withheld statement or identifier."""


def _canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def render_prices(prices: Sequence["BriefPrice"], ctx: Context) -> str:
    if not prices:
        return "No prices were supplied for this post."
    # A legacy snapshot can still contain private facts. Reject the whole brief
    # so a hidden item cannot reach either model or acquire a new price index.
    statements = {_canonical(str(fact["statement"])).rstrip(".!?") for fact in ctx.withheld}
    identifiers = {
        _canonical(value)
        for fact in ctx.withheld
        for value in (str(fact["fact_id"]), *strings(fact.get("evidence_ids")))
        if value
    }
    for price in prices:
        item = _canonical(price.item)
        if any(statement and statement in item for statement in statements) or any(
            re.search(rf"(?<![\w-]){re.escape(identifier)}(?![\w-])", item)
            for identifier in identifiers
        ):
            raise WithheldPriceItemError("A brief price item contains withheld information")
    return "\n".join(
        f"{index} | {format(price.amount, 'f')} {price.currency} | "
        + wrap_untrusted("note", json.dumps(price.item, ensure_ascii=False))
        for index, price in enumerate(prices)
    )
