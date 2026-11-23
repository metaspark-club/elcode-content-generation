"""Render the brief's ordered prices for C3 and C6."""

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

from content_gen.prompts.untrusted import wrap_untrusted

if TYPE_CHECKING:
    from content_gen.agents.c4_checks import BriefPrice


def render_prices(prices: Sequence["BriefPrice"]) -> str:
    if not prices:
        return "No prices were supplied for this post."
    return "\n".join(
        f"{index} | {format(price.amount, 'f')} {price.currency} | "
        + wrap_untrusted("note", json.dumps(price.item, ensure_ascii=False))
        for index, price in enumerate(prices)
    )
