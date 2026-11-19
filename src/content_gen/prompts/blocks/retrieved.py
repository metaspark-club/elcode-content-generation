"""Dynamic, pre-retrieved context blocks; retrieval is owned by the caller."""

from __future__ import annotations

from .core import (
    Context,
    Rendered,
    RenderInput,
    _untrusted,
    eligible,
    records,
    source_text,
    strings,
)


def fact_ledger(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    chosen = inp.selection.fact_ids
    lines = []
    excluded = []
    for fact in records(ctx.get("fact_ledger")):
        real_id = str(fact["fact_id"])
        display = ctx.fact_ids[real_id]
        if not eligible(fact):
            # Deliberately no statement, type or source from private facts.
            excluded.append(display)
            continue
        always_on = fact.get("always_on") is True or any(
            key.startswith("p.constraints.legal") for key in strings(fact.get("linked_fields"))
        )
        if chosen is not None and real_id not in chosen and not always_on:
            continue
        ctx.aliases[display] = real_id
        line = f"{display} [{fact['type']}] {fact['statement']} ({source_text(fact['source'])})"
        if fact.get("public_use") == "conditional":
            condition = fact.get("condition")
            if not isinstance(condition, str) or not condition.strip():
                raise ValueError(f"Conditional fact {real_id} requires a public-use condition")
            line += f"; public use only when: {condition}"
        if fact.get("type") == "claim_of_belief":
            line += "; messaging/belief only, not a measurable fact"
        lines.append(line)
    if excluded:
        lines.append(f"({', '.join(excluded)} excluded: public_use=no / not confirmed)")
    return ctx.finish("fact_ledger", lines)


def learned_rules(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
    for index, rule in enumerate(records(ctx.get("learned_rules"))[:8], 1):
        if rule.get("status", "active") != "active":
            continue
        display = f"L-{index}"
        ctx.aliases[display] = str(rule.get("rule_id", rule.get("id", index)))
        path = f"learned_rules[{index - 1}]"
        lines.append(
            f"{display} (evidence {ctx.show(path + '.evidence_count')}, "
            f"confidence {ctx.show(path + '.confidence')}): {ctx.show(path + '.text')}"
        )
    return ctx.finish(
        "learned_rules",
        (lines or ["none (release 1)"]) + ["Lower priority than the brand package."],
    )


def exemplars(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
    counts = {"+": 0, "-": 0}
    for index, item in enumerate(records(ctx.get("exemplars"))):
        polarity = str(item["polarity"])
        if item.get("platform") != inp.selection.platform or counts[polarity] >= (
            3 if polarity == "+" else 1
        ):
            continue
        counts[polarity] += 1
        path = f"exemplars[{index}]"
        lines.append(f"{item['post_id']} ({polarity}): {ctx.show(path + '.caption')}")
        lines.append(ctx.line("Reason", path + ".reason"))
    return ctx.finish("exemplars", lines)


def recent_posts(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    posts = list(enumerate(records(ctx.get("recent_posts"))))
    # Stable tie-break when dates match; snapshot list order need not be chronological.
    posts.sort(key=lambda pair: (str(pair[1]["date"]), str(pair[1]["post_id"])), reverse=True)
    lines = []
    for index, item in posts[:10]:
        path = f"recent_posts[{index}]"
        lines.append(
            f"{item['post_id']} ({ctx.show(path + '.date')}, "
            f"{ctx.show(path + '.pillar_id')}, {ctx.show(path + '.hook_style')} hook): "
            f"{ctx.show(path + '.first_line')}"
        )
    return ctx.finish("recent_posts", lines)


def evidence(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
    for index, item in enumerate(records(ctx.get("retrieval_candidates.passages"))[:5]):
        path = f"retrieval_candidates.passages[{index}]"
        lines.append(
            f"{item['passage_id']} ({source_text(item['source'])}): {ctx.show(path + '.text')}"
        )
    return ctx.finish("evidence", [_untrusted("evidence", "\n".join(lines) or "none supplied")])


def assets(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
    for kind in ("photos", "logos"):
        for index, item in enumerate(records(ctx.get("retrieval_candidates." + kind))):
            path = f"retrieval_candidates.{kind}[{index}]"
            details = [ctx.show(path + ".kind")]
            if item.get("mood"):
                details.append(ctx.show(path + ".mood"))
            if item.get("flags"):
                details.append("flags " + ctx.show(path + ".flags"))
            consent = "consent recorded" if item.get("people_consent") == "yes" else "no people"
            details.append(ctx.mark(consent, path + ".people_consent"))
            lines.append(
                f"{item['asset_id']} ({'; '.join(details)}): {ctx.show(path + '.description')}"
            )
    return ctx.finish("assets", lines)


def user_request(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    return ctx.finish(
        "user_request",
        [
            "Priority: rank 3; subject to core rules and hard constraints.",
            "Request: " + inp.selection.brief,
        ],
    )
