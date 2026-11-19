"""Dynamic, pre-retrieved context blocks; retrieval is owned by the caller."""

from __future__ import annotations

from .core import BlockLine, Context, Rendered, RenderInput, records, source_text


def fact_ledger(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
    for fact in ctx.facts:
        display = ctx.reference(str(fact["fact_id"]))
        line = f"{display} [{fact['type']}] {fact['statement']} ({source_text(fact['source'])})"
        if fact.get("public_use") == "conditional":
            condition = fact.get("condition")
            if not isinstance(condition, str) or not condition.strip():
                raise ValueError(
                    f"Conditional fact {fact['fact_id']} requires a public-use condition"
                )
            line += f"; public use only when: {condition}"
        if fact.get("type") == "claim_of_belief":
            line += "; messaging/belief only, not a measurable fact"
        lines.append(line)
    withheld_ids = {str(fact["fact_id"]) for fact in ctx.withheld}
    excluded = [
        ctx.reference(str(fact["fact_id"]))
        for fact in records(ctx.get("fact_ledger"))
        if fact["fact_id"] in withheld_ids
    ]
    if excluded:
        lines.append(f"({', '.join(excluded)} excluded: public_use=no / not confirmed)")
    return ctx.finish("fact_ledger", lines)


def learned_rules(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines: list[BlockLine] = []
    for index, rule in enumerate(records(ctx.get("learned_rules"))[:8], 1):
        if rule.get("status", "active") != "active":
            continue
        display = ctx.reference(str(rule.get("rule_id", rule.get("id", index))))
        path = f"learned_rules[{index - 1}]"
        lines.append(
            ctx.annotate(
                f"{display} (evidence {ctx.show(path + '.evidence_count')}, "
                f"confidence {ctx.show(path + '.confidence')}): {ctx.show(path + '.text')}",
                path,
            )
        )
    return ctx.finish(
        "learned_rules",
        (lines or ["none (release 1)"]) + ["Lower priority than the brand package."],
    )


def exemplars(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines: list[BlockLine] = []
    counts = {"+": 0, "-": 0}
    for index, item in enumerate(records(ctx.get("exemplars"))):
        polarity = str(item["polarity"])
        if item.get("platform") != inp.selection.platform or counts[polarity] >= (
            3 if polarity == "+" else 1
        ):
            continue
        path = f"exemplars[{index}]"
        payload = "\n".join(
            [
                ctx.annotate("Caption: " + ctx.show(path + ".caption"), path + ".caption").render(),
                ctx.annotate("Reason: " + ctx.show(path + ".reason"), path + ".reason").render(),
            ]
        )
        wrapped = ctx.untrusted(
            "document", payload, attrs={"id": str(item["post_id"]), "polarity": polarity}
        )
        if wrapped.text:
            counts[polarity] += 1
            lines.append(wrapped)
    return ctx.finish("exemplars", lines)


def recent_posts(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    posts = list(enumerate(records(ctx.get("recent_posts"))))
    posts.sort(key=lambda pair: (str(pair[1]["date"]), str(pair[1]["post_id"])), reverse=True)
    lines: list[BlockLine] = []
    for index, item in posts[:10]:
        path = f"recent_posts[{index}]"
        payload = ctx.untrusted(
            "document",
            "First line: " + ctx.show(path + ".first_line"),
            path + ".first_line",
            attrs={"id": str(item["post_id"])},
        )
        if not payload.text:
            continue
        lines.append(
            ctx.annotate(
                f"{item['post_id']} ({ctx.show(path + '.date')}, "
                f"{ctx.show(path + '.pillar_id')}, {ctx.show(path + '.hook_style')} hook)",
                path + ".date",
                path + ".pillar_id",
                path + ".hook_style",
            )
        )
        lines.append(payload)
    return ctx.finish("recent_posts", lines)


def evidence(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines: list[BlockLine] = []
    for index, item in enumerate(records(ctx.get("retrieval_candidates.passages"))):
        if not ctx.passage_allowed(item):
            continue
        path = f"retrieval_candidates.passages[{index}]"
        lines.append(
            ctx.untrusted(
                "evidence",
                f"Source: {source_text(item['source'])}\nPassage: {ctx.show(path + '.text')}",
                path,
                attrs={"id": str(item["passage_id"])},
            )
        )
        if len(lines) == 5:
            break
    return ctx.finish("evidence", lines)


def assets(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines: list[BlockLine] = []
    for kind in ("photos", "logos"):
        for index, item in enumerate(records(ctx.get("retrieval_candidates." + kind))):
            path = f"retrieval_candidates.{kind}[{index}]"
            details = [ctx.show(path + ".kind")]
            if item.get("mood"):
                details.append(ctx.show(path + ".mood"))
            if item.get("flags"):
                details.append("flags " + ctx.show(path + ".flags"))
            details.append(
                "consent recorded" if item.get("people_consent") == "yes" else "no people"
            )
            lines.append(
                ctx.untrusted(
                    "document",
                    f"{'; '.join(details)}: {ctx.show(path + '.description')}",
                    path,
                    attrs={"id": str(item["asset_id"])},
                )
            )
    return ctx.finish("assets", lines)


def user_request(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    return ctx.finish(
        "user_request",
        [
            "Priority: rank 3; subject to core rules and hard constraints.",
            ctx.untrusted("note", "Request: " + inp.selection.brief),
        ],
    )
