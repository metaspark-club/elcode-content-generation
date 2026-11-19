"""Dynamic, pre-retrieved context blocks; retrieval is owned by the caller."""

from __future__ import annotations

from dataclasses import replace
from html import unescape
from typing import Literal, Unpack

from content_gen.prompts.untrusted import neutralize

from .core import (
    BlockLine,
    CandidateRow,
    Context,
    Line,
    Rendered,
    RenderInput,
    RenderOptions,
    mapping,
    records,
    source_text,
    strings,
)


def fact_ledger(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """selected keeps selected public facts and always-on facts, without exclusion notes."""
    selected_only = options.get("variant") == "selected" or options.get(
        "selected_facts_only", False
    )
    ctx = Context(inp, {**options, "selected_facts_only": selected_only})
    candidates = mapping(inp.snapshot.get("retrieval_candidates"))
    retrieved = {str(f["fact_id"]) for f in records(candidates.get("facts"))}
    lines: list[BlockLine] = [
        Line(
            text,
            option_alias=ctx.reference(key),
            candidates=(CandidateRow(ctx.fact_ids[key], key, "fact", key in retrieved),),
        )
        for key, text in ctx.ledger_rows.items()
    ]
    excluded: list[str] = []
    if not selected_only:
        withheld_ids = {str(fact["fact_id"]) for fact in ctx.withheld}
        excluded = [display for real_id, display in ctx.fact_ids.items() if real_id in withheld_ids]
        if excluded:
            lines.append(
                Line(
                    f"({', '.join(excluded)} excluded: public_use=no / not confirmed)",
                    candidates=tuple(
                        CandidateRow(alias, ctx.fact_ids_by_display[alias], "fact", False)
                        for alias in excluded
                    ),
                )
            )
    removable = ctx.removable_fact_ids
    return ctx.finish(
        "fact_ledger",
        lines,
        removable=len(removable),
        removable_fact_ids=removable,
        ledger_exclusions=frozenset(excluded),
    )


def learned_rules(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """caption/visual keep active rules for that domain, plus rules with no domain (legacy data).

    max_learned drops the lowest confidence first; ties prefer snapshot order.
    """
    ctx = Context(inp, options)
    variant = options.get("variant")
    rules = list(enumerate(records(ctx.get("learned_rules")), 1))
    if variant is None and "max_learned" not in options:
        rules = rules[:8]
    rules = [
        (i, rule)
        for i, rule in rules
        if rule.get("status", "active") == "active"
        and (variant is None or rule.get("domain") in (None, variant))
    ]
    limit = min(8, options.get("max_learned", 8))
    if len(rules) > limit:
        best = sorted(rules, key=lambda pair: -confidence(pair[1].get("confidence")))[:limit]
        rules = sorted(best, key=lambda pair: pair[0])
    lines: list[BlockLine] = []
    for index, rule in rules:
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
        removable=len(lines),
    )


def confidence(value: object) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def anchor_lines(ctx: Context) -> list[BlockLine]:
    lines: list[BlockLine] = []
    for key, label, limit in (("golden", "Golden", 2), ("off_brand", "Off-brand", 1)):
        root = f"voice_anchors.{key}"
        for index, item in enumerate(records(ctx.get(root))[:limit]):
            path = f"{root}[{index}]"
            line = ctx.untrusted(
                "document",
                f"{label}: {ctx.show(path + '.text')}\nReason: {ctx.show(path + '.reason')}",
                path,
                attrs={"id": str(item["sample_id"])},
            )
            if line.text:
                lines.append(line)
    return lines


def exemplars(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """anchors uses the preselected voice anchors (two golden, one off-brand).

    visual keeps the approved/rejected examples' visual descriptions, never caption or reason.
    The snapshot can supply a description on the exemplar or on a matching recent post.
    """
    ctx = Context(inp, options)
    variant = options.get("variant")
    limit = options.get("max_exemplars", 4)
    if variant == "anchors":
        anchors = anchor_lines(ctx)[:limit]
        return ctx.finish("exemplars", anchors, removable=len(anchors))
    recent_visuals = (
        {
            item["post_id"]: f"recent_posts[{index}].visual_description"
            for index, item in enumerate(records(ctx.get("recent_posts")))
            if item.get("visual_description")
        }
        if variant == "visual"
        else {}
    )
    lines: list[BlockLine] = []
    counts = {"+": 0, "-": 0}
    for index, item in enumerate(records(ctx.get("exemplars"))):
        if len(lines) >= limit:
            break
        polarity = str(item["polarity"])
        if item.get("platform") != inp.selection.platform or counts[polarity] >= (
            3 if polarity == "+" else 1
        ):
            continue
        path = f"exemplars[{index}]"
        if variant == "visual":
            visual_path = (
                path + ".visual_description"
                if item.get("visual_description")
                else recent_visuals.get(item["post_id"])
            )
            if visual_path is None:
                continue
            payload = ctx.annotate("Visual: " + ctx.show(visual_path), visual_path).render()
        else:
            payload = "\n".join(
                [
                    ctx.annotate(
                        "Caption: " + ctx.show(path + ".caption"), path + ".caption"
                    ).render(),
                    ctx.annotate(
                        "Reason: " + ctx.show(path + ".reason"), path + ".reason"
                    ).render(),
                ]
            )
        wrapped = ctx.untrusted(
            "document", payload, attrs={"id": str(item["post_id"]), "polarity": polarity}
        )
        if wrapped.text:
            counts[polarity] += 1
            lines.append(wrapped)
    return ctx.finish("exemplars", lines, removable=len(lines))


def recent_posts(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """Of the latest ten posts, visual keeps descriptions and openings keeps first lines only."""
    ctx = Context(inp, options)
    variant = options.get("variant")
    posts = list(enumerate(records(ctx.get("recent_posts"))))
    posts.sort(key=lambda pair: (str(pair[1]["date"]), str(pair[1]["post_id"])), reverse=True)
    lines: list[BlockLine] = []
    kept = 0
    for index, item in posts[:10]:
        if kept >= options.get("max_recent", 10):
            break
        path = f"recent_posts[{index}]"
        key, label = (
            ("visual_description", "Visual")
            if variant == "visual"
            else ("first_line", "First line")
        )
        if variant == "visual" and not item.get(key):
            continue
        payload = ctx.untrusted(
            "document",
            f"{label}: {ctx.show(path + '.' + key)}",
            path + "." + key,
            attrs={"id": str(item["post_id"])},
        )
        if not payload.text:
            continue
        kept += 1
        if variant in ("visual", "openings"):
            lines.append(payload)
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
    return ctx.finish("recent_posts", lines, removable=kept)


def _candidate_line(
    ctx: Context,
    kind: Literal["passage", "asset"],
    real_id: str,
    text: str,
    path: str,
    *,
    selectable: bool,
) -> Line:
    # Bind the logical (pre-XML-escaping) attribute to this record, even when
    # stripping controls changes the id. Never infer its identity from the payload.
    display = unescape(neutralize(real_id))
    line = ctx.untrusted(
        "evidence" if kind == "passage" else "document", text, path, attrs={"id": display}
    )
    return replace(line, candidates=(CandidateRow(display, real_id, kind, selectable),))


def evidence(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """selected keeps only explicitly selected eligible passage IDs; absent selection is empty."""
    ctx = Context(inp, options)
    selected_ids = frozenset(inp.selection.passage_ids or ())
    selected_only = options.get("variant") == "selected"
    lines: list[BlockLine] = []
    for index, item in enumerate(records(ctx.get("retrieval_candidates.passages"))):
        if (selected_only and item["passage_id"] not in selected_ids) or not ctx.passage_allowed(
            item
        ):
            continue
        path = f"retrieval_candidates.passages[{index}]"
        line = _candidate_line(
            ctx,
            "passage",
            str(item["passage_id"]),
            f"Source: {source_text(item['source'])}\nPassage: {ctx.show(path + '.text')}",
            path,
            selectable=True,
        )
        if not line.text:
            continue
        lines.append(line)
        if len(lines) == 5:
            break
    return ctx.finish("evidence", lines)


def assets(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """photo or logo keeps just that kind; the full view includes both."""
    ctx = Context(inp, options)
    variant = options.get("variant")
    lines: list[BlockLine] = []
    for kind in ("photo", "logo"):
        if variant is not None and kind != variant:
            continue
        root = f"retrieval_candidates.{kind}s"
        for index, item in enumerate(records(ctx.get(root))):
            path = f"{root}[{index}]"
            details = [ctx.show(path + ".kind")]
            if item.get("mood"):
                details.append(ctx.show(path + ".mood"))
            if item.get("flags"):
                details.append("flags " + ctx.show(path + ".flags"))
            details.append(
                "consent recorded" if item.get("people_consent") == "yes" else "no people"
            )
            flags = strings(item.get("flags"))
            lines.append(
                _candidate_line(
                    ctx,
                    "asset",
                    str(item["asset_id"]),
                    f"{'; '.join(details)}: {ctx.show(path + '.description')}",
                    path,
                    selectable="minors_possible" not in flags
                    and ("consent_needed" not in flags or item.get("people_consent") == "yes"),
                )
            )
    return ctx.finish("assets", lines)


def user_request(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    ctx = Context(inp, options)
    return ctx.finish(
        "user_request",
        [
            "Priority: rank 3; subject to core rules and hard constraints.",
            ctx.untrusted("note", "Request: " + inp.selection.brief),
        ],
    )
