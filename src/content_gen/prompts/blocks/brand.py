"""Brand package blocks, rendered from doc 13 field keys."""

from __future__ import annotations

from .core import (
    BlockLine,
    Context,
    Rendered,
    RenderInput,
    dial_words,
    mapping,
    records,
    selected,
    strings,
)
from .visual import format_size


def brand_profile(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    display = ctx.show("p.name.display")
    variants = records(ctx.get("p.name.variants"))
    banned = [
        f'"{ctx.show(f"p.name.variants[{index}].spelling")}"'
        for index, variant in enumerate(variants)
        if variant.get("allowed") is False
    ]
    allowed = [
        ctx.show(f"p.name.variants[{index}].spelling")
        for index, variant in enumerate(variants)
        if variant.get("allowed") is True
    ]
    spelling = f'write "{display}"'
    if banned:
        spelling += "; never " + " or ".join(banned) + " in running text"
    if allowed:
        spelling += "; also allowed: " + ", ".join(allowed)
    offers = []
    for index, offer in enumerate(records(ctx.get("p.offer.items"))):
        path = f"p.offer.items[{index}]"
        ids = strings(offer.get("fact_ids"))
        if not ctx.supports(ids):
            continue
        offers.append(
            f"{ctx.show(path + '.name')} = {ctx.show(path + '.description')} "
            f"{ctx.cite(ids)} ({ctx.show(path + '.status')})".strip()
        )
    glossary = []
    for index, _ in enumerate(records(ctx.get("p.name.glossary"))):
        path = f"p.name.glossary[{index}]"
        entry = f"{ctx.show(path + '.name')} = {ctx.show(path + '.definition')}"
        if ctx.get(path + ".write_as") is not None:
            entry += f' (write exactly as "{ctx.show(path + ".write_as")}")'
        glossary.append(entry)
    channels = [
        ctx.show(f"p.channels[{index}].platform")
        for index, _ in enumerate(records(ctx.get("p.channels")))
    ]
    values = []
    for index, value in enumerate(records(ctx.get("p.values"))):
        path = f"p.values[{index}]"
        detail = ctx.show(path + ".meaning")
        if value.get("proof"):
            detail += "; demonstrated by " + ctx.show(path + ".proof")
        values.append(f"{ctx.show(path + '.name')} ({detail})")
    return ctx.finish(
        "brand_profile",
        [
            ctx.annotate(f"Brand: {display} ({spelling}).", "p.name.display", "p.name.variants"),
            ctx.line("What it is", "p.offer.oneliner"),
            ctx.annotate("Offerings: " + ("; ".join(offers) or "none supplied"), "p.offer.items"),
            ctx.annotate(
                "Glossary: " + ("; ".join(glossary) or "none supplied"), "p.name.glossary"
            ),
            ctx.annotate("Channels: " + (", ".join(channels) or "none supplied"), "p.channels"),
            ctx.line("Geography", "p.geo"),
            ctx.line("Languages", "p.languages"),
            ctx.line("Purpose", "p.purpose"),
            ctx.annotate("Values: " + ("; ".join(values) or "none supplied"), "p.values"),
        ],
    )


def audience(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    segments = records(ctx.get("s3.segments"))
    lines: list[BlockLine] = []
    others: list[BlockLine] = []
    chosen = "none"
    for index, segment in enumerate(segments):
        path = f"s3.segments[{index}]"
        alias = chr(ord("A") + index)
        ctx.aliases[alias] = str(segment["id"])
        if segment["id"] != inp.selection.segment_id:
            others.append(
                ctx.annotate(
                    f"{alias} {ctx.show(path + '.name')} ({ctx.show(path + '.desired_action')})",
                    path + ".name",
                    path + ".desired_action",
                )
            )
            continue
        chosen = alias
        priority = f" (priority {ctx.show(path + '.priority')})" if "priority" in segment else ""
        lines.append(
            ctx.annotate(
                f"Segment {alias}, {ctx.show(path + '.name')}{priority}.",
                path + ".name",
                path + ".priority",
            )
        )
        for key, label in (
            ("description", "Description"),
            ("needs", "Needs"),
            ("pains", "Pains"),
            ("motivations", "Motivations"),
            ("objections", "Objections"),
        ):
            if segment.get(key):
                lines.append(ctx.line(label, path + "." + key))
        phrases = records(mapping(segment.get("voc")).get("phrases"))[:6]
        if phrases:
            lines.append(
                ctx.annotate(
                    "VoC phrases: "
                    + "; ".join(
                        f"{ctx.show(f'{path}.voc.phrases[{n}].text')} "
                        f"({ctx.show(f'{path}.voc.phrases[{n}].evidence_id')})"
                        for n, _ in enumerate(phrases)
                    ),
                    path + ".voc.phrases",
                )
            )
        if segment.get("desired_action"):
            lines.append(ctx.line("Desired action", path + ".desired_action"))
        for key, label in (
            ("functional", "Functional job"),
            ("emotional", "Emotional job"),
            ("social", "Social job"),
        ):
            if mapping(segment.get("jobs")).get(key):
                lines.append(ctx.line(label, path + ".jobs." + key))
        excluded = {
            "id",
            "name",
            "priority",
            "description",
            "needs",
            "pains",
            "motivations",
            "objections",
            "voc",
            "desired_action",
            "jobs",
        }
        lines.extend(
            ctx.line(key.replace("_", " ").capitalize(), path + "." + key)
            for key in sorted(segment)
            if key not in excluded and segment[key]
        )
    if others:
        lines.append("Others:")
        lines.extend(others)
    return ctx.finish("audience", lines, selected=chosen)


def positioning(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = ctx.lines(
        [
            ("Value proposition", "s4.value_prop"),
            ("Positioning", "s4.positioning.statement"),
            ("Category", "s4.positioning.category"),
            ("Differentiators", "s4.differentiators"),
            ("Promise", "s4.promise"),
        ]
    )
    for index, item in enumerate(records(ctx.get("s4.rtb"))):
        citation = ctx.cite([str(item["fact_id"])])
        if citation:
            lines.append(
                ctx.annotate(
                    f"Reason to believe: {ctx.show(f's4.rtb[{index}].statement')} {citation}",
                    f"s4.rtb[{index}]",
                )
            )
    for key, text_key in (
        ("s4.key_messages", "message"),
        ("s4.ctas", "wording"),
    ):
        for index, item in enumerate(records(ctx.get(key)), 1):
            path = f"{key}[{index - 1}]"
            if not ctx.supports(strings(item.get("linked_proof"))):
                continue
            display = ctx.reference(str(item.get("id", index)))
            line = f"{display} {ctx.show(path + '.' + text_key)}"
            if "supporting_sentence" in item:
                line += " " + ctx.show(path + ".supporting_sentence")
            if "linked_proof" in item:
                citation = ctx.cite(strings(item["linked_proof"]))
                if citation:
                    line += " " + citation
            metadata = []
            if item.get("priority"):
                metadata.append(ctx.show(path + ".priority"))
            if item.get("destination"):
                metadata.append("via " + ctx.show(path + ".destination"))
            if item.get("audience"):
                metadata.append("for " + ctx.show(path + ".audience"))
            if metadata:
                line += " (" + "; ".join(metadata) + ")"
            lines.append(ctx.annotate(line, path))
    return ctx.finish("positioning", lines)


_DIALS = (
    ("humor", "humour", "serious", "funny"),
    ("formality", "formality", "formal", "casual"),
    ("respect", "respect", "irreverent", "respectful"),
    ("enthusiasm", "enthusiasm", "matter-of-fact", "enthusiastic"),
)
_EXTRA_DIALS = (
    ("simplicity", "simplicity", "technical", "simple"),
    ("directness", "directness", "poetic", "direct"),
    ("boldness", "boldness", "gentle", "bold"),
    ("warmth", "warmth", "reserved", "warm"),
)


def voice(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = ctx.lines(
        [
            ("Personality", "s5.voice.summary"),
            ("Archetype", "s5.voice.archetype"),
        ]
    )
    traits = []
    for index, trait in enumerate(records(ctx.get("s5.voice.traits"))):
        path = f"s5.voice.traits[{index}]"
        detail = ctx.show(path + ".meaning")
        if trait.get("sounds_like"):
            detail += "; sounds like " + ctx.show(path + ".sounds_like")
        if trait.get("never_like"):
            detail += "; never " + ctx.show(path + ".never_like")
        traits.append(f"{ctx.show(path + '.trait')} ({detail})")
    if traits:
        lines.append(ctx.annotate("Traits: " + "; ".join(traits), "s5.voice.traits"))
    for key, dials in (("s5.tone.dials", _DIALS), ("s5.tone.extra_dials", _EXTRA_DIALS)):
        tones = []
        for field, label, left, right in dials:
            value = mapping(ctx.get(key)).get(field)
            if isinstance(value, int) and not isinstance(value, bool):
                tones.append(
                    ctx.mark(
                        f"{dial_words(value, left, right)} [{label} {value}]", key + "." + field
                    )
                )
        if tones:
            lines.append(
                ("Tone: " if key == "s5.tone.dials" else "Extra tone: ") + "; ".join(tones)
            )
    if ctx.get("s5.pov"):
        lines.append(
            ctx.annotate(
                f'Point of view: "{ctx.show("s5.pov.speaker")}"; '
                f'address the reader as "{ctx.show("s5.pov.reader")}".',
                "s5.pov",
            )
        )
    lines.extend(
        ctx.lines(
            [
                ("Principles", "s5.vocab.jargon_policy"),
                ("Signature phrases (use at most one per post)", "s5.vocab.signature"),
                ("Preferred vocabulary", "s5.vocab.preferred"),
            ]
        )
    )
    banned = ctx.get("s5.vocab.banned")
    lines.append(
        ctx.annotate(
            "HARD: banned words/clichés: "
            + (ctx.show("s5.vocab.banned") if banned else "none supplied (use core rules)."),
            "s5.vocab.banned",
        )
    )
    lines.extend(
        ctx.lines(
            [
                ("Sentence length", "s5.style.sentence_length"),
                ("Structure", "s5.style.structure"),
                ("Punctuation", "s5.style.punctuation"),
                ("Reading level", "s5.style.reading_level"),
                ("English spelling", "s5.language.variety"),
                ("Language rules", "s5.language.rules"),
                ("Humour rules", "s5.humor_rules"),
            ]
        )
    )
    hook_styles: dict[bool, list[str]] = {True: [], False: []}
    for index, hook in enumerate(records(ctx.get("s5.hooks.styles"))):
        path = f"s5.hooks.styles[{index}]"
        hook_styles[hook.get("allowed") is True].append(ctx.show(path + ".style"))
    if any(hook_styles.values()):
        lines.append(
            ctx.annotate(
                "Hook styles: "
                + (", ".join(hook_styles[True]) or "none")
                + "."
                + (" Avoid: " + ", ".join(hook_styles[False]) + "." if hook_styles[False] else ""),
                "s5.hooks.styles",
            )
        )
    for index, _ in enumerate(records(ctx.get("s5.tone.by_context"))):
        path = f"s5.tone.by_context[{index}]"
        lines.append(
            ctx.annotate(
                f"Context {ctx.show(path + '.context')}: {ctx.show(path + '.guidance')}", path
            )
        )
    for index, item in enumerate(records(ctx.get("s5.tone.by_channel"))):
        if item.get("platform") == inp.selection.platform:
            lines.append(
                ctx.annotate(
                    f"Channel {inp.selection.platform}: "
                    f"{ctx.show(f's5.tone.by_channel[{index}].guidance')}",
                    f"s5.tone.by_channel[{index}]",
                )
            )
    lines.extend(channel_lines(ctx))
    return ctx.finish("voice", lines)


def channel_lines(ctx: Context) -> list[BlockLine]:
    platform = ctx.inp.selection.platform
    lines: list[BlockLine] = []
    for index, item in enumerate(records(ctx.get("s5.length.per_channel"))):
        if item.get("platform") == platform:
            path = f"s5.length.per_channel[{index}]"
            minimum = ctx.show(path + ".min_chars") if "min_chars" in item else "0"
            lines.append(
                ctx.annotate(
                    f"Length {platform}: {minimum}\N{EN DASH}"
                    f"{ctx.show(path + '.max_chars')} characters",
                    path,
                )
            )
    hashtags = mapping(ctx.get("s5.hashtags"))
    if hashtags:
        minimum = ctx.show("s5.hashtags.min") if "min" in hashtags else "0"
        line = f"Hashtags: {minimum}\N{EN DASH}{ctx.show('s5.hashtags.max')}."
        if hashtags.get("branded"):
            line += " Use " + ctx.show("s5.hashtags.branded") + "."
        if hashtags.get("placement"):
            line += " " + ctx.show("s5.hashtags.placement") + "."
        lines.append(ctx.annotate(line, "s5.hashtags"))
    emoji = mapping(ctx.get("s5.style.emoji"))
    if emoji:
        if emoji.get("max_per_post") == 0:
            lines.append(ctx.annotate("Emoji: none", "s5.style.emoji"))
        else:
            lines.append(
                ctx.annotate(
                    f"Emoji: up to {ctx.show('s5.style.emoji.max_per_post')} per post"
                    + (
                        "; use " + ctx.show("s5.style.emoji.allowed")
                        if emoji.get("allowed")
                        else ""
                    ),
                    "s5.style.emoji",
                )
            )
    return lines


def pillar(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    path, item = selected(ctx, "s7.pillars", inp.selection.pillar_id)
    lines: list[BlockLine] = []
    for index, record in enumerate(records(ctx.get("s7.pillars")), 1):
        ctx.aliases[f"p{index}"] = str(record["id"])
    if item:
        display = next(i for i, real_id in ctx.aliases.items() if real_id == item["id"])
        lines.append(ctx.annotate(f"Pillar {display}: {ctx.show(path + '.name')}", path + ".name"))
        if item.get("ctas"):
            ctas = "; ".join(ctx.reference(real_id) for real_id in strings(item["ctas"]))
            lines.append(ctx.annotate("CTAs: " + ctas, path + ".ctas"))
        lines.extend(
            ctx.line(label, path + "." + field)
            for field, label in (
                ("purpose", "Purpose"),
                ("topics", "Topics"),
                ("hooks", "Hook examples"),
                ("tone_variant", "Tone variant"),
                ("visual_treatment", "Visual treatment"),
                ("audiences", "Audiences"),
                ("formats", "Formats"),
                ("proof_needed", "Proof needed"),
                ("weight", "Mix weight (%)"),
                ("channels", "Channels"),
                ("cadence_type", "Cadence"),
                ("success_metric", "Success metric"),
                ("do_dont", "Do / don't"),
                ("examples", "Examples"),
            )
            if field in item
        )
    else:
        lines.append("none selected")
    others = [
        f"p{index} {ctx.show(f's7.pillars[{index - 1}].name')}"
        for index, record in enumerate(records(ctx.get("s7.pillars")), 1)
        if record.get("id") != inp.selection.pillar_id
    ]
    if others:
        lines.append(ctx.annotate("Others: " + "; ".join(others), "s7.pillars"))
    return ctx.finish("pillar", lines)


def campaign(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    path, item = selected(ctx, "s7.campaigns", inp.selection.campaign_id)
    if not item:
        return ctx.finish("campaign", ["none selected"])
    lines: list[BlockLine] = []
    for key in sorted(item):
        if key == "id":
            continue
        if key == "offer":
            citation = ctx.cite([str(item[key])])
            if citation:
                lines.append("Offer: " + citation)
        elif key in ("cta", "key_message"):
            lines.append(
                ctx.annotate(
                    key.replace("_", " ").capitalize() + ": " + ctx.reference(str(item[key])),
                    path + "." + key,
                )
            )
        else:
            lines.append(ctx.line(key.replace("_", " ").capitalize(), path + "." + key))
    return ctx.finish("campaign", lines, selected=str(item["id"]))


def constraints(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines: list[BlockLine] = []
    for label, path in (
        ("Never claim", "p.constraints.legal.forbidden_claims"),
        ("Always include", "p.constraints.legal.disclaimers"),
        ("Handle with care", "p.constraints.sensitive"),
        ("Follow competitor policy", "p.constraints.competitor_policy"),
        ("Respect people privacy", "p.constraints.people_privacy"),
        ("Never state", "s5.claims.forbidden"),
        ("Avoid topics", "s5.topics.avoid"),
        ("Follow competitive framing", "s4.competitive_framing"),
        ("Follow pricing policy", "s4.pricing_policy"),
    ):
        if ctx.get(path):
            lines.append(ctx.line(label, path))
    return ctx.finish(
        "constraints", lines or ["No hard constraints supplied; make no claims beyond the ledger."]
    )


def channel_spec(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines: list[BlockLine] = []
    for index, item in enumerate(records(ctx.get("p.channels"))):
        if item.get("platform") == inp.selection.platform:
            path = f"p.channels[{index}]"
            account = ctx.show(path + ".platform")
            if item.get("handle"):
                account += " " + ctx.show(path + ".handle")
            if item.get("url"):
                account += " (" + ctx.show(path + ".url") + ")"
            account += " in " + ctx.show(path + ".language")
            if item.get("goal"):
                account += "; aim to " + ctx.show(path + ".goal")
            if item.get("frequency"):
                account += "; " + ctx.show(path + ".frequency")
            lines.append(ctx.annotate("Account: " + account, path))
    for index, item in enumerate(records(ctx.get("s6.formats"))):
        if item.get("platform") == inp.selection.platform:
            lines.append(
                ctx.annotate(
                    "Format: " + format_size(ctx, f"s6.formats[{index}]"), f"s6.formats[{index}]"
                )
            )
    lines.extend(channel_lines(ctx))
    return ctx.finish("channel_spec", lines, platform=inp.selection.platform)
