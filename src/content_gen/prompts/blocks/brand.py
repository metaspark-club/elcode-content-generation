"""Brand package blocks, rendered from doc 13 field keys."""

from __future__ import annotations

from .core import Context, Rendered, RenderInput, dial_words, mapping, records, selected, strings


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
        if ids and not set(ids) & ctx.public_ids:
            continue
        offers.append(
            f"{ctx.show(path + '.name')} = {ctx.show(path + '.description')} "
            f"{ctx.cite(ids)} (status: {ctx.show(path + '.status')})".strip()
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
    return ctx.finish(
        "brand_profile",
        [
            f"Brand: {display} ({spelling}).",
            ctx.line("What it is", "p.offer.oneliner"),
            "Offerings: " + ("; ".join(offers) or "none supplied"),
            "Glossary: " + ("; ".join(glossary) or "none supplied"),
            "Channels: " + (", ".join(channels) or "none supplied"),
            f"Geography: {ctx.show('p.geo')}. Languages: {ctx.show('p.languages')}.",
            ctx.line("Purpose", "p.purpose"),
            ctx.line("Values", "p.values"),
        ],
    )


def audience(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    segments = records(ctx.get("s3.segments"))
    lines: list[str] = []
    others: list[str] = []
    chosen = "none"
    for index, segment in enumerate(segments):
        path = f"s3.segments[{index}]"
        alias = chr(ord("A") + index)
        ctx.aliases[alias] = str(segment["id"])
        if segment["id"] != inp.selection.segment_id:
            others.append(
                f"{alias} {ctx.show(path + '.name')} ({ctx.show(path + '.desired_action')})"
            )
            continue
        chosen = alias
        priority = f" (priority {ctx.show(path + '.priority')})" if "priority" in segment else ""
        lines.append(f"Segment {alias}, {ctx.show(path + '.name')}{priority}.")
        for key, label in (
            ("description", "Description"),
            ("needs", "Needs"),
            ("pains", "Pains"),
            ("motivations", "Motivations"),
            ("objections", "Objections"),
        ):
            lines.append(ctx.line(label, path + "." + key))
        phrases = records(mapping(segment.get("voc")).get("phrases"))[:6]
        lines.append(
            "VoC phrases: "
            + (
                "; ".join(
                    f"{ctx.show(f'{path}.voc.phrases[{n}].text')} "
                    f"({ctx.show(f'{path}.voc.phrases[{n}].evidence_id')})"
                    for n, _ in enumerate(phrases)
                )
                or "none supplied"
            )
        )
        lines.append(ctx.line("Desired action", path + ".desired_action"))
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
        }
        lines.extend(
            ctx.line(key.replace("_", " ").capitalize(), path + "." + key)
            for key in sorted(segment)
            if key not in excluded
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
            lines.append(f"Reason to believe: {ctx.show(f's4.rtb[{index}].statement')} {citation}")
    for key, prefix, text_key in (
        ("s4.key_messages", "M", "message"),
        ("s4.ctas", "CTA", "wording"),
    ):
        for index, item in enumerate(records(ctx.get(key)), 1):
            path = f"{key}[{index - 1}]"
            display = f"{prefix}{index}"
            ctx.aliases[display] = str(item.get("id", index))
            line = f"{display} {ctx.show(path + '.' + text_key)}"
            if "supporting_sentence" in item:
                line += " " + ctx.show(path + ".supporting_sentence")
            if "linked_proof" in item:
                citation = ctx.cite(strings(item["linked_proof"]))
                if citation:
                    line += " " + citation
            metadata = [
                ctx.line(label, path + "." + field)
                for field, label in (
                    ("priority", "priority"),
                    ("destination", "destination"),
                    ("audience", "audience"),
                )
                if field in item
            ]
            if metadata:
                line += " (" + "; ".join(metadata) + ")"
            lines.append(line)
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
            ("Traits", "s5.voice.traits"),
            ("Archetype", "s5.voice.archetype"),
        ]
    )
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
            f'Point of view: "{ctx.show("s5.pov.speaker")}"; '
            f'address the reader as "{ctx.show("s5.pov.reader")}".'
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
        "HARD: banned words/clichés: "
        + (ctx.show("s5.vocab.banned") if banned else "none supplied (use core rules).")
    )
    lines.extend(
        ctx.lines(
            [
                ("Sentence length", "s5.style.sentence_length"),
                ("Structure", "s5.style.structure"),
                ("Punctuation", "s5.style.punctuation"),
                ("Reading level", "s5.style.reading_level"),
                ("Hook styles", "s5.hooks.styles"),
                ("English spelling", "s5.language.variety"),
                ("Language rules", "s5.language.rules"),
                ("Humour rules", "s5.humor_rules"),
                ("Context shifts", "s5.tone.by_context"),
            ]
        )
    )
    for index, item in enumerate(records(ctx.get("s5.tone.by_channel"))):
        if item.get("platform") == inp.selection.platform:
            lines.append(
                f"Channel {inp.selection.platform}: "
                f"{ctx.show(f's5.tone.by_channel[{index}].guidance')}"
            )
    lines.extend(channel_lines(ctx))
    return ctx.finish("voice", lines)


def channel_lines(ctx: Context) -> list[str]:
    platform = ctx.inp.selection.platform
    lines = []
    for index, item in enumerate(records(ctx.get("s5.length.per_channel"))):
        if item.get("platform") == platform:
            path = f"s5.length.per_channel[{index}]"
            minimum = ctx.show(path + ".min_chars") if "min_chars" in item else "0"
            lines.append(f"Length {platform}: {minimum}-{ctx.show(path + '.max_chars')} characters")
    hashtags = mapping(ctx.get("s5.hashtags"))
    if hashtags:
        minimum = ctx.show("s5.hashtags.min") if "min" in hashtags else "0"
        lines.append(
            f"Hashtags: {minimum}-{ctx.show('s5.hashtags.max')}; "
            f"branded: {ctx.show('s5.hashtags.branded')}; "
            f"placement: {ctx.show('s5.hashtags.placement')}"
        )
    if ctx.get("s5.style.emoji"):
        lines.append(
            f"Emoji: maximum {ctx.show('s5.style.emoji.max_per_post')}; "
            f"allowed: {ctx.show('s5.style.emoji.allowed')}"
        )
    return lines


def pillar(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    path, item = selected(ctx, "s7.pillars", inp.selection.pillar_id)
    lines = []
    for index, record in enumerate(records(ctx.get("s7.pillars")), 1):
        ctx.aliases[f"p{index}"] = str(record["id"])
    if item:
        display = next(i for i, real_id in ctx.aliases.items() if real_id == item["id"])
        lines.append(f"Pillar {display}: {ctx.show(path + '.name')}")
        lines.extend(
            ctx.line(label, path + "." + field)
            for field, label in (
                ("purpose", "Purpose"),
                ("topics", "Topics"),
                ("hooks", "Hook examples"),
                ("ctas", "CTAs"),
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
        lines.append("Others: " + "; ".join(others))
    return ctx.finish("pillar", lines)


def campaign(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    path, item = selected(ctx, "s7.campaigns", inp.selection.campaign_id)
    if not item:
        return ctx.finish("campaign", ["none selected"])
    lines = []
    for key in sorted(item):
        if key == "id":
            continue
        if key == "offer":
            citation = ctx.cite([str(item[key])])
            if citation:
                lines.append("Offer: " + citation)
        else:
            lines.append(ctx.line(key.replace("_", " ").capitalize(), path + "." + key))
    return ctx.finish("campaign", lines, selected=str(item["id"]))


def visual_identity(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
    for index, item in enumerate(records(ctx.get("s6.colours"))):
        path = f"s6.colours[{index}]"
        colour = (
            f"Colour: {ctx.show(path + '.name')}; hex: {ctx.show(path + '.hex')}; "
            f"role: {ctx.show(path + '.role')}"
        )
        if "share" in item:
            colour += f"; share: {ctx.show(path + '.share')}%"
        lines.append(colour)
    # These structured values retain asset ids, role and numeric layout tokens.
    labels = {
        "logos": "Logos",
        "logo_rules": "Logo rules",
        "fonts": "Fonts",
        "type_rules": "Type rules",
        "colour_rules": "Colour rules",
        "mood.words": "Mood",
        "mood.anti": "Anti-mood",
        "imagery.style": "Imagery",
        "imagery.details": "Imagery details",
        "imagery.people": "People",
        "imagery.stock": "Stock",
        "layout.grid": "Grid",
        "layout.hierarchy": "Hierarchy",
        "layout.logo_position": "Logo position",
        "ai.allowed_subjects": "AI allowed subjects",
        "ai.forbidden_motifs": "HARD: AI forbidden motifs",
        "ai.text_in_image": "AI text in image",
        "ai.people_generation": "AI people generation",
        "ai.palette_strictness": "AI palette",
        "formats": "Formats",
        "characters": "Characters",
        "graphic_elements": "Graphic elements",
        "references": "References",
        "templates": "Templates",
        "accessibility": "Accessibility",
        "motion": "Motion",
        "pillar_visuals": "Pillar visuals",
        "photo_library": "Photo asset ids",
    }
    lines.extend(ctx.lines((label, "s6." + key) for key, label in labels.items()))
    return ctx.finish("visual_identity", lines)


def constraints(inp: RenderInput) -> Rendered:
    ctx = Context(inp)
    lines = []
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
    lines = []
    for index, item in enumerate(records(ctx.get("p.channels"))):
        if item.get("platform") == inp.selection.platform:
            lines.append(ctx.line("Account", f"p.channels[{index}]"))
    for index, item in enumerate(records(ctx.get("s6.formats"))):
        if item.get("platform") == inp.selection.platform:
            lines.append(ctx.line("Format", f"s6.formats[{index}]"))
    lines.extend(channel_lines(ctx))
    return ctx.finish("channel_spec", lines, platform=inp.selection.platform)
