"""Natural, labelled lines for the known visual-token shapes in doc 13."""

from __future__ import annotations

from typing import Unpack

from .core import (
    BlockLine,
    Context,
    Rendered,
    RenderInput,
    RenderOptions,
    mapping,
    records,
    sequence,
)


def format_size(ctx: Context, path: str) -> str:
    return (
        f"{ctx.show(path + '.platform')} {ctx.show(path + '.aspect')} "
        f"({ctx.show(path + '.width')} x {ctx.show(path + '.height')} px)"
    )


_IMAGERY = (
    ("Mood", "s6.mood.words"),
    ("Anti-mood", "s6.mood.anti"),
    ("Imagery", "s6.imagery.style"),
    ("Imagery details", "s6.imagery.details"),
    ("People", "s6.imagery.people"),
    ("Stock", "s6.imagery.stock"),
)


def visual_identity(inp: RenderInput, **options: Unpack[RenderOptions]) -> Rendered:
    """layout keeps grid, hierarchy, logo position and formats.

    imagery keeps mood, anti-mood, imagery style/details, and the people and stock rules.
    """
    ctx = Context(inp, options)
    variant = options.get("variant")
    if variant == "layout":
        return ctx.finish("visual_identity", [*layout_lines(ctx), *format_lines(ctx)])
    if variant == "imagery":
        return ctx.finish("visual_identity", ctx.lines(_IMAGERY))
    lines: list[BlockLine] = []
    for index, colour in enumerate(records(ctx.get("s6.colours"))):
        path = f"s6.colours[{index}]"
        text = ctx.show(path + ".name")
        if colour.get("hex"):
            text += " " + ctx.show(path + ".hex")
        text += " (" + ctx.show(path + ".role")
        if "share" in colour:
            text += "; " + ctx.show(path + ".share") + "% of use"
        lines.append(ctx.annotate("Colour: " + text + ")", path))
    for index, logo in enumerate(records(ctx.get("s6.logos"))):
        path = f"s6.logos[{index}]"
        text = f"Logo: {ctx.show(path + '.asset_id')} ({ctx.show(path + '.variant')}"
        if logo.get("allowed_uses"):
            text += "; use for " + ctx.show(path + ".allowed_uses")
        if "min_size" in logo:
            text += "; minimum size " + ctx.show(path + ".min_size")
        if "clear_space" in logo:
            text += "; clear space " + ctx.show(path + ".clear_space")
        lines.append(ctx.annotate(text + ")", path))
    for index, font in enumerate(records(ctx.get("s6.fonts"))):
        path = f"s6.fonts[{index}]"
        text = f"Font: {ctx.show(path + '.family')} ({ctx.show(path + '.role')}"
        weights = sequence(font.get("weights"))
        if weights:
            text += "; weights " + ", ".join(
                ctx.show(f"{path}.weights[{n}]") for n, _ in enumerate(weights)
            )
        if font.get("asset_id"):
            text += "; " + ctx.show(path + ".asset_id")
        if font.get("licence"):
            text += "; licensed under " + ctx.show(path + ".licence")
        lines.append(ctx.annotate(text + ")", path))
    lines.extend(
        ctx.lines(
            [
                ("Logo rules", "s6.logo_rules"),
                ("Type rules", "s6.type_rules"),
                ("Colour rules", "s6.colour_rules"),
                *_IMAGERY,
            ]
        )
    )
    lines.extend(layout_lines(ctx))
    lines.extend(ai_lines(ctx))
    lines.extend(format_lines(ctx))
    for index, character in enumerate(records(ctx.get("s6.characters"))):
        path = f"s6.characters[{index}]"
        text = f"Character: {ctx.show(path + '.name')} ({ctx.show(path + '.asset_ids')}"
        if character.get("allowed_uses"):
            text += "; use for " + ctx.show(path + ".allowed_uses")
        lines.append(ctx.annotate(text + ")", path))
    lines.extend(
        ctx.lines(
            [
                ("Graphic elements", "s6.graphic_elements.guidance"),
                ("Graphic assets", "s6.graphic_elements.assets"),
            ]
        )
    )
    for index, reference in enumerate(records(ctx.get("s6.references"))):
        path = f"s6.references[{index}]"
        text = "Reference " + ctx.show(path + ".asset_id")
        if reference.get("take"):
            text += ": take " + ctx.show(path + ".take")
        if reference.get("avoid"):
            text += "; avoid " + ctx.show(path + ".avoid")
        lines.append(ctx.annotate(text, path))
    for index, _ in enumerate(records(ctx.get("s6.pillar_visuals"))):
        path = f"s6.pillar_visuals[{index}]"
        lines.append(
            ctx.annotate(
                f"Pillar visual {ctx.show(path + '.pillar_id')}: {ctx.show(path + '.treatment')}",
                path,
            )
        )
    accessibility = mapping(ctx.get("s6.accessibility"))
    if accessibility:
        parts = []
        if "min_contrast" in accessibility:
            parts.append("minimum contrast " + ctx.show("s6.accessibility.min_contrast") + ":1")
        if "min_text_size" in accessibility:
            parts.append("minimum text size " + ctx.show("s6.accessibility.min_text_size"))
        lines.append(ctx.annotate("Accessibility: " + "; ".join(parts), "s6.accessibility"))
    lines.extend(
        ctx.lines(
            [
                ("Templates", "s6.templates"),
                ("Motion", "s6.motion"),
                ("Photo asset ids", "s6.photo_library"),
            ]
        )
    )
    return ctx.finish("visual_identity", lines)


def layout_lines(ctx: Context) -> list[BlockLine]:
    lines: list[BlockLine] = []
    grid = mapping(ctx.get("s6.layout.grid"))
    if grid:
        parts = []
        if "columns" in grid:
            parts.append(ctx.show("s6.layout.grid.columns") + " columns")
        margins = mapping(grid.get("margins"))
        if margins:
            parts.append(
                "margins "
                + ", ".join(
                    side + " " + ctx.show("s6.layout.grid.margins." + side)
                    for side in ("top", "right", "bottom", "left")
                    if side in margins
                )
            )
        if grid.get("text_safe_zones"):
            parts.append("reserve " + ctx.show("s6.layout.grid.text_safe_zones"))
        lines.append(ctx.annotate("Grid: " + "; ".join(parts), "s6.layout.grid"))
    if ctx.get("s6.layout.hierarchy"):
        lines.append(
            ctx.annotate(
                f"Hierarchy: {ctx.show('s6.layout.hierarchy.guidance')} "
                f"Maximum {ctx.show('s6.layout.hierarchy.max_words')} words.",
                "s6.layout.hierarchy",
            )
        )
    lines.extend(ctx.lines([("Logo position", "s6.layout.logo_position")]))
    return lines


def ai_lines(ctx: Context) -> list[BlockLine]:
    return ctx.lines(
        [
            ("AI subjects", "s6.ai.allowed_subjects"),
            ("HARD: AI forbidden motifs", "s6.ai.forbidden_motifs"),
            ("AI text in image", "s6.ai.text_in_image"),
            ("AI people generation", "s6.ai.people_generation"),
            ("AI palette", "s6.ai.palette_strictness"),
        ]
    )


def format_lines(ctx: Context) -> list[BlockLine]:
    return [
        ctx.annotate("Format: " + format_size(ctx, path), path)
        for path in (
            f"s6.formats[{index}]" for index, _ in enumerate(records(ctx.get("s6.formats")))
        )
    ]
