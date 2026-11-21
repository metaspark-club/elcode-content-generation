"""Deterministic poster QA and bounded fixes on editable layers (#76)."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal, NotRequired, TypedDict, cast

from content_gen.contracts import validate_payload
from content_gen.contracts.generated.internal.poster_template_schema import (
    Bbox,
    PosterTemplate,
    TextSlot,
)
from content_gen.pipelines.visuals.composer import contrast_ratio
from content_gen.ports.font_metrics import FontMetricsPort
from content_gen.prompts.blocks.core import mapping, records, sequence

QaCode = Literal[
    "contrast",
    "contrast_unknown",
    "text_fit",
    "safe_zone",
    "tokens",
    "logo_clear_space",
    "logo_min_size",
    "user_layer",
]
_SCHEMA = "schemas/design_document.schema.json"
_AA = 4.5
_BLACK_WHITE = ("#000000", "#FFFFFF")
_SCRIM_CAP = 0.85
_SCRIM_ID = "layer_scrim"


@dataclass(frozen=True)
class QaIssue:
    code: QaCode
    layer_id: str
    message: str


@dataclass(frozen=True)
class QaReport:
    issues: tuple[QaIssue, ...]

    @property
    def passed(self) -> bool:
        return all(issue.code in ("contrast_unknown", "user_layer") for issue in self.issues)


@dataclass(frozen=True)
class QaFixResult:
    document: dict[str, object]
    report: QaReport
    fixes: tuple[str, ...]
    warnings: tuple[str, ...]


class _Box(TypedDict):
    x: int
    y: int
    w: int
    h: int


class _TextProps(TypedDict):
    text: str
    font_family: str
    font_weight: int
    font_size: float
    colour: str
    font_asset_id: NotRequired[str]
    line_height: NotRequired[float]


class _ShapeProps(TypedDict):
    fill: str
    opacity: float


class _ImageProps(TypedDict):
    asset_id: str


class _LayerFields(TypedDict):
    id: str
    role: str
    bbox: _Box
    last_changed_by: Literal["ai", "user", "system"]
    provenance: Mapping[str, object]


class _Text(_LayerFields):
    type: Literal["text"]
    props: _TextProps


class _Shape(_LayerFields):
    type: Literal["shape"]
    props: _ShapeProps


class _Image(_LayerFields):
    type: Literal["image"]
    props: _ImageProps


_Layer = _Text | _Shape | _Image


def _validated_layers(doc: dict[str, object]) -> list[_Layer]:
    validate_payload(_SCHEMA, doc)
    # Use the validated JSON directly to preserve all props and their representations.
    layers = cast(list[_Layer], doc["layers"])
    if len({layer["id"] for layer in layers}) != len(layers):
        raise ValueError("QA requires unique layer ids.")
    return layers


def _box(bbox: Bbox) -> _Box:
    return {"x": bbox.x, "y": bbox.y, "w": bbox.w, "h": bbox.h}


def _contains(outer: _Box, inner: _Box) -> bool:
    return (
        outer["x"] <= inner["x"]
        and outer["y"] <= inner["y"]
        and inner["x"] + inner["w"] <= outer["x"] + outer["w"]
        and inner["y"] + inner["h"] <= outer["y"] + outer["h"]
    )


def _intersects_clear_space(text: _Box, logo: _Box, space: float) -> bool:
    return (
        text["x"] < logo["x"] + logo["w"] + space
        and logo["x"] - space < text["x"] + text["w"]
        and text["y"] < logo["y"] + logo["h"] + space
        and logo["y"] - space < text["y"] + text["h"]
    )


def effective_colour(base: str, overlays: Sequence[tuple[str, float]]) -> str:
    """Alpha-blend (fill, opacity) overlays, bottom to top, over an opaque sRGB base."""
    channels = [int(base[i : i + 2], 16) for i in (1, 3, 5)]
    for fill, opacity in overlays:
        channels = [
            round(opacity * int(fill[i : i + 2], 16) + (1 - opacity) * channel)
            for i, channel in zip((1, 3, 5), channels, strict=True)
        ]
    return "#" + "".join(f"{channel:02X}" for channel in channels)


def _under(
    layers: Sequence[_Layer], index: int, image_tones: Mapping[str, str]
) -> tuple[str | None, str]:
    bbox = layers[index]["bbox"]
    overlays: list[tuple[str, float]] = []
    for layer in reversed(layers[:index]):
        if not _contains(layer["bbox"], bbox):
            continue
        if layer["type"] == "image":
            tone = image_tones.get(layer["id"])
            if tone is None:
                return None, layer["id"]
            return effective_colour(tone, overlays[::-1]), layer["id"]
        if layer["type"] == "shape":
            fill, opacity = layer["props"]["fill"], layer["props"]["opacity"]
            if opacity == 1:
                return effective_colour(fill, overlays[::-1]), layer["id"]
            overlays.append((fill, opacity))
    return None, "a containing background layer"


def _fits(text: _Text, slot: TextSlot, size: float, metrics: FontMetricsPort) -> bool:
    if not slot.font_size_min <= size <= slot.font_size_max:
        return False
    props, bbox = text["props"], text["bbox"]

    def width(line: str) -> float:
        return metrics.text_width(
            line,
            family=props["font_family"],
            weight=int(props["font_weight"]),
            size=size,
            font_asset_id=props.get("font_asset_id"),
        )

    lines = 0
    line = ""
    for word in props["text"].split():
        candidate = f"{line} {word}" if line else word
        if width(candidate) <= bbox["w"]:
            line = candidate
        elif not line or width(word) > bbox["w"]:
            return False
        else:
            lines += 1
            line = word
    lines += bool(line)
    line_height = props.get("line_height", slot.line_height)
    return lines <= slot.max_lines and lines * size * line_height <= bbox["h"]


def _colour_issue(text: _Text, allowed: set[str]) -> QaIssue | None:
    colour = text["props"]["colour"]
    if colour.upper() in allowed:
        return None
    layer_id = text["id"]
    return QaIssue("tokens", layer_id, f"{layer_id}: text colour {colour} is not a brand token.")


class _Checks:
    def __init__(
        self,
        template: PosterTemplate,
        snapshot: Mapping[str, object],
        metrics: FontMetricsPort,
        image_tones: Mapping[str, str],
    ) -> None:
        self.template = template
        self.bundle_version = snapshot.get("package_version")
        self.metrics = metrics
        self.image_tones = image_tones
        self.slots = {str(slot.role): slot for slot in template.text_slots}
        zones = [*template.text_safe_zones]
        if template.panel is not None:
            zones.append(template.panel.bbox)
        self.safe_zones = [_box(zone) for zone in zones]

        fields = mapping(snapshot.get("fields"))
        self.allowed = set(_BLACK_WHITE)
        self.non_accent: list[str] = []
        for token in records(fields.get("s6.colours")):
            colour = token.get("hex")
            if isinstance(colour, str):
                self.allowed.add(colour.upper())
                if token.get("role") != "accent":
                    self.non_accent.append(colour)
        self.fonts: dict[str, list[object]] = {}
        for font in records(fields.get("s6.fonts")):
            if isinstance(family := font.get("family"), str):
                self.fonts.setdefault(family, []).extend(sequence(font.get("weights")))
        self.logos = {
            asset_id: token
            for token in records(fields.get("s6.logos"))
            if isinstance(asset_id := token.get("asset_id"), str)
        }

    def _text_issues(self, layer: _Text, under: str | None, source: str) -> list[QaIssue]:
        layer_id, props, box = layer["id"], layer["props"], layer["bbox"]
        issues: list[QaIssue] = []
        if under is None:
            issues.append(
                QaIssue(
                    "contrast_unknown",
                    layer_id,
                    f"{layer_id}: contrast not checked; no tone for {source}.",
                )
            )
        elif contrast_ratio(props["colour"], under) < _AA:
            issues.append(
                QaIssue("contrast", layer_id, f"{layer_id}: text contrast is below 4.5:1.")
            )
        slot = self.slots.get(layer["role"])
        if slot is None:
            issues.append(
                QaIssue("text_fit", layer_id, f"{layer_id}: no matching template text slot.")
            )
        elif not _fits(layer, slot, props["font_size"], self.metrics):
            issues.append(QaIssue("text_fit", layer_id, f"{layer_id}: text does not fit its slot."))
        if not any(_contains(zone, box) for zone in self.safe_zones):
            issues.append(
                QaIssue("safe_zone", layer_id, f"{layer_id}: text is outside the safe zones.")
            )
        if (colour_issue := _colour_issue(layer, self.allowed)) is not None:
            issues.append(colour_issue)
        family = props["font_family"]
        if family not in self.fonts:
            issues.append(
                QaIssue(
                    "tokens", layer_id, f"{layer_id}: font family {family} is not a brand token."
                )
            )
        elif props["font_weight"] not in self.fonts[family]:
            issues.append(
                QaIssue(
                    "tokens", layer_id, f"{layer_id}: font weight is not approved for {family}."
                )
            )
        return issues

    def report(self, layers: Sequence[_Layer]) -> QaReport:
        logo_layers = {
            layer["id"]: (layer["bbox"], self.logos.get(layer["props"]["asset_id"], {}))
            for layer in layers
            if layer["type"] == "image" and layer["role"] == "logo"
        }
        issues: list[QaIssue] = []
        for index, layer in enumerate(layers):
            layer_id = layer["id"]
            if layer["type"] == "text":
                issues.extend(self._text_issues(layer, *_under(layers, index, self.image_tones)))
                for logo_id, (box, token) in logo_layers.items():
                    if isinstance(space := token.get("clear_space"), int | float) and (
                        _intersects_clear_space(layer["bbox"], box, space)
                    ):
                        issues.append(
                            QaIssue(
                                "logo_clear_space",
                                layer_id,
                                f"{layer_id}: text overlaps {logo_id} clear space.",
                            )
                        )
            elif layer["type"] == "shape":
                if layer["props"]["fill"].upper() not in self.allowed:
                    issues.append(
                        QaIssue("tokens", layer_id, f"{layer_id}: shape fill is not a brand token.")
                    )
            elif layer_id in logo_layers:
                box, token = logo_layers[layer_id]
                if (
                    isinstance(size := token.get("min_size"), int | float)
                    and min(box["w"], box["h"]) < size
                ):
                    issues.append(
                        QaIssue(
                            "logo_min_size",
                            layer_id,
                            f"{layer_id}: logo is below its minimum size.",
                        )
                    )
        return QaReport(tuple(issues))


def check_design(
    doc: Mapping[str, object],
    template: PosterTemplate,
    snapshot: Mapping[str, object],
    *,
    metrics: FontMetricsPort,
    image_tones: Mapping[str, str],
) -> QaReport:
    """Check geometry, readability and tokens in back-to-front layer order."""
    layers = _validated_layers(dict(doc))
    return _Checks(template, snapshot, metrics, image_tones).report(layers)


@dataclass
class _Edits:
    fixes: list[str] = field(default_factory=list)
    user_issues: list[QaIssue] = field(default_factory=list)

    def allowed(self, layer: _Layer, issue: QaIssue) -> bool:
        if layer["last_changed_by"] != "user":
            return True
        layer_id = layer["id"]
        skipped = QaIssue(
            "user_layer",
            layer_id,
            f"{layer_id}: user-edited layer left unchanged; {issue.message}",
        )
        if skipped not in self.user_issues:
            self.user_issues.append(skipped)
        return False

    def changed(self, layer: _Layer, prop: str, old: str | float, new: str | float) -> None:
        layer["last_changed_by"] = "system"
        self.fixes.append(f"{layer['id']}: {prop} {old} -> {new}")


def _fix_size(text: _Text, issue: QaIssue, checks: _Checks, edits: _Edits) -> None:
    slot = checks.slots.get(text["role"])
    if slot is None:
        return
    largest = slot.font_size_max // 2 * 2
    for size in range(largest, slot.font_size_min - 1, -2):
        if _fits(text, slot, size, checks.metrics):
            if edits.allowed(text, issue):
                props = text["props"]
                text["props"] = {**props, "font_size": size}
                edits.changed(text, "font_size", props["font_size"], size)
            return


def _best_colour(colours: Sequence[str], under: str) -> str | None:
    best = max(colours, key=lambda colour: contrast_ratio(colour, under), default=None)
    return best if best is not None and contrast_ratio(best, under) >= _AA else None


def _recolour(text: _Text, colour: str, issue: QaIssue, edits: _Edits) -> None:
    props = text["props"]
    old = props["colour"]
    if old.upper() != colour.upper() and edits.allowed(text, issue):
        text["props"] = {**props, "colour": colour}
        edits.changed(text, "colour", old, colour)


def _add_scrim(
    layers: list[_Layer],
    text: _Text,
    contrasts: Mapping[str, QaIssue],
    checks: _Checks,
    edits: _Edits,
) -> _Shape:
    bundle_version = checks.bundle_version
    if type(bundle_version) is not int or bundle_version < 1:
        raise ValueError("QA scrim requires a positive snapshot package_version.")
    targets = [
        layer["bbox"]
        for layer in layers
        if layer["type"] == "text"
        and layer["last_changed_by"] != "user"
        and (layer is text or layer["id"] in contrasts)
    ]
    template = checks.template
    left = min(box["x"] for box in targets) - 24
    top = min(box["y"] for box in targets) - 24
    right = max(box["x"] + box["w"] for box in targets) + 24
    bottom = max(box["y"] + box["h"] for box in targets) + 24
    if template.scrim is not None and (bbox := template.scrim.bbox) is not None:
        left, top = min(left, bbox.x), min(top, bbox.y)
        right, bottom = max(right, bbox.x + bbox.w), max(bottom, bbox.y + bbox.h)
    left, top = max(0, left), max(0, top)
    right, bottom = min(template.canvas.w, right), min(template.canvas.h, bottom)
    scrim: _Shape = {
        "id": _SCRIM_ID,
        "type": "shape",
        "role": "scrim",
        "bbox": {"x": left, "y": top, "w": right - left, "h": bottom - top},
        "props": {
            # Contrast against black increases monotonically with relative luminance.
            "fill": min(checks.non_accent, key=lambda colour: contrast_ratio(colour, "#000000")),
            "opacity": 0.4,
        },
        "last_changed_by": "system",
        "provenance": {
            "node": "qa",
            "model": "deterministic",
            "seed": None,
            "prompt": None,
            "bundle_version": bundle_version,
        },
    }
    insert_at = next(i for i, layer in enumerate(layers) if layer["type"] == "text")
    layers.insert(insert_at, scrim)
    edits.fixes.append(f"{_SCRIM_ID}: added scrim")
    return scrim


def _fix_colour(
    layers: list[_Layer],
    text: _Text,
    contrasts: Mapping[str, QaIssue],
    checks: _Checks,
    edits: _Edits,
) -> None:
    layer_id = text["id"]
    contrast = contrasts.get(layer_id)
    token = _colour_issue(text, checks.allowed)
    if contrast is None and token is None:
        return
    index = next(i for i, layer in enumerate(layers) if layer is text)
    under, _ = _under(layers, index, checks.image_tones)
    if under is None:
        return
    issue = contrast if contrast_ratio(text["props"]["colour"], under) < _AA else None
    issue = issue or token
    if issue is None:
        return
    if (colour := _best_colour(checks.non_accent, under)) is not None:
        _recolour(text, colour, issue, edits)
        return

    scrim = next(
        (
            layer
            for layer in reversed(layers[:index])
            if layer["type"] == "shape"
            and layer["role"] == "scrim"
            and _contains(layer["bbox"], text["bbox"])
        ),
        None,
    )
    if scrim is None:
        # If the required id is occupied, preserve the existing layer and leave a warning.
        if not checks.non_accent or any(layer["id"] == _SCRIM_ID for layer in layers):
            return
        if not edits.allowed(text, issue):
            return
        scrim = _add_scrim(layers, text, contrasts, checks, edits)
        index += 1
    elif (opacity := scrim["props"]["opacity"]) < _SCRIM_CAP:
        if not edits.allowed(text, issue) or not edits.allowed(scrim, issue):
            return
        new_opacity = round(min(_SCRIM_CAP, opacity + 0.15), 2)
        scrim["props"] = {**scrim["props"], "opacity": new_opacity}
        edits.changed(scrim, "opacity", opacity, new_opacity)

    under, _ = _under(layers, index, checks.image_tones)
    if under is None:
        return
    colour = _best_colour(checks.non_accent, under)
    if colour is None and scrim["props"]["opacity"] >= _SCRIM_CAP:
        colour = _best_colour(_BLACK_WHITE, under)
    if colour is not None:
        _recolour(text, colour, issue, edits)


def _guard_preservation(before: Sequence[_Layer], after: Sequence[_Layer]) -> None:
    final = {layer["id"]: layer for layer in after}
    original_text = {
        layer["id"]: layer["props"]["text"] for layer in before if layer["type"] == "text"
    }
    fixed_text = {layer["id"]: layer["props"]["text"] for layer in after if layer["type"] == "text"}
    if original_text != fixed_text:
        raise ValueError("QA must preserve all approved text.")
    if any(
        layer["last_changed_by"] == "user" and layer != final.get(layer["id"]) for layer in before
    ):
        raise ValueError("QA must preserve user-edited layers.")


def auto_fix(
    doc: Mapping[str, object],
    template: PosterTemplate,
    snapshot: Mapping[str, object],
    *,
    metrics: FontMetricsPort,
    image_tones: Mapping[str, str],
    max_rounds: int = 3,
) -> QaFixResult:
    """Propose bounded changes without modifying the input or the approved text."""
    original = dict(doc)
    before = _validated_layers(original)
    document = deepcopy(original)
    layers = cast(list[_Layer], document["layers"])
    checks = _Checks(template, snapshot, metrics, image_tones)
    edits = _Edits()
    for _ in range(max_rounds):
        issues = checks.report(layers).issues
        fits = {issue.layer_id: issue for issue in issues if issue.code == "text_fit"}
        contrasts = {issue.layer_id: issue for issue in issues if issue.code == "contrast"}
        old_count = len(edits.fixes)
        # The list is snapshotted because adding a scrim inserts into the live layer list.
        for text in (layer for layer in list(layers) if layer["type"] == "text"):
            if (issue := fits.get(text["id"])) is not None:
                _fix_size(text, issue, checks, edits)
            _fix_colour(layers, text, contrasts, checks, edits)
        if len(edits.fixes) == old_count:
            break

    _guard_preservation(before, _validated_layers(document))
    final = QaReport(checks.report(layers).issues + tuple(edits.user_issues))
    return QaFixResult(
        document, final, tuple(edits.fixes), tuple(issue.message for issue in final.issues)
    )
