"""R1 interprets one comment and proposes a route, never applying it."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from content_gen.contracts.generated.internal.r1_feedback_output_schema import (
    R1FeedbackInterpreterModelOutput,
)
from content_gen.ports.model import ModelPort
from content_gen.ports.registry import ModelRegistry
from content_gen.prompts.assemble import PromptParts, assemble
from content_gen.prompts.blocks import RenderInput, Selection
from content_gen.prompts.blocks.core import mapping, records
from content_gen.prompts.registry import PromptRegistry
from content_gen.prompts.structured import StructuredOutputError, call_structured
from content_gen.prompts.untrusted import wrap_untrusted
from content_gen.prompts.views import ContextBudgetError, compile_context

from .r1_checks import PatchError, fallback_routing, resolve_patch, routing_errors

_SCHEMA = R1FeedbackInterpreterModelOutput.model_json_schema()
_CUE = re.compile(
    r"\b(always|never|from now on|every time|each time|going forward|"
    r"in future|in the future|remember)\b",
    re.I,
)
_WARNING = "The comment could not be routed with confidence; please answer the clarifying question."


@dataclass(frozen=True)
class FeedbackInput:
    comment: str
    gate: Literal["caption", "canvas"]
    remember_ticked: bool
    design_summary: tuple[Mapping[str, object], ...]
    recent_diff: tuple[Mapping[str, object], ...]
    caption: str
    language: str

    @classmethod
    def from_request(cls, data: Mapping[str, object]) -> "FeedbackInput":
        return cls(
            comment=str(data["comment"]),
            gate=cast(Literal["caption", "canvas"], data["gate"]),
            remember_ticked=data["remember_ticked"] is True,
            design_summary=tuple(records(data["design_summary"])),
            recent_diff=tuple(records(data["recent_diff"])),
            caption=str(data["caption"]),
            language=str(data["language"]),
        )

    def allows_remember(self) -> bool:
        return self.remember_ticked or bool(_CUE.search(self.comment))


@dataclass(frozen=True)
class R1Result:
    routing: dict[str, object]
    property_patch: dict[str, object] | None
    fallback_used: bool
    warnings: tuple[str, ...]
    attempts: int


class R1Error(Exception):
    def __init__(
        self, code: Literal["unsupported_language", "invalid_request"], message: str
    ) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _layer(row: Mapping[str, object]) -> str:
    props = mapping(row["props"])
    details = [
        f"{key}={props[key]}"
        for key in ("font_size", "colour", "fill", "opacity", "align")
        if key in props
    ]
    if text := props.get("text"):
        details.append("text=" + " ".join(str(text).split())[:80])
    if bbox := mapping(row.get("bbox")):
        details.append("bbox " + ",".join(str(bbox[key]) for key in ("x", "y", "w", "h")))
    return f"{row['layer_id']} | {row['role']} | {row['type']} | {' '.join(details)}"


async def interpret_feedback(
    inp: FeedbackInput,
    snapshot: Mapping[str, object],
    *,
    model: ModelPort,
    prompts: PromptRegistry,
    models: ModelRegistry,
) -> R1Result:
    if inp.language != "en":
        raise R1Error("unsupported_language", "Only English is supported")
    if not inp.comment.strip():
        raise R1Error("invalid_request", "Feedback requires a nonblank comment")
    prompt = prompts.resolve("revision.feedback_interpreter@1.0.0")
    layers = "\n".join(_layer(row) for row in inp.design_summary)
    diff = "\n".join(
        f"{row.get('layer_id', 'post')}: {' '.join(str(row['summary']).split())}"
        for row in inp.recent_diff
    )
    task = (
        prompt.user_template.rstrip()
        .removesuffix("\nReturn JSON only.")
        .format(
            gate=inp.gate,
            remember_ticked=str(inp.remember_ticked).lower(),
            comment=wrap_untrusted("comment", inp.comment),
            design_summary=wrap_untrusted("note", layers) if layers else "none",
            recent_diff=wrap_untrusted("note", diff) if diff else "none",
            caption=wrap_untrusted("note", inp.caption, attrs={"field": "caption"}),
        )
    )
    try:
        context = compile_context(
            "R1",
            RenderInput(snapshot, Selection()),
            system_text=prompt.system_text,
            task=task,
            output_schema=_SCHEMA,
            feedback_gate=inp.gate,
        )
    except ContextBudgetError as exc:
        raise R1Error("invalid_request", "Feedback exceeds the context budget") from exc

    def check(value: dict[str, object]) -> list[str]:
        errors = routing_errors(value, inp)
        if value["target"] == "parameter":
            try:
                resolve_patch(value, inp.design_summary)
            except PatchError as exc:
                errors.append(str(exc))
        return errors

    call = models.resolve_call(prompt)
    try:
        result = await call_structured(
            model,
            call,
            assemble(PromptParts(prompt, context.blocks, task, _SCHEMA)),
            _SCHEMA,
            guided=models.endpoint(call.model_alias).supports_guided_json,
            semantic=check,
        )
    except StructuredOutputError as exc:
        return R1Result(fallback_routing(inp.comment), None, True, (_WARNING,), exc.attempts)
    routing = result.value
    if routing["scope"] == "remember" and not inp.allows_remember():
        routing["scope"] = "this_post"
    routing["remember"] = routing["scope"] == "remember"
    patch = resolve_patch(routing, inp.design_summary) if routing["target"] == "parameter" else None
    return R1Result(routing, patch, False, (), result.attempts)
