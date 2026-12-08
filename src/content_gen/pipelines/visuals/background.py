"""Shared background selection, bounded generation and asset receipts (#31, #142)."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import cast

from content_gen.agents.v1_art_director import ArtDirectionInput, V1Result, direct_art
from content_gen.agents.v3_checks import rank_passing
from content_gen.agents.v3_vision_critic import CritiqueInput, SeedVerdict, critique_backgrounds
from content_gen.operations.concurrency import gather_ordered
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageOutput,
    UpscaleImageRequest,
)
from content_gen.ports.model import ImageInput
from content_gen.prompts.blocks.core import mapping, records, strings

from .composer import BackgroundChoice, GeneratedBackground, PhotoBackground, SolidBackground
from .design import asset_id, generated_prefix
from .image_jobs import IMAGE_JOB_FAILURES, asset_receipt, derive_seeds
from .state import BackgroundMode, VisualOutputError, VisualRun


@dataclass(frozen=True)
class BackgroundResult:
    direction: V1Result
    choice: BackgroundChoice | None
    fallback_used: bool = False
    warnings: tuple[str, ...] = ()
    scored: tuple[tuple[ImageOutput, SeedVerdict], ...] = ()
    delivered: tuple[ImageOutput, ...] = ()

    @property
    def candidates(self) -> list[str]:
        return [asset_id(image.s3_key) for image in self.delivered]

    @property
    def vision_scores(self) -> list[dict[str, object]]:
        return [
            {"asset_id": asset_id(verdict.s3_key), "score": verdict.score}
            for _, verdict in self.scored
        ]

    @property
    def vision_image(self) -> ImageInput | None:
        if not self.delivered:
            return None
        key = self.delivered[0].s3_key
        return ImageInput(asset_id(key), key)

    def assets_for(self, document: Mapping[str, object]) -> list[dict[str, object]]:
        assets = [asset_receipt(image) for image, _ in self.scored]
        assets.extend(asset_receipt(image) for image in self.delivered)
        ids = {entry["asset_id"] for entry in assets}
        if len(ids) != len(assets) or any(s["asset_id"] not in ids for s in self.vision_scores):
            raise VisualOutputError("Generated assets do not cover the scored backgrounds")
        if isinstance(self.choice, GeneratedBackground):
            first = records(document["layers"])[0]
            if (
                not self.delivered
                or first.get("type") != "image"
                or first.get("role") != "background"
                or mapping(first.get("props")).get("asset_id") != self.candidates[0]
            ):
                raise VisualOutputError("Generated assets do not cover the design background")
        return assets

    def image_tones(self, document: Mapping[str, object]) -> Mapping[str, str]:
        if not self.delivered:
            return {}
        base = records(document["layers"])[0]
        return {str(base["id"]): _palette(self.direction)[0]}

    async def image_bytes(self, run: VisualRun) -> Mapping[str, bytes]:
        key: str | None
        try:
            if (image := self.vision_image) is not None:
                identifier, key = image.asset_id, image.s3_key
            elif isinstance(self.choice, PhotoBackground):
                identifier = self.choice.asset_id
                key = await run.deps.asset_locator.source_key(run.brand_id, identifier)
            else:
                return {}
            return {identifier: await run.deps.store.get(key)} if key else {}
        except (KeyError, OSError, ValueError):
            return {}


def _palette(direction: V1Result) -> tuple[str, ...]:
    return tuple(strings(mapping(direction.output["background"])["palette"]))


async def art_direction(run: VisualRun, inp: ArtDirectionInput) -> V1Result:
    await run.stage("art_director")
    return await run.model_call(
        "art_director",
        lambda model: direct_art(
            inp, run.snapshot, model=model, prompts=run.deps.prompts, models=run.deps.models
        ),
    )


async def _judge(
    run: VisualRun, direction: V1Result, output: ImageOutput, language: str
) -> SeedVerdict:
    deps = run.deps
    await run.checkpoint()
    # Each seed has its own structured-output repair budget and provenance scope.
    result = await run.vision_call(
        "vision_critic",
        lambda vision: critique_backgrounds(
            CritiqueInput(direction.output, (output,), language),
            run.snapshot,
            vision=vision,
            ocr=deps.ocr,
            store=deps.store,
            prompts=deps.prompts,
            models=deps.models,
        ),
    )
    return result.verdicts[0]


async def generate_previews(
    run: VisualRun, direction: V1Result, round_no: int
) -> tuple[ImageOutput, ...]:
    await run.stage("image_generation")
    prefix = generated_prefix(run.brand_id, run.operation_id)
    suffix = f"bg{round_no}"
    request_id = f"{run.operation_id}:{suffix}"
    seed_key = run.ctx.image_seed_key
    plan = mapping(direction.output["background"])
    try:
        return await run.image_job(
            GenerateImageRequest(
                request_id=request_id,
                prompt=str(plan["prompt"]),
                seeds=derive_seeds(
                    request_id if seed_key is None else f"{seed_key}:{suffix}",
                    cast(int, plan["seeds"]),
                ),
                palette_hint=_palette(direction),
                output_prefix=f"{prefix}/{suffix}",
            ),
        )
    except IMAGE_JOB_FAILURES:
        return ()


async def _upscale(run: VisualRun, rank: int, verdict: SeedVerdict) -> ImageOutput | None:
    prefix = f"{generated_prefix(run.brand_id, run.operation_id)}/final"
    try:
        (image,) = await run.image_job(
            UpscaleImageRequest(
                request_id=f"{run.operation_id}:upscale" + (f":{rank}" if rank > 1 else ""),
                source_key=verdict.s3_key,
                output_prefix=f"{prefix}/{rank}" if rank > 1 else prefix,
            ),
        )
    except IMAGE_JOB_FAILURES:
        return None
    # Upscaling introduces no new generation seed (workers may report 0).
    return replace(image, seed=verdict.seed)


async def generate_background(
    run: VisualRun,
    inp: ArtDirectionInput,
    direction: V1Result,
    *,
    initial_previews: tuple[ImageOutput, ...] | None = None,
) -> BackgroundResult:
    scored: list[tuple[ImageOutput, SeedVerdict]] = []
    for round_no in range(2):
        outputs = (
            initial_previews
            if round_no == 0 and initial_previews is not None
            else await generate_previews(run, direction, round_no)
        )
        if not outputs:
            break

        await run.stage("vision_critic")
        # V1 permits at most four seeds. Each gets a separate checkpoint and repair scope.
        verdicts = await gather_ordered(
            *(_judge(run, direction, image, inp.language) for image in outputs)
        )
        scored.extend(zip(outputs, verdicts, strict=True))
        ranked = rank_passing(verdicts)
        if ranked:
            await run.stage("image_generation")
            upscaled = await gather_ordered(
                *(_upscale(run, rank, verdict) for rank, verdict in enumerate(ranked[:3], 1))
            )
            delivered = [image for image in upscaled if image is not None]
            # Spend the fourth job only if one of the top three failed, as before.
            if (
                len(ranked) == 4
                and len(delivered) < 3
                and (reserve := await _upscale(run, 4, ranked[3])) is not None
            ):
                delivered.append(reserve)
            if not delivered:
                break
            final = delivered[0]
            run.ctx.provenance.record_image("image", direction.prompt_ref, final.model, final.seed)
            choice = GeneratedBackground(
                asset_id(final.s3_key), final.model, final.seed, direction.prompt_ref
            )
            return BackgroundResult(
                direction, choice, scored=tuple(scored), delivered=tuple(delivered)
            )

        if round_no == 0:
            highest = max(verdicts, key=lambda v: cast(int, v.score["overall"]))
            advice = cast(str, highest.score["retry_advice"])
            feedback = f"{inp.feedback}\n{advice}" if inp.feedback else advice
            revised = await art_direction(run, replace(inp, feedback=feedback))
            direction = replace(
                revised,
                output={
                    **revised.output,
                    "cutout": direction.output["cutout"],
                    "warnings": [
                        *(
                            warning
                            for warning in strings(direction.output["warnings"])
                            if warning.startswith("cutout_dropped:")
                        ),
                        *(
                            warning
                            for warning in strings(revised.output["warnings"])
                            if not warning.startswith("cutout_dropped:")
                        ),
                    ],
                },
                injection_suspected=direction.injection_suspected or revised.injection_suspected,
            )

    if not scored:
        await run.stage("vision_critic")
    return BackgroundResult(direction, None, fallback_used=True, scored=tuple(scored))


async def choose_background(
    run: VisualRun,
    inp: ArtDirectionInput,
    direction: V1Result,
    hero: str | None,
    *,
    initial_previews: tuple[ImageOutput, ...] | None = None,
) -> BackgroundResult:
    mode: BackgroundMode = inp.background_mode
    if mode == "generate":
        result = await generate_background(run, inp, direction, initial_previews=initial_previews)
        if not result.fallback_used:
            return result
        kind = "photo" if hero else "colour"
        return replace(
            result,
            choice=PhotoBackground(hero) if hero else SolidBackground(),
            warnings=(f"The background could not be generated; a brand {kind} was used instead.",),
        )

    await run.stage("image_generation")
    await run.stage("vision_critic")
    if mode == "solid":
        return BackgroundResult(direction, SolidBackground())
    if hero is not None:
        return BackgroundResult(direction, PhotoBackground(hero))
    return BackgroundResult(
        direction,
        SolidBackground(),
        fallback_used=True,
        warnings=("No approved photo was available; a brand colour was used instead.",),
    )
