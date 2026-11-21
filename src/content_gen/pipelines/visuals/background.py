"""Shared background selection, bounded generation and asset receipts (#31, #142)."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import cast

from content_gen.agents.v1_art_director import ArtDirectionInput, V1Result, direct_art
from content_gen.agents.v3_checks import pick_best
from content_gen.agents.v3_vision_critic import CritiqueInput, SeedVerdict, critique_backgrounds
from content_gen.ports.image import (
    GenerateImageRequest,
    ImageOutput,
    ImageWorkerError,
    UpscaleImageRequest,
)
from content_gen.ports.model import ImageInput
from content_gen.prompts.blocks.core import mapping, records, strings

from .composer import BackgroundChoice, GeneratedBackground, PhotoBackground, SolidBackground
from .image_jobs import ImageJobFailed, ImageJobTimeout, derive_seeds, run_image_job
from .state import BackgroundMode, VisualOutputError, VisualRun

ART_PROMPT = "visual.art_director@1.0.0"
_IMAGE_FAILURES = (ImageJobFailed, ImageJobTimeout, ImageWorkerError)


def asset_id(key: str) -> str:
    return "asset_gen_" + sha256(key.encode()).hexdigest()[:20]


def _receipt(image: ImageOutput) -> dict[str, object]:
    return {
        "asset_id": asset_id(image.s3_key),
        "s3_key": image.s3_key,
        "seed": image.seed,
        "model": image.model,
        "model_version": image.model_version,
        "width": image.width,
        "height": image.height,
    }


@dataclass(frozen=True)
class BackgroundResult:
    direction: V1Result
    choice: BackgroundChoice | None
    fallback_used: bool = False
    warnings: tuple[str, ...] = ()
    scored: tuple[tuple[ImageOutput, SeedVerdict], ...] = ()
    final: ImageOutput | None = None

    @property
    def vision_scores(self) -> list[dict[str, object]]:
        return [
            {"asset_id": asset_id(verdict.s3_key), "score": verdict.score}
            for _, verdict in self.scored
        ]

    @property
    def vision_image(self) -> ImageInput | None:
        if self.final is None:
            return None
        return ImageInput(asset_id(self.final.s3_key), self.final.s3_key)

    def assets_for(self, document: Mapping[str, object]) -> list[dict[str, object]]:
        assets = [_receipt(image) for image, _ in self.scored]
        if self.final is not None:
            assets.append(_receipt(self.final))
        ids = {entry["asset_id"] for entry in assets}
        if len(ids) != len(assets) or any(s["asset_id"] not in ids for s in self.vision_scores):
            raise VisualOutputError("Generated assets do not cover the scored backgrounds")
        if isinstance(self.choice, GeneratedBackground):
            first = records(document["layers"])[0]
            if (
                self.final is None
                or first.get("type") != "image"
                or first.get("role") != "background"
                or mapping(first.get("props")).get("asset_id") != assets[-1]["asset_id"]
            ):
                raise VisualOutputError("Generated assets do not cover the design background")
        return assets

    def image_tones(self, document: Mapping[str, object]) -> Mapping[str, str]:
        if self.final is None:
            return {}
        base = records(document["layers"])[0]
        return {str(base["id"]): _palette(self.direction)[0]}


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


async def _image_job(
    run: VisualRun, request: GenerateImageRequest | UpscaleImageRequest
) -> tuple[ImageOutput, ...]:
    deps = run.deps
    return (
        await run_image_job(
            deps.image,
            request,
            check_cancelled=run.checkpoint,
            timeout_s=deps.image_timeout_s,
            poll_interval_s=deps.poll_interval_s,
            sleep=deps.sleep,
        )
    ).outputs


async def generate_background(
    run: VisualRun, inp: ArtDirectionInput, direction: V1Result
) -> BackgroundResult:
    prefix = f"generated/{run.brand_id}/{run.operation_id}"
    scored: list[tuple[ImageOutput, SeedVerdict]] = []
    for round_no in range(2):
        await run.stage("image_generation")
        suffix = f"bg{round_no}"
        request_id = f"{run.operation_id}:{suffix}"
        plan = mapping(direction.output["background"])
        try:
            outputs = await _image_job(
                run,
                GenerateImageRequest(
                    request_id=request_id,
                    prompt=str(plan["prompt"]),
                    seeds=derive_seeds(request_id, cast(int, plan["seeds"])),
                    palette_hint=_palette(direction),
                    output_prefix=f"{prefix}/{suffix}",
                ),
            )
        except _IMAGE_FAILURES:
            break

        await run.stage("vision_critic")
        verdicts = []
        for image in outputs:
            verdict = await _judge(run, direction, image, inp.language)
            scored.append((image, verdict))
            verdicts.append(verdict)
        best = pick_best(verdicts)
        if best is not None:
            await run.stage("image_generation")
            try:
                (final,) = await _image_job(
                    run,
                    UpscaleImageRequest(
                        request_id=f"{run.operation_id}:upscale",
                        source_key=best.s3_key,
                        output_prefix=f"{prefix}/final",
                    ),
                )
            except _IMAGE_FAILURES:
                break
            # Upscaling introduces no new generation seed (workers may report 0).
            final = replace(final, seed=best.seed)
            run.ctx.provenance.record_image("image", ART_PROMPT, final.model, final.seed)
            choice = GeneratedBackground(
                asset_id(final.s3_key), final.model, final.seed, ART_PROMPT
            )
            return BackgroundResult(direction, choice, scored=tuple(scored), final=final)

        if round_no == 0:
            highest = max(verdicts, key=lambda v: cast(int, v.score["overall"]))
            advice = cast(str, highest.score["retry_advice"])
            feedback = f"{inp.feedback}\n{advice}" if inp.feedback else advice
            revised = await art_direction(run, replace(inp, feedback=feedback))
            direction = replace(
                revised,
                injection_suspected=direction.injection_suspected or revised.injection_suspected,
            )

    if not scored:
        await run.stage("vision_critic")
    return BackgroundResult(direction, None, fallback_used=True, scored=tuple(scored))


async def choose_background(
    run: VisualRun, inp: ArtDirectionInput, direction: V1Result, hero: str | None
) -> BackgroundResult:
    mode: BackgroundMode = inp.background_mode
    if mode == "generate":
        result = await generate_background(run, inp, direction)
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
