"""Entry point for offline, live comparison and self-hosted parity runs."""

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from tomllib import TOMLDecodeError, loads
from urllib.parse import urlsplit

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from content_gen.evals.report import render_markdown, write_comparison, write_replay, write_report
from content_gen.evals.runner import (
    DEFAULT_VOICE_MARGIN,
    LiveConfig,
    require_live_keys,
    run_paired,
    run_set,
)
from content_gen.evals.sets import (
    EvalSet,
    is_public_synthetic_set,
    load_set,
    private_eval_destination,
)
from content_gen.ports.registry import ModelRegistry, ModelRegistryError
from content_gen.prompts.registry import PromptRegistryError
from content_gen.wiring import ImageModelConfig, ImageWorkerConfig

_DEFAULT_MODELS = Path("config/models.sovereign.toml")
_DEFAULT_RUNS = Path("evals/runs")
_CACHE_DIR = Path("evals/cache")


def _compare(args: argparse.Namespace, started_at: datetime) -> int:
    from content_gen.evals.compare import Budget, compare_cells, read_matrix, run_live_cell

    budget = Budget(max_requests=args.max_requests, max_cost=args.max_cost)
    matrix, matrix_hash = read_matrix(args.matrix)
    selected = [name.strip() for name in args.sets.split(",")] if args.sets else matrix.sets
    if not all(selected) or len(set(selected)) != len(selected):
        raise ValueError("Selected sets must be nonempty and unique")
    private = not all(map(is_public_synthetic_set, selected))
    runs_dir = _live_destination(selected, args)
    sets = [_load_live_set(name) for name in selected]
    baseline_path = Path(matrix.baseline)
    baseline = ModelRegistry.from_toml(baseline_path)
    require_live_keys(baseline, os.environ, matrix.image)
    baseline_hash = sha256(baseline_path.read_bytes()).hexdigest()
    result = compare_cells(
        matrix,
        baseline,
        partial(
            run_live_cell,
            sets=sets,
            env=os.environ,
            budget=budget,
            cache_dir=None if args.no_cache or private else _CACHE_DIR,
        ),
        budget,
    )
    print(
        write_comparison(
            result,
            started_at=started_at,
            runs_dir=runs_dir,
            sets=selected,
            matrix_hash=matrix_hash,
            baseline_hash=baseline_hash,
        ),
        end="",
    )
    return 0


def _live_destination(sources: Sequence[str], args: argparse.Namespace) -> Path:
    if all(map(is_public_synthetic_set, sources)):
        return args.runs_dir or _DEFAULT_RUNS
    if not args.approved_external_data:
        raise ValueError("Select named synthetic sets or attest --approved-external-data")
    return private_eval_destination(args.runs_dir)


def _load_live_set(source: str) -> EvalSet:
    if is_public_synthetic_set(source):
        return load_set(source)
    try:
        return load_set(source)
    except (OSError, ValueError):
        raise ValueError("Invalid custom live eval set") from None


def _parity_profile(
    args: argparse.Namespace, registry: ModelRegistry, worker: ImageWorkerConfig | None
) -> str:
    endpoints = [endpoint.base_url for endpoint in registry.endpoints.values()]
    if worker is not None:
        endpoints.append(worker.base_url)
    for url in endpoints:
        host = urlsplit(url).hostname or ""
        if host == "sovereigneg.com" or host.endswith(".sovereigneg.com"):
            raise ValueError("Production parity requires self-hosted endpoints")
    hashes = [sha256(args.models.read_bytes()).hexdigest()]
    if args.image_worker is not None:
        hashes.append(sha256(args.image_worker.read_bytes()).hexdigest())
    return sha256("\n".join(hashes).encode("ascii")).hexdigest()


def _select_cases(eval_set: EvalSet, case_ids: list[str] | None) -> EvalSet:
    if not case_ids:
        return eval_set
    cases = [case for case in eval_set.cases if case.id in case_ids]
    if len(cases) != len(case_ids):
        raise ValueError("Select unique, existing cases from the set")
    return EvalSet(eval_set.name, cases)


def _live_images(
    args: argparse.Namespace,
) -> tuple[ImageModelConfig | None, ImageWorkerConfig | None]:
    from content_gen.evals.compare import read_image_config

    image = read_image_config(args.image_matrix) if args.image_matrix else None
    worker = (
        ImageWorkerConfig.model_validate(loads(args.image_worker.read_text("utf-8")))
        if args.image_worker is not None
        else None
    )
    return image, worker


def _validate_image_options(args: argparse.Namespace) -> None:
    if (args.image_worker is None) != (args.objects_dir is None):
        raise ValueError("--image-worker and --objects-dir must be supplied together")
    if args.image_worker is not None and (args.backend != "live" or args.image_matrix is not None):
        raise ValueError("--image-worker requires a live run without --image-matrix")


def _run(args: argparse.Namespace, started_at: datetime) -> int:
    operation_timeout_s: float | None = args.operation_timeout
    timeout_s: float = args.timeout
    if operation_timeout_s is not None:
        if args.backend != "live":
            raise ValueError("--operation-timeout requires --backend live")
        if not isfinite(operation_timeout_s) or operation_timeout_s <= 0:
            raise ValueError("--operation-timeout must be finite and positive")
        if timeout_s < operation_timeout_s:
            timeout_s = operation_timeout_s + 30
            print(
                f"evals: raised per-case --timeout to {timeout_s:g} s for "
                f"--operation-timeout {operation_timeout_s:g} s",
                file=sys.stderr,
            )
    if args.parity:
        if args.backend != "live" or args.models is None:
            raise ValueError("Parity requires --backend live and an explicit --models profile")
        if not is_public_synthetic_set(args.set):
            raise ValueError("Parity requires a named synthetic set")
        if args.image_matrix is not None:
            raise ValueError("Parity requires --image-worker for image generation")
    _validate_image_options(args)

    export_dir, objects_dir = args.background_review_dir, args.objects_dir
    if export_dir is not None and not (
        args.backend == "live" and (args.image_matrix is not None or args.image_worker is not None)
    ):
        raise ValueError("Final background export requires --backend live and an image config")

    runs_dir = (
        _live_destination([args.set], args)
        if args.backend == "live"
        else args.runs_dir or _DEFAULT_RUNS
    )
    if args.backend == "live" and not is_public_synthetic_set(args.set):
        if export_dir is not None:
            export_dir = private_eval_destination(export_dir)
        if objects_dir is not None:
            objects_dir = private_eval_destination(objects_dir)
    eval_set = _load_live_set(args.set) if args.backend == "live" else load_set(args.set)
    eval_set = _select_cases(eval_set, args.case)
    profile_sha256 = None
    if args.backend == "live":
        from content_gen.evals.background_review import BackgroundExport

        registry = ModelRegistry.from_toml(args.models or _DEFAULT_MODELS)
        image, image_worker = _live_images(args)
        require_live_keys(registry, os.environ, image_worker or image)
        if args.parity:
            profile_sha256 = _parity_profile(args, registry, image_worker)
        with TemporaryDirectory(prefix="content-gen-evals-") as workdir:
            export = (
                BackgroundExport(export_dir, Path(workdir), objects_dir=objects_dir)
                if export_dir is not None
                else None
            )
            live = LiveConfig(
                registry,
                os.environ,
                Path(workdir),
                image,
                capture_final_background=export.capture if export is not None else None,
                image_worker=image_worker,
                objects_dir=objects_dir,
                parity=args.parity,
                operation_timeout_s=operation_timeout_s,
            )
            cases = run_set(eval_set, backend="live", timeout_s=timeout_s, live=live)
            if export is not None:
                export.finish(set_name=eval_set.name, started_at=started_at, cases=len(cases))
    else:
        cases = run_set(eval_set, backend="fake", timeout_s=timeout_s)
    report = write_report(
        set_name=eval_set.name,
        backend="parity" if args.parity else args.backend,
        started_at=started_at,
        cases=cases,
        runs_dir=runs_dir,
        profile_sha256=profile_sha256,
        dataset_sha256=eval_set.request_fingerprint(),
        operation_timeout_s=operation_timeout_s,
    )
    print(render_markdown(report), end="")
    if args.parity and (
        any(not case.passed for case in report.cases)
        or any(gate.passed is False for gate in report.gates.values())
    ):
        return 1
    return int(bool(args.fail_on_regression and report.diff and report.diff.regressions))


def _replay(args: argparse.Namespace, started_at: datetime) -> int:
    _validate_image_options(args)
    rules = TypeAdapter(list[JsonValue]).validate_json(args.rules.read_bytes(), strict=True)
    live_backend = args.backend == "live"
    runs_dir = (
        _live_destination([args.set], args) if live_backend else args.runs_dir or _DEFAULT_RUNS
    )
    eval_set = _load_live_set(args.set) if live_backend else load_set(args.set)
    eval_set = _select_cases(eval_set, args.case)
    if live_backend:
        registry = ModelRegistry.from_toml(args.models or _DEFAULT_MODELS)
        image, image_worker = _live_images(args)
        objects_dir = args.objects_dir
        if objects_dir is not None and not is_public_synthetic_set(args.set):
            objects_dir = private_eval_destination(objects_dir)
        with TemporaryDirectory(prefix="content-gen-evals-") as workdir:
            live = LiveConfig(
                registry,
                os.environ,
                Path(workdir),
                image,
                image_worker=image_worker,
                objects_dir=objects_dir,
            )
            report = run_paired(
                eval_set,
                rules,
                backend="live",
                live=live,
                timeout_s=args.timeout,
                voice_margin=args.voice_margin,
            )
    else:
        report = run_paired(eval_set, rules, timeout_s=args.timeout, voice_margin=args.voice_margin)
    print(write_replay(report, started_at=started_at, runs_dir=runs_dir), end="")
    return report.exit_code


def _copywriter(args: argparse.Namespace, started_at: datetime) -> int:
    from content_gen.evals.compare import Budget
    from content_gen.evals.copywriter import run_copywriter

    path = run_copywriter(
        args.set,
        case_ids=args.case,
        model_names=[name.strip() for name in args.models.split(",")],
        matrix_path=args.matrix,
        env=os.environ,
        budget=Budget(max_requests=args.max_requests, max_cost=args.max_cost),
        cache_dir=None if args.no_cache else _CACHE_DIR,
        approved_external_data=args.approved_external_data,
        started_at=started_at,
        runs_dir=args.runs_dir,
    )
    print(path)
    return 0


def _error_message(error: BaseException) -> str:
    cause = (
        error.__cause__
        if isinstance(error.__cause__, (ValidationError, TOMLDecodeError))
        else error
    )
    if isinstance(cause, ValidationError):
        fields = []
        for detail in cause.errors(include_input=False, include_context=False, include_url=False):
            location = detail["loc"]
            if detail["type"] == "extra_forbidden":
                location = (*location[:-1], "<extra field>")
            path = ".".join(map(str, location)) or "configuration"
            fields.append(f"{path}: {detail['type']}")
        return "Invalid configuration\n" + "\n".join(fields)
    if isinstance(cause, TOMLDecodeError):
        return "Invalid TOML configuration"
    if isinstance(error, UnicodeDecodeError):
        return "Configuration must be UTF-8 text"
    if isinstance(error, ModelRegistryError):
        return "models: invalid configuration or missing model credentials"
    return str(error)


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("set")
    parser.add_argument("--backend", choices=("fake", "live"), default="fake")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--case", action="append", help="Select a case ID, repeatable")
    parser.add_argument("--image-matrix", type=Path)
    parser.add_argument("--image-worker", type=Path)
    parser.add_argument("--objects-dir", type=Path)
    parser.add_argument("--approved-external-data", action="store_true")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-case timeout in seconds")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals", description="Content operation evaluations")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run a named set or a JSONL file")
    _add_run_options(run)
    run.add_argument("--parity", action="store_true", help="Evaluate self-hosted serving parity")
    run.add_argument(
        "--background-review-dir",
        type=Path,
        help="Export final backgrounds to a new local directory",
    )
    run.add_argument(
        "--operation-timeout",
        type=float,
        metavar="SECONDS",
        help="Override the operation deadline for live evals",
    )
    run.add_argument("--fail-on-regression", action="store_true")
    replay = commands.add_parser(
        "replay", help="Run paired control and learned-rule treatment arms"
    )
    _add_run_options(replay)
    replay.add_argument(
        "--rules", type=Path, required=True, help="JSON list replacing learned rules"
    )
    replay.add_argument(
        "--voice-margin",
        type=float,
        default=DEFAULT_VOICE_MARGIN,
        help="Allowed C5 voice drop in points (default: %(default)s)",
    )
    compare = commands.add_parser(
        "compare", help="Compare models one role at a time on SovereignEG"
    )
    compare.add_argument("--matrix", type=Path, required=True)
    compare.add_argument("--sets", help="Comma-separated set names or JSONL paths")
    compare.add_argument("--max-cost", type=float, default=50, help="Maximum known cost in EGP")
    compare.add_argument("--max-requests", type=int, default=500)
    compare.add_argument("--no-cache", action="store_true")
    compare.add_argument("--approved-external-data", action="store_true")
    compare.add_argument("--runs-dir", type=Path)
    copywriter = commands.add_parser(
        "copywriter", help="Compare one C3 call with three in parallel"
    )
    copywriter.add_argument("set")
    copywriter.add_argument("--matrix", type=Path, required=True)
    copywriter.add_argument(
        "--models", required=True, help="One to three comma-separated C3 candidates"
    )
    copywriter.add_argument(
        "--case", action="append", default=[], help="Select a case ID, repeatable"
    )
    copywriter.add_argument("--max-cost", type=float, required=True, help="Known spend cap in EGP")
    copywriter.add_argument("--max-requests", type=int, required=True)
    copywriter.add_argument("--approved-external-data", action="store_true")
    copywriter.add_argument("--no-cache", action="store_true")
    copywriter.add_argument("--runs-dir", type=Path)
    review = commands.add_parser(
        "review-backgrounds", help="Score independently reviewed final backgrounds"
    )
    review.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        started_at = datetime.now(UTC)
        if args.command == "replay":
            return _replay(args, started_at)
        if args.command == "compare":
            return _compare(args, started_at)
        if args.command == "copywriter":
            return _copywriter(args, started_at)
        if args.command == "review-backgrounds":
            from content_gen.evals.background_review import review_backgrounds

            report, passed = review_backgrounds(args.directory)
            print(report)
            return int(not passed)
        return _run(args, started_at)
    except (ValueError, OSError, httpx.HTTPError, ModelRegistryError, PromptRegistryError) as exc:
        print(f"evals: {_error_message(exc)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
