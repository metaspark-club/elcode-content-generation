"""Entry point for offline runs and explicit SovereignEG comparisons."""

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from tomllib import TOMLDecodeError

import httpx
from pydantic import ValidationError

from content_gen.evals.report import render_markdown, write_comparison, write_report
from content_gen.evals.runner import LiveConfig, require_live_key, run_set
from content_gen.evals.sets import load_set
from content_gen.ports.registry import ModelRegistry, ModelRegistryError
from content_gen.prompts.registry import PromptRegistryError

_DEFAULT_MODELS = Path("config/models.sovereign.toml")
_DEFAULT_RUNS = Path("evals/runs")
_CACHE_DIR = Path("evals/cache")


def _compare(args: argparse.Namespace, started_at: datetime) -> int:
    from content_gen.evals.compare import Budget, compare_cells, read_matrix, run_live_cell

    require_live_key(os.environ)
    budget = Budget(max_requests=args.max_requests, max_cost=args.max_cost)
    matrix, matrix_hash = read_matrix(args.matrix)
    selected = [name.strip() for name in args.sets.split(",")] if args.sets else matrix.sets
    if not all(selected) or len(set(selected)) != len(selected):
        raise ValueError("Selected sets must be nonempty and unique")
    sets = [load_set(name) for name in selected]
    baseline_path = Path(matrix.baseline)
    baseline = ModelRegistry.from_toml(baseline_path)
    baseline_hash = sha256(baseline_path.read_bytes()).hexdigest()
    result = compare_cells(
        matrix,
        baseline,
        partial(
            run_live_cell,
            sets=sets,
            env=os.environ,
            budget=budget,
            cache_dir=None if args.no_cache else _CACHE_DIR,
        ),
        budget,
    )
    print(
        write_comparison(
            result,
            started_at=started_at,
            runs_dir=args.runs_dir,
            sets=selected,
            matrix_hash=matrix_hash,
            baseline_hash=baseline_hash,
        ),
        end="",
    )
    return 0


def _run(args: argparse.Namespace, started_at: datetime) -> int:
    if args.background_review_dir is not None and not (
        args.backend == "live" and args.image_matrix is not None
    ):
        raise ValueError("Final background export requires --backend live and an image config")
    if args.backend == "live":
        require_live_key(os.environ)
    eval_set = load_set(args.set)
    if args.backend == "live":
        from content_gen.evals.compare import read_image_config

        registry = ModelRegistry.from_toml(args.models)
        image = read_image_config(args.image_matrix) if args.image_matrix else None
        with TemporaryDirectory(prefix="content-gen-evals-") as workdir:
            from content_gen.evals.background_review import BackgroundExport

            export = (
                BackgroundExport(args.background_review_dir, Path(workdir))
                if args.background_review_dir is not None
                else None
            )
            live = LiveConfig(
                registry,
                os.environ,
                Path(workdir),
                image,
                capture_final_background=export.capture if export is not None else None,
            )
            cases = run_set(eval_set, backend="live", timeout_s=args.timeout, live=live)
            if export is not None:
                export.finish(set_name=eval_set.name, started_at=started_at, cases=len(cases))
    else:
        cases = run_set(eval_set, backend="fake", timeout_s=args.timeout)
    report = write_report(
        set_name=eval_set.name,
        backend=args.backend,
        started_at=started_at,
        cases=cases,
        runs_dir=args.runs_dir,
    )
    print(render_markdown(report), end="")
    return int(bool(args.fail_on_regression and report.diff and report.diff.regressions))


def _copywriter(args: argparse.Namespace, started_at: datetime) -> int:
    from content_gen.evals.compare import Budget
    from content_gen.evals.copywriter import run_copywriter

    require_live_key(os.environ)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals", description="Content operation evaluations")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run a named set or a JSONL file")
    run.add_argument("set")
    run.add_argument("--backend", choices=("fake", "live"), default="fake")
    run.add_argument("--models", type=Path, default=_DEFAULT_MODELS)
    run.add_argument("--image-matrix", type=Path)
    run.add_argument(
        "--background-review-dir",
        type=Path,
        help="Export final backgrounds to a new local directory",
    )
    run.add_argument("--runs-dir", type=Path, default=_DEFAULT_RUNS)
    run.add_argument("--timeout", type=float, default=30.0, help="Per-case timeout in seconds")
    run.add_argument("--fail-on-regression", action="store_true")
    compare = commands.add_parser(
        "compare", help="Compare models one role at a time on SovereignEG"
    )
    compare.add_argument("--matrix", type=Path, required=True)
    compare.add_argument("--sets", help="Comma-separated set names or JSONL paths")
    compare.add_argument("--max-cost", type=float, default=50, help="Maximum known cost in EGP")
    compare.add_argument("--max-requests", type=int, default=500)
    compare.add_argument("--no-cache", action="store_true")
    compare.add_argument("--runs-dir", type=Path, default=_DEFAULT_RUNS)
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
