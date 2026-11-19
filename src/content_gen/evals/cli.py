"""Entry point for ``uv run evals run <set> --backend fake|vllm``."""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from content_gen.evals.report import render_markdown, write_report
from content_gen.evals.runner import VLLM_UNCONFIGURED, run_set
from content_gen.evals.sets import load_set


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals", description="Offline operation evaluations")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run a named set or a JSONL file")
    run.add_argument("set")
    run.add_argument("--backend", choices=("fake", "vllm"), default="fake")
    run.add_argument("--runs-dir", type=Path, default=Path("evals/runs"))
    run.add_argument("--timeout", type=float, default=30.0, help="Per-case timeout in seconds")
    run.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args(argv)
    if args.backend == "vllm":
        print(VLLM_UNCONFIGURED, file=sys.stderr)
        return 2
    try:
        eval_set = load_set(args.set)
        started_at = datetime.now(UTC)
        cases = run_set(eval_set, backend=args.backend, timeout_s=args.timeout)
        report = write_report(
            set_name=eval_set.name,
            backend=args.backend,
            started_at=started_at,
            cases=cases,
            runs_dir=args.runs_dir,
        )
    except (ValueError, OSError, httpx.HTTPError) as exc:
        print(f"evals: {exc}", file=sys.stderr)
        return 2
    print(render_markdown(report), end="")
    return int(bool(args.fail_on_regression and report.diff and report.diff.regressions))


if __name__ == "__main__":
    sys.exit(main())
