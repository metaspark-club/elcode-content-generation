"""Aggregate pilot outcomes from a local export of app-owned post events (#87)."""

import argparse
import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, median

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError


class PilotPost(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    post_id: str = Field(min_length=1)
    submitted_at: AwareDatetime
    approved_at: AwareDatetime | None = None
    revision_requested_at: list[AwareDatetime] = Field(default_factory=list)


def read_posts(path: Path) -> list[PilotPost]:
    posts: list[PilotPost] = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                post = PilotPost.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"Invalid pilot export row {number}") from exc
            posts.append(post)
    return posts


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": fmean(values) if values else None,
        "median": median(values) if values else None,
    }


def summarize_pilot(posts: Iterable[PilotPost], cutoff: datetime) -> dict[str, object]:
    if cutoff.utcoffset() is None:
        raise ValueError("The pilot cutoff must include a timezone")
    seen: set[str] = set()
    times: list[float] = []
    rounds: list[float] = []
    approved_rounds: list[float] = []
    after_cutoff = 0
    for row, post in enumerate(posts, 1):
        if post.post_id in seen or not post.post_id.strip():
            raise ValueError(f"Duplicate or blank post ID in pilot row {row}")
        seen.add(post.post_id)
        revisions = post.revision_requested_at
        if any(at < post.submitted_at for at in revisions) or (
            post.approved_at is not None and post.approved_at < post.submitted_at
        ):
            raise ValueError(f"Event precedes submission in pilot row {row}")
        if post.submitted_at > cutoff:
            after_cutoff += 1
            continue
        approved = post.approved_at
        if approved is None or approved > cutoff:
            rounds.append(float(sum(at <= cutoff for at in revisions)))
        else:
            times.append((approved - post.submitted_at).total_seconds())
            count = float(sum(at <= approved for at in revisions))
            rounds.append(count)
            approved_rounds.append(count)
    return {
        "cutoff": cutoff.astimezone(UTC).isoformat(),
        "posts": len(rounds),
        "approved": len(times),
        "pending_at_cutoff": len(rounds) - len(times),
        "submitted_after_cutoff": after_cutoff,
        "approval_rate": len(times) / len(rounds) if rounds else None,
        "time_to_approval_seconds": _distribution(times),
        "revision_rounds": _distribution(rounds),
        "revision_rounds_for_approved": _distribution(approved_rounds),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--cutoff", required=True, help="ISO 8601 observation end with timezone")
    args = parser.parse_args(argv)
    try:
        cutoff = datetime.fromisoformat(args.cutoff)
    except ValueError:
        parser.error("the cutoff must be an ISO 8601 timestamp with timezone")
    try:
        report = summarize_pilot(read_posts(args.export), cutoff)
    except OSError:
        parser.error("could not read the pilot export")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
