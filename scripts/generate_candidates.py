"""Generate offline retrieval fixtures: uv run python scripts/generate_candidates.py ..."""

import argparse
import json
from pathlib import Path
from typing import cast

from content_gen.fixtures.candidates import generate_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapshot_path = cast(Path, args.snapshot)
    brief = cast(str, args.brief)
    output_path = cast(Path, args.out)
    payload: object = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Snapshot must be a JSON object")
    snapshot = cast(dict[str, object], payload)
    result = {"brief": brief, "retrieval_candidates": generate_candidates(snapshot, brief)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
