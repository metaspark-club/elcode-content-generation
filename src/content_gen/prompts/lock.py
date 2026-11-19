"""Check or update the checked-in prompt content hashes."""

import argparse
import json
import sys

from content_gen.prompts.registry import (
    DEFAULT_LIBRARY_DIR,
    DEFAULT_LOCK_PATH,
    DEFAULT_SCHEMAS_DIR,
    PromptRegistry,
    PromptRegistryError,
    check_lock,
    compute_lock,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the lock (default)")
    mode.add_argument("--update", action="store_true", help="update the lock entries")
    args = parser.parse_args()

    try:
        if args.update:
            registry = PromptRegistry.load(DEFAULT_LIBRARY_DIR, DEFAULT_SCHEMAS_DIR)
            current = {ref: registry.resolve(ref).content_hash for ref in registry.refs()}
            check_lock(DEFAULT_LOCK_PATH, current, updating=True)
            DEFAULT_LOCK_PATH.write_text(
                json.dumps(current, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
        else:
            check_lock(DEFAULT_LOCK_PATH, compute_lock(DEFAULT_LIBRARY_DIR))
    except (PromptRegistryError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
