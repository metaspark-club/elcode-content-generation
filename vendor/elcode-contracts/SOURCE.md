# Vendored elcode-contracts

- Source: ELCODE-org/elcode-contracts at commit `6c074673a0734a8e178cb49282930dc70f47a03b` (PR #5 merge, release 0.3.0 before tagging).
- Contents: `python/` (the generated `elcode_contracts` package, from `generated/python`), `schemas/` and `fixtures/`, unchanged.
- Why vendored: the repository is private and this repo's CI has no read token yet. When a token with `Contents: read` exists, replace the path dependency with `git+https://github.com/ELCODE-org/elcode-contracts@v0.3.0#subdirectory=generated/python` (D-17) and keep `schemas/` + `fixtures/` synced from the same tag.
- Never edit these files by hand. Re-sync with `scripts/sync-contracts.sh <rev>`.
