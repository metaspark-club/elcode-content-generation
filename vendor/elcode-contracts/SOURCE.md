# Vendored elcode-contracts

- Source: ELCODE-org/elcode-contracts at commit `2ef1749dedf84eb5ccbe0c163dbf1bca4de9c00f` (tag `v0.3.0`).
- Contents: `python/` (the generated `elcode_contracts` package, from `generated/python`), `schemas/` and `fixtures/`, unchanged.
- Why vendored: the repository is private and this repo's CI has no read token yet. When a token with `Contents: read` exists, replace the path dependency with `git+https://github.com/ELCODE-org/elcode-contracts@v0.3.0#subdirectory=generated/python` (D-17) and keep `schemas/` + `fixtures/` synced from the same tag.
- Never edit these files by hand. Re-sync with `scripts/sync-contracts.sh <rev>`.
