# Vendored elcode-contracts

- Source: ELCODE-org/elcode-contracts at commit `fb1f4f3349b08e6d14838511dc3dc8aeaea2cf87` (tag `v0.3.0`).
- Contents: `python/` (the generated `elcode_contracts` package, from `generated/python`), `schemas/` and `fixtures/`, unchanged.
- Why vendored: the repository is private and this repo's CI has no read token yet. When a token with `Contents: read` exists, replace the path dependency with `git+https://github.com/ELCODE-org/elcode-contracts@v0.3.0#subdirectory=generated/python` (D-17) and keep `schemas/` + `fixtures/` synced from the same tag.
- Never edit these files by hand. Re-sync with `scripts/sync-contracts.sh <rev>`.
