# Vendored elcode-contracts

- Source: ELCODE-org/elcode-contracts at commit `ce6acb6f2954a71a43ae6e45c30f27e9a8f2b033` (tag `v0.5.0`).
- Contents: `python/` (the generated `elcode_contracts` package, from `generated/python`), `schemas/`, `fixtures/` and `templates/`, unchanged.
- Why vendored: the repository is private and this repo's CI has no read token yet. When a token with `Contents: read` exists, replace the path dependency with `git+https://github.com/ELCODE-org/elcode-contracts@v0.5.0#subdirectory=generated/python` (D-17) and keep `schemas/`, `fixtures/` and `templates/` synced from the same tag.
- Never edit these files by hand. Re-sync with `scripts/sync-contracts.sh <rev>`.
