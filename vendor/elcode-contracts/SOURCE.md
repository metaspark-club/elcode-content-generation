# Vendored elcode-contracts

- Source: ELCODE-org/elcode-contracts at commit `8ecdb9440a904dcff855a822d02787aa39166304` (version `0.6.0`, branch `task/MI-081-cutout`).
- Contents: `python/` (the generated `elcode_contracts` package, from `generated/python`), `schemas/`, `fixtures/` and `templates/`, unchanged.
- Why vendored: the repository is private and this repo's CI has no read token yet. When a token with `Contents: read` exists, replace the path dependency with `git+https://github.com/ELCODE-org/elcode-contracts@8ecdb9440a904dcff855a822d02787aa39166304#subdirectory=generated/python` (D-17) and keep `schemas/`, `fixtures/` and `templates/` synced from the same revision.
- Never edit these files by hand. Re-sync with `scripts/sync-contracts.sh <rev>`.
