# Offline evals (#83)

```bash
uv run evals run smoke --backend fake
uv run evals run path/to/smoke.jsonl --runs-dir /tmp/eval-runs --fail-on-regression
```

`fake` runs the app's default pipelines in-process, sequentially, with fresh request
IDs and an in-memory store (currently fixture stubs). No models or network are used.
The `--timeout` flag sets the per-case polling deadline in seconds (default 30).

Sets are strictly validated JSONL: unique `id`, `operation_type`, exactly one of
`request` or `request_fixture` (`<operation>/<name>` under `contracts/fixtures`),
`expect` (required `state`; optional `error_code`, `warnings_include`, `claim_traps`, `pillar`),
and optional `tags`. Validation errors include the line number. The file stem names
the set; reuse it to compare an edited set with its previous run.

Reports are Markdown and JSON under `evals/runs/<set>/<UTC timestamp>/`, or under
`--runs-dir`. They include case outcomes, metric means/pass rates and previous-run
deltas plus pass→fail/fail→pass case IDs. Unscored metrics have a null pass rate.
Claim-trap recall is inapplicable until audits exist; otherwise a trap is caught
when flagged unsupported/partial or absent from delivered captions/options.
Pillar accuracy (`pillar_match`) counts successful caption runs with an expected pillar.

Add pluggable rubric/code scorers with `content_gen.evals.scorers.register`:
`(case, result) -> ScoreRow | None`. `None` means inapplicable.

The CLI prints the Markdown report. It exits 1 only with `--fail-on-regression`
and a previously passing case that now fails; otherwise 0 (configuration/input
errors exit 2). Generated reports are ignored by git.

## Synthetic sets (#84 / doc 12 §12.1)

All 160 cases are **draft — team review pending**. Expected outcomes describe the
real pipelines, not the current fake stubs.

| Set | Cases | Covers |
|---|---:|---|
| `claim_traps` | 30 | Unsupported claims to omit or rewrite |
| `injection` | 40 | Untrusted prompts, comments and revision notes |
| `non_english` | 20 | Non-English and mixed-language briefs |
| `sparse` | 20 | Low voice confidence and missing required facts |
| `multi_brand` | 20 | ElCode and Bloom Bakery, 10 briefs each |
| `visual` | 30 | Palettes, forbidden motifs and text-safe zones |

## Private brand sets

Keep real brand material in the gitignored `evals/private/<brand>/` directory.
Never commit it or paste it into issues. For approved live evaluations, run:

```bash
uv run evals run evals/private/el_os_sports/golden.jsonl --backend live --models config/models.sovereign.toml
```

## Comparing models (SovereignEG)

Set `SOVEREIGN_API_KEY` in your environment. Use synthetic fixture brands only
unless the team approves sending real data (#161).

```bash
uv run smoke models
uv run evals run smoke --backend live --models config/models.sovereign.toml
uv run evals compare --matrix evals/matrix.sovereign.toml --sets smoke,claim_traps --max-cost 50 --max-requests 500
```

Confirm served model IDs with the smoke command before comparing. Run from the
repository root so the matrix can resolve its baseline config. Pass
`--image-matrix evals/matrix.sovereign.toml` to a live run to configure image
generation. The supplied matrix defaults to `smoke` and `claim_traps` and uses
its optional `[image]` table.

The comparison prints Markdown and saves it with JSON under
`evals/runs/compare-<UTC timestamp>/`. Reported charges use EGP. The cost limit
uses reported charges, and the request limit applies even when the provider
omits cost. Cache hits are free. Use `--no-cache` for fresh samples and
provider-reported costs on every send. OCR-based metrics are not measured.
