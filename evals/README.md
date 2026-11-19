# Offline evals (#83)

```bash
uv run evals run smoke --backend fake
uv run evals run path/to/smoke.jsonl --runs-dir /tmp/eval-runs --fail-on-regression
```

`fake` runs the app's default pipelines in-process, sequentially, with fresh request
IDs and an in-memory store (currently fixture stubs). No models or network are used.
`vllm` exits 2 until #9 / ModelRegistry configures it. `--timeout` sets the per-case
polling deadline in seconds (default 30).

Sets are strictly validated JSONL: unique `id`, `operation_type`, exactly one of
`request` or `request_fixture` (`<operation>/<name>` under `contracts/fixtures`),
`expect` (required `status`; optional `error_code`, `warnings_include`, `claim_traps`),
and optional `tags`. Validation errors include the line number. The file stem names
the set; reuse it to compare an edited set with its previous run.

Reports are Markdown and JSON under `evals/runs/<set>/<UTC timestamp>/`, or under
`--runs-dir`. They include case outcomes, metric means/pass rates and previous-run
deltas plus pass→fail/fail→pass case IDs. Unscored metrics have a null pass rate.
Claim-trap recall is inapplicable until audits exist; otherwise a trap is caught
when flagged unsupported/partial or absent from delivered captions/options.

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
