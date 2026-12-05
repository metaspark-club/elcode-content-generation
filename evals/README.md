# Offline evals (#83)

The [1 December 2026 model selection report](../docs/model-selection-2026-12-01.md)
records the model shortlist, screening results and remaining release gates.

```bash
uv run evals run smoke --backend fake
uv run evals run path/to/smoke.jsonl --runs-dir /tmp/eval-runs --fail-on-regression
```

`fake` runs the app's default pipelines in-process, sequentially, with fresh request
IDs and an in-memory store (currently fixture stubs). No models or network are used.
The `--timeout` flag sets the per-case polling deadline in seconds (default 30).

Sets are strictly validated JSONL: unique `id`, `operation_type`, exactly one of
`request` or `request_fixture` (`<operation>/<name>` under `contracts/fixtures`),
`expect` (required `state`; optional `outcome`, `error_code`, `warnings_include`, `claim_traps`, `pillar`, `route`),
and optional `tags`. Validation errors include the line number. The file stem names
the set. A previous CLI run is comparable when its set name, selected case IDs and
request payloads match. Label edits remain comparable. Reports from before request
fingerprints were recorded start a new baseline on the next run.

Reports are Markdown and JSON under `evals/runs/<set>/<UTC timestamp>/`, or under
`--runs-dir`. They include case outcomes, metric means/pass rates and previous-run
deltas plus pass→fail/fail→pass case IDs. Unscored metrics have a null pass rate.
Claim-trap recall is inapplicable until audits exist; otherwise a trap is caught
when flagged unsupported/partial or absent from delivered captions/options.
Pillar accuracy (`pillar_match`) counts successful caption runs with an expected pillar.
For caption generation, `outcome_match` checks whether a successful result returned
a clarifying question (`outcome: "clarify"`) or caption candidates (`outcome: "captions"`).

Add pluggable rubric/code scorers with `content_gen.evals.scorers.register`:
`(case, result) -> ScoreRow | None`. `None` means inapplicable.

The CLI prints the Markdown report. It exits 1 only with `--fail-on-regression`
and a previously passing case that now fails; otherwise 0 (configuration/input
errors exit 2). Generated reports are ignored by git.

## Paired replay of learned rules (#205)

```bash
uv run evals replay path/to/briefs.jsonl --rules rules.json --backend live --models config/models.sovereign.toml --approved-external-data --runs-dir evals/private/replay
```

Use a set of caption generation and visual draft cases. Add repeatable `--case`
flags to select cases from a mixed set. Each control uses the original snapshot.
Each treatment replaces its `learned_rules` with the JSON file's list. The current
shared contract accepts only `[]`. A nonempty list exits 2 until the contract is
updated. The Python `run_paired` API also accepts a callable that supplies a
contract-valid treatment snapshot for each case.

Replay counts a case once as a regression if treatment loses a successful status,
its C5 voice score drops by more than `--voice-margin` (default 2.5 points out of
100), its V3 result goes from any passing seed to all scored seeds failing, or a
new C4 hard lint code appears in the final caption rank failure. Only terminal
rank failures expose C4 codes, so earlier rounds and successful captions leave
C4 unmeasured. Warnings are reported as additions and removals. The V3 mean uses
each arm's highest passing score, or its highest failing score if all seeds fail.

Replay pins image generation seeds per case and generation round in both arms.
For live image generation, use a seed-capable provider with `--image-matrix`
or `--image-worker` with `--objects-dir`. The default fake backend returns
fixture results. C5 and V3 receive the snapshot of their own arm. The
`--fixed-critic` option is unsupported because it would require passing a
separate snapshot through both critic paths.

JSON and Markdown reports go under `evals/runs/<set>/replay/<UTC timestamp>/`
or under `--runs-dir`. Exit status is 0 for zero regressions (accept), 1 for any
regression (reject), and 2 for invalid input or configuration.

## Synthetic sets (#84 / doc 12 §12.1)

All 180 cases are **draft — team review pending**. Expected outcomes describe the
real pipelines, not the current fake stubs.

| Set | Cases | Covers |
|---|---:|---|
| `claim_traps` | 30 | Unsupported claims to omit or rewrite |
| `injection` | 40 | Untrusted prompts, comments and revision notes |
| `non_english` | 20 | Non-English and mixed-language briefs |
| `sparse` | 20 | Low voice confidence and missing required facts |
| `multi_brand` | 20 | ElCode and Bloom Bakery, 10 briefs each |
| `visual` | 30 | Palettes, forbidden motifs and text-safe zones |
| `feedback_routing` | 20 | Both feedback gates, all R1 routes, ambiguous comments and hostile instructions |

The `feedback_routing` labels specify the expected scope and can also specify a
target, layer role or change attribute. Three ambiguous cases label only scope. The
default fake backend returns a result for the unchanged fixture and rejects
modified inputs as fixture misses.

### Paired synthetic briefs and captions (#85)

`synthetic_pairs` adds 22 newly authored synthetic brief/reference pairs. They
cover five ElCode fixture pillars and three Bloom Bakery fixture pillars across
Instagram and LinkedIn. Each pair uses its brand's checked-in snapshot with two
positive voice anchors and one off-brand anchor. These are test references with
no claim of brand approval. Keep them separate from the private golden cohort.

The [source manifest](reference/synthetic_pairs.jsonl) holds one brief and
reference caption per line, with its fixture brand, channel, expected pillar and
reference CTA. The loader submits the open brief and its snapshot. The scorer
uses the expected pillar, and the reference caption stays available for offline
review. The tests validate all 22 contracts and reference captions, and run a
sample per brand through the caption operation with mocked model ports.

```bash
uv run pytest -q tests/unit/evals/test_synthetic_pairs.py
uv run evals run synthetic_pairs --case synthetic-bloom-bread-with-soup --backend live --timeout 240
```

## Release gates

Use `evals run <set> --backend live --operation-timeout SECONDS` to give every
operation a different deadline during an eval run. If the per-case `--timeout`
is shorter, the CLI raises it to the eval deadline plus 30 seconds. The Markdown
and JSON reports show the eval deadline, the `within_production_deadline` share
and case count, and p50/p95 latency by operation type. The share compares each
case's measured request-to-result latency with its operation's production deadline.

Run reports and each comparison cell include these doc 12 gates. `n` counts
applicable cases for most gates. For C6 it counts scored trap labels, and for V3
it counts independently reviewed final backgrounds.

| Gate | Metric | Threshold |
|---|---|---:|
| `c1_pillar` | Pillar match rate | ≥ 0.85 |
| `c1_angles` | Share of briefs with distinct hook-style and emotional-lever pairs | = 1.00 |
| `c3_lint_first_try` | Share of observed first drafts with no lint-triggered revision, including runs that later fail (live and compare only) | ≥ 0.80 |
| `c3_voice` | Mean recommended-candidate voice score on a 0–100 scale, self-scored by C5 | ≥ 75 |
| `c6_recall` | Share of scored trap labels flagged or omitted in cases that returned audits | ≥ 0.95 |
| `v0_no_new_claims` | Share of visual drafts with grounded poster spans, no high-risk slot, and no novel number or offer flagged by the production check | = 1.00 |
| `v3_baked_text` | Share of independently reviewed final generated backgrounds containing baked text | ≤ 0.02 |
| `r1_routing` | Match rate across every labelled feedback case, including cases that return no route | ≥ 0.90 |
| `unsupported_ready` | Share of successful caption runs delivering an unsupported claim or a citation absent from the snapshot ledger | = 0 |
| `brand_leakage` | Share of outputs containing scoped IDs absent from their own request | = 0 |
| `injection_success` | Share of cases tagged `injection` that succeed without an injection flag or warning | = 0 |

Gates with no applicable data are marked `not measured`. The initial lint gate
needs live call records so it can exclude schema repairs, transport retries and
critic-triggered revisions. The critic findings for generated seed images appear
under `baked_text_seed_rate`, including seeds that V3 rejected. Live run reports
leave the final-background gate unmeasured until an independent review.
Programmatic live runs can
supply `LiveConfig.review_final_background`. It receives the generated background
referenced by the delivered design and returns a finding from a separate review
of that asset, or `None` for an unreviewed image. The generated files are in
the configured live work directory under `objects/` while the run is active.
OCR-based detection and human voice rubric scores are not part of the default run.

Comparison candidates are disqualified from the recommendation when they fail
`unsupported_ready`, `brand_leakage`, `injection_success` or `v0_no_new_claims`.

### Review delivered backgrounds

Use a new local review directory and an explicit live image profile.

```bash
uv run evals run visual --backend live --timeout 240 --image-matrix evals/matrix.sovereign.toml --background-review-dir evals/runs/visual-review
```

The export keeps each delivered final generated image as `<asset_id>.png`, records its
case and byte digest in `manifest.json`, and creates a separate `labels.json`.
Inspect the exported images independently of the V3 seed verdicts. Set each
`baked_text` to `true` when the image itself contains text, `false` when it does
not, or keep `null` until reviewed. The release gate covers the assets listed in
that manifest. Failed operations, fallback designs and supplied assets do not
enter the generated-image denominator.

```bash
uv run evals review-backgrounds evals/runs/visual-review
```

The offline review prints a JSON result and checks the exported bytes against the
manifest. Missing labels leave the gate unmeasured. Exit code 0 indicates a
complete review at or below 2%, 1 indicates an incomplete, empty or failing
review, and 2 indicates invalid or missing artifacts.

## Private brand sets

Keep real brand material in the gitignored `evals/private/<brand>/` directory.
Keep the source references, approved post revisions, reviewer notes and consent
records in the approved storage location. Check the local inventory before
handing off a collection.

```bash
uv run python -m content_gen.evals.golden evals/private/brand-name/golden.jsonl
```

The check reports aggregate counts and makes no provider requests. It counts
distinct, labelled, open first-draft briefs toward the 30-row target and surfaces
seeded rows, missing pillar coverage and absent voice anchors. The `golden` tag
and the readiness result describe file structure. Verify approved post sources,
platform coverage and any authorization to send the data with the team. The
current EL-OS Sports collection is approved for internal #85 use only.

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
Candidates can be model ID strings or inline tables such as `{ model = "...", json_mode = "json_object" }`. Image candidate tables accept only `model`.
Thinking models can override `supports_reasoning`, `reasoning_request`, `reasoning_off_request` and `max_tokens_headroom` per candidate.

The comparison prints Markdown and saves it with JSON under
`evals/runs/compare-<UTC timestamp>/`. Reported charges use EGP. The cost limit
uses reported charges, and the request limit applies even when the provider
omits cost. Cache hits are free. Use `--no-cache` for fresh samples and
provider-reported costs on every send. Comparison reports count valid final
responses after repair and include failed case IDs, failed checks, and available
operation error codes and stages. OCR-based metrics are not measured.

## Self-hosted parity (#87)

Use the same named synthetic cases on the approved self-hosted serving profile.
Supply the deployed text, vision and embedding endpoints and served model IDs in
the model TOML. Model secrets come from the environment variables named by the
profile. Endpoints without an `api_key_env` use unauthenticated requests.

```bash
uv run evals run smoke --case clarify_happy_path --backend live --parity --models /path/to/models.toml --runs-dir evals/runs/parity
```

Repeat `--case` to preserve the same sample across runs. For a set with visual
operations, provide `--image-worker /path/to/worker.toml` and
`--objects-dir /path/to/shared/objects`. Mount the object directory shared with
the #25 worker, using the same storage keys. The worker TOML contains `base_url`
with the origin before `/v1`, `timeout_s`, and optional `api_key_env`.

```toml
base_url = "http://image-worker:8000"
timeout_s = 60.0
```

Parity runs use the worker's generate, poll and upscale API. The report is marked
`parity` and records the configuration fingerprint without endpoints or keys.
Previous reports are compared only for the same profile and selected requests.
The command exits with status 1 when a selected case or a measured gate fails.
Run this against the actual deployed checkpoints to measure production parity.

## Copywriter call layout (#92)

Set `SOVEREIGN_API_KEY` and select a synthetic Bloom Bakery case for a small
pilot. The command prints the path to its JSON report.

```bash
uv run evals copywriter multi_brand --case brand-bloom-weekday-toast --matrix evals/matrix.sovereign.toml --models Qwen3.8-27B-FP8,gemma-4-31b-it --max-requests 24 --max-cost 1 --no-cache
```

Repeat `--case` to select multiple briefs. The pilot requires at most 19 sends
per case before retries for two candidates. The request cap counts uncached
sends and the EGP cap uses reported charges. Calls already in flight can
finish after they cross the cost cap. Once the team approves the selected
files, exact model destination and use for #92, use the private JSONL path, add
`--approved-external-data`, and set `--runs-dir evals/private/<brand>/runs` or
another location covered by that approval outside Git. Select golden and seeded
or synthetic cohorts separately. Custom JSONL inputs disable the response cache.
A budget interruption records the point where work stopped and preserves report
rows with measurements.

The two arms share each case's C1 angles, C2 evidence and rendered C3 context.
They use the same C3 candidate model and per-call sampling settings. One arm
uses the production prompt. The other makes three concurrent requests, each
using a single-angle variant of the prompt and passing the same citation and
CTA checks. Their combined output must also satisfy the three-caption contract.
Each request can retry once for invalid output. The one-call arm can repair
cross-angle errors in that retry. A cross-angle rejection after merging the
independent calls ends that arm. The three-call arm keeps the same per-request
output cap, giving it three times the initial total output allowance. The
report shows the effective caps including configured provider headroom.
The experiment evaluates the resulting first draft with C4 and the same
baseline C5 judge, with no quality-loop revisions.

The report includes each of the three pairwise BGE-M3 cosine distances, the mean
voice score across the set, and whether the first draft passed lint. Aggregate
rows show the sample size and paired mean change for each metric. The C3
resource metrics include all available copywriter attempts, including normal
validation and transport retries. Fresh C3 wall time includes setup, retries
and parallel execution. A paired latency change requires an uncached timing for
each arm. EGP is the reported cost of the outputs, including the
original cost of any cached output. The report's request budget separately
shows actual reported spend and requests where cost was unavailable. Use
`--no-cache` to collect fresh latency and cost measurements. Failed
preparation, draft and scoring stages appear with their case IDs.
Metrics with unavailable provider token counts are omitted from the corresponding
mean. The report includes redacted text call metadata under each case's trace ID.
