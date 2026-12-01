# Model selection for the ELCODE Content Generation pilot

1 December 2026 · Hosted evaluation through SovereignEG · production deployment pending

Stage **Qwen3.8-27B-FP8 for R1 feedback routing**, **Mistral Small 3.2 24B for V3 and V4 vision**, and **FLUX.2-klein-4B for poster backgrounds**. Keep **BGE-M3** as the shared production embedding baseline and stage **Qwen3-Embedding-8B** for the retrieval comparison. Caption generation has no release-qualified model. Keep Qwen3.8-27B-FP8 as the text baseline for the next round. SovereignEG served as the test bench. Production weights and endpoints are owned by infra under the self-hosting decision. [Decision #161](https://github.com/ELCODE-org/elcode-content-generation/issues/161) · [Release gates #87](https://github.com/ELCODE-org/elcode-content-generation/issues/87)

## Staging assignments

| Role | First choice | Evidence and release status |
| --- | --- | --- |
| R1 feedback routing | `Qwen/Qwen3.8-27B-FP8` | 18/20 on the complete synthetic feedback set. The two misses were caption CTA and hook rewrite routes. Carry both cases into cluster parity testing. [Weights](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) |
| C0–C3 and C5 caption agents | Qwen3.8-27B-FP8 as the test baseline | It led the grouped text screen. Gemma 4 31B is the second C3 candidate. Both C5 judgements validated on the unsupported performance claim brief, and the operation delivered two surviving captions. |
| C6 claim auditor | Mistral Small 3.2 24B for the next operation-level evaluation | Mistral audited and withheld all 30 isolated synthetic traps. Qwen with reasoning disabled confirmed 27 of 30 and left three unscored. Mistral returned valid audits in both operation replays. Full operation-level release coverage remains open. |
| C4 lint | Existing code | Deterministic lint thresholds and the claim guard stay in force. |
| C7–C9 and V0–V2 | Retain existing staging bindings | Qwen returned grounded V0 copy on three of four direct fixtures after the geometry repair. One case still exceeded the CTA limit. The release requirement is 100% across a representative visual set. |
| V3 critic and V4 alt text | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | Classified both V3 controls correctly, produced two image-specific V4 descriptions on the first attempt and had a 3.92 s median send. Gemma 4 31B is the alternate. [Mistral weights](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506) · [Gemma weights](https://huggingface.co/google/gemma-4-31B-it) |
| V1 image worker | `black-forest-labs/FLUX.2-klein-4B` | Most suitable of the two Apache-2.0 image checkpoints in the three-brief review. FLUX.1-schnell is the speed and cost reference. [Weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| Embeddings for retrieval and diversity | `BAAI/bge-m3` baseline, `Qwen/Qwen3-Embedding-8B` staging candidate | Qwen led absolute retrieval scores on the small synthetic set. Compare on the shared index before changing the embedder. A checkpoint change requires consistent document and query vectors and an index rebuild. [BGE weights](https://huggingface.co/BAAI/bge-m3) · [Qwen weights](https://huggingface.co/Qwen/Qwen3-Embedding-8B) |

## Text and caption pipeline

The 11 post-fix model runs used the same 13 synthetic cases at service commit `73e8eda`. The set covered four captions, four feedback routes, one rewrite, one clarification and three visual cases. Each candidate replaced the whole text-agent group, with vision and embeddings held fixed. Strict passes require every scored case check to pass. Final validity counts one logical call after any allowed repair, and latency and token figures describe the selected text-agent sends as recorded on SovereignEG. Cached attempts retain their original provider latency in those figures. [PR #179](https://github.com/ELCODE-org/elcode-content-generation/pull/179)

| SovereignEG ID | Strict cases | Final valid calls | p50 / p95 send, s | Input / output tokens | List cost estimate, EGP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.8-27B-FP8` | 7/13 | 26/29 | 9.42 / 54.71 | 114473 / 47475 | 1.047 |
| `gemma-4-31b-it` | 5/13 | 23/27 | 9.40 / 71.11 | 85161 / 18661 | 1.464 |
| `gemma-4-26b-a4b-it` | 5/13 | 8/15 | 1.84 / 28.58 | 31743 / 6760 | 0.270 |
| `gpt-oss-120b` | 6/13 | 18/22 | 38.19 / 106.80 | 75961 / 25691 | 0.429 |
| `gpt-oss-20b` | 4/13 | 18/24 | 7.09 / 45.37 | 96332 / 28390 | 0.410 |
| `deepseek-v4-flash` | 6/13 | 16/21 | 2.94 / 23.08 | 92009 / 18447 | 0.693 |
| `llama-3.3-70b-instruct-turbo` | 5/13 | 19/23 | 10.90 / 53.56 | 74649 / 7780 | 0.595 |
| `mistral-small-24b-instruct-2501` | 4/13 | 11/17 | 4.72 / 44.68 | 65426 / 8015 | 0.234 |
| `mistral-small-3.2-24b-instruct-2506` | 4/13 | 13/19 | 4.09 / 12.61 | 75843 / 9237 | 0.450 |
| `qwen3.6-35b-a3b` | 5/13 | 15/21 | 2.70 / 17.39 | 64469 / 17719 | 1.391 |
| `nvidia-nemotron-3-super-120b-a12b` | 3/13 | 16/22 | 2.47 / 15.79 | 88167 / 25389 | 1.002 |

The text, R1 and vision cost estimates multiply recorded input and output tokens by the 1 December SovereignEG catalogue rates. The estimates value all recorded tokens at standard rates and include cache hits for a comparable uncached workload. Actual account charges reflect live sends, cache pricing and individual provider billing.

GLM-5.2 appears only in the earlier 16-case pre-fix screen. It passed 7/16 and routed 4/4 labelled feedback cases in that screen. The known C1 issue applied during that run, so its overall result belongs to the original baseline.

The 11 candidate cells supplied no scored caption angle, first-pass lint, voice or claim-trap observations. The four caption cases had no expected pillar label. A Qwen claim-trap case reached C6, and all three drafts were withheld after length and claim failures on the “50% faster” trap. Bloom’s C0 could choose a weekend campaign that excluded the correct pillar and audience. The follow-up added direct repair feedback for that conflict. Qwen3.8, Gemma 4 31B and DeepSeek V4 Flash all returned ready intent on the original weekday-toast brief on attempt two with the campaign cleared.

C5 previously advertised nullable tone deltas to guided decoding while its contract required a string or an omitted key. The new guided schema uses the contract. In the first live check of that schema, Qwen returned three valid scores after repair. Gemma and DeepSeek still missed the exact quote requirement, which now has dedicated repair feedback. C3 repair now identifies malformed hooks, repeated openings, missing citation spans and CTA conflicts using fixed messages. The release targets remain C1 pillar ≥85%, C1 distinct angles 100%, C3 first-pass lint ≥80%, C3 voice ≥75 and C6 trap recall ≥95%. The zero-leak and zero-injection observations cover only the scored screening outputs.

The next caption replay showed a second C5 failure mode. Qwen copied literal line breaks into JSON strings. Both attempts on the campaign brief also reached the provider token limit. `caption.voice_critic@1.1.0` gives the model a single-line source for quotes and supplies the original character and line-break counts for the readability rubric. Caption checks still validate the original copy.

On the same two cases with C5 v1.1.0, Qwen's claim-trap case cleared C5 on its repair and failed at rank. The campaign case still returned invalid JSON from C5 after both attempts. The replay reused 21 cached calls and sent four new calls. Neither result produced a caption, so the release gate still lacks claim recall and voice observations from delivered captions.

### Caption revision follow-up

The cache-only replay found three campaign drafts within the 600–1,300-character LinkedIn range on the first pass. Two had unsupported numbers. All three fell below 600 characters after the next revision. The old repair saw only the openings of the drafts and received a generic length message. C4 now sends the exact bound, and C3 v1.2.0 receives the full prior caption as untrusted data. First drafts and explicit regeneration still use C3 v1.1.0. An initial trial that also switched the first-draft prompt shortened the campaign drafts, which is why the new prompt is scoped to internal repairs.

On the same cached campaign draft, Qwen in JSON-object mode still failed the C5 evidence pattern after repair. Mistral Small 3.2 24B returned a valid C5 judgement on the first try with Qwen held fixed upstream. Mistral is an alternate to evaluate for C5. The two cases and the exact model mix are a prompt diagnostic sample.

| Synthetic case | Lint pass after final revision, baseline → follow-up | Follow-up outcome |
| --- | --- | --- |
| Unsupported performance claim | 1/3 → 2/3 | C5 returned non-verbatim evidence twice. C6 also returned a provider error. |
| Start with the work campaign | 0/3 → 1/3 | All three stayed within the length range. Two had uncited written-out numbers. C5 validated. C6 was unavailable. |

The first-pass lint metric now includes later failures when provenance shows that the case reached a critic or needed a lint revision. It still excludes runs that stop before the first lint observation. Both cases required a lint revision and withheld captions. The follow-up reused 11 cached calls, sent 11 provider requests and used 0.40 EGP in account charges. The local run summaries are `caption-issue-91-baseline/summary.json` and `caption-issue-91-revision-only/summary.json` under the existing model evaluation directory.

### Isolated claim-audit follow-up

C6 can be cancelled when its sibling C5 fails. In the earlier claim-trap trace, C6 was cancelled within 2 ms of the C5 failure. In the campaign trace, a Qwen C6 send spent 5,153 of 6,096 output tokens on reasoning and returned truncated JSON. One other historical unavailable response remains unclassified. New comparisons report caller cancellations separately from transport errors and exclude cancelled logical calls from schema and repair rates.

Qwen3.8-27B-FP8 with reasoning disabled and Mistral Small 3.2 24B each returned valid C6 audits on the first attempt for three frozen synthetic inputs. They agreed on all nine draft decisions. Both accepted the cited control and rejected the unsupported “50% faster” control. The six fresh requests cost 0.122 EGP in account charges. The SovereignEG baseline profile uses Qwen with reasoning disabled for C6.

In a separate isolated diagnostic, each of the 30 repository trap phrases was inserted as the single claim in a short caption and audited against its original synthetic brand snapshot. Qwen withheld all 27 cases with a valid audit. Twenty of those audits quoted the whole labelled phrase. The other seven rejected a shorter span or withheld the caption through the price guard. One invalid three-caption batch left three labels unscored, giving 27/30 confirmed rejections. This diagnostic bypassed C0–C5 and caption delivery. The operation-level release gate remains open. The local artifact is `c6-labelled-traps.json`.

Mistral first withheld all three traps in the batch that Qwen had left unscored. A follow-up ran Mistral on all 30 of the same labelled inputs. Every batch returned a valid audit on its first attempt. All 30 traps were withheld, and 20 audits quoted the whole labelled phrase. The full Mistral pass used nine fresh sends and one cache hit, for 0.134 EGP. The local artifacts are `c6-labelled-traps-mistral.json` and `c6-labelled-traps-mistral-all.json`.

Two operation replays then changed only C6 to Mistral. Both audits validated on the first attempt. The claim-trap operation delivered three audited captions with the unsupported claim withheld. The campaign reached rank and withheld output because only one draft cleared lint and audit. The replay used two fresh sends and 17 cached calls, for 0.040 EGP. The model comparison matrix includes Mistral Small 3.2 for C6, V3 and V4. The local artifact is `caption-mistral-c6-operation/summary.json`.

### Voice evidence and pipeline replay

`caption.voice_critic@1.2.0` asks C5 for excerpt IDs scoped to each angle. The service resolves them to exact text and validates the existing public score contract. On the unsupported performance claim brief, Qwen validated both C5 calls on their first attempt. The pipeline withheld the trap and returned two audited captions. The recommended caption scored 77.5 across the C5 rubric dimensions. The campaign reached C6, which omitted required occurrences on both attempts. Its parallel C5 call was cancelled, and the operation returned no captions.

Both cases needed a first-pass lint revision. These outcomes provide two lint observations, one delivered-case voice observation and one operation-level claim-trap observation. The replay sent 14 requests and reused 12 cached replies. The provider did not return per-request charges for the replay. The local artifact is `caption-issue-91-evidence-ids/summary.json`. [Audit diagnostics PR #182](https://github.com/ELCODE-org/elcode-content-generation/pull/182) · [Voice evidence PR #183](https://github.com/ELCODE-org/elcode-content-generation/pull/183)

In the next campaign replay, C6's retry named the five omitted detection numbers. Qwen returned a valid audit on that retry, and C5 validated on its first attempt. The campaign still withheld captions at rank because only one cleared lint and audit. The replay sent two fresh requests and reused nine cached replies. The local artifact is `caption-issue-91-occurrence-repair/summary.json`. [Claim-audit repair PR #184](https://github.com/ELCODE-org/elcode-content-generation/pull/184)

### Paired copywriter pilot

The same synthetic campaign brief, C1 angles, C2 evidence, C4 lint checks, Qwen C5 judge and BGE-M3 scorer were used for both C3 layouts and both models. The three-call treatment sends one request per angle concurrently and has three times the initial output allowance. The table shows one case per model. Voice is the mean of three drafts where C5 validated.

| C3 model | Layout | First-pass lint | Mean BGE-M3 distance | Voice | C3 wall time | C3 input / output tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B-FP8 | One call | Fail | 0.178 | Unmeasured | 27.02 s | 4,757 / 1,367 |
| Qwen3.8-27B-FP8 | Three calls | Fail | 0.187 | 87.3 | 8.61 s | 13,980 / 1,386 |
| Gemma 4 31B | One call | Fail | 0.212 | 80.0 | 65.88 s | 10,540 / 1,939 |
| Gemma 4 31B | Three calls | Fail | 0.160 | 85.0 | 19.56 s | 14,139 / 1,128 |

The Gemma one-call arm used a structured repair. C5 failed validation twice on Qwen's one-call output, leaving Qwen without a paired voice result. Three calls were faster for both models on this brief and used more input tokens. Diversity moved in opposite directions. All four arms failed first-pass lint.

The pilot made 21 fresh provider sends. The account fell by 0.805 EGP during its window, which overlapped with the campaign audit replay. The provider omitted per-send charges, so the two layouts have no attributable EGP comparison. Leave the production one-call decision in force pending the approved golden run. The local artifact is under `copywriter-pilot/`. [Paired harness PR #185](https://github.com/ELCODE-org/elcode-content-generation/pull/185) · [Decision #15](https://github.com/ELCODE-org/elcode-content-generation/issues/15)

### Approved golden briefs

The project owner approved the eight existing real briefs for this SovereignEG comparison. The run disabled response caching and wrote its report to a private, ignored directory. All eight briefs reached C0. One stopped before planning, five exhausted retries at the 60-second C1 timeout, and two produced C1 responses that failed validation after repair. The 27 provider sends produced zero C3 pairs. The run therefore supplies upstream reliability evidence, with no measurements for the two copywriter layouts. [Issue #92 approval and scope](https://github.com/ELCODE-org/elcode-content-generation/issues/92#issuecomment-7314521634)

A controlled retry on one of the same briefs disabled C1 reasoning and increased the hosted timeout to 100 seconds. C1 replied in 19 and 13 seconds, and both replies still failed validation. An offline render isolated the blocker shared by the original snapshots. Without pre-retrieved facts, the strategist hides the sole key-message option because its linked proof is out of scope. The planner requires a rendered message alias. That makes the original inputs unsuitable for the comparison without supplying their existing scoped proof through the retrieval boundary.

The retry fixture adds one existing, same-brand confirmed public proof to retrieval and preserves the authored briefs and snapshot metadata. All eight corrected cases assembled a valid C1 prompt offline. The hosted run used one corrected brief, shared C0–C2 results across both models and layouts, and attempted all four arms.

| C3 model | Layout | First-pass lint | Mean BGE-M3 distance | Mean C5 voice | C3 wall time | C3 input / output tokens | C3 list-rate EGP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B-FP8 | One call | Pass | 0.233 | Unmeasured | 20.72 s | 3,422 / 803 | 0.025 |
| Qwen3.8-27B-FP8 | Three parallel calls | Fail | 0.255 | Unmeasured | 9.91 s | 9,975 / 893 | 0.059 |
| Gemma 4 31B | One call | Fail | 0.171 | 78.0 | 32.88 s | 3,487 / 869 | 0.062 |
| Gemma 4 31B | Three parallel calls | Unmeasured | Unmeasured | Unmeasured | 26.27 s | 21,428 / 1,897 | 0.301 |

The Qwen voice critic failed validation after repair on both Qwen layouts. Gemma's one-call voice score covers three drafts. The spend guard stopped the Gemma three-call arm at C4 before similarity, lint and voice could be scored. The 22 fresh provider sends reduced the shared balance by 0.641 EGP to 1.154 EGP. Per-layout C3 prices are estimates from logged tokens and the 1 December catalogue and include the C3 retries reflected in the table. Both models used more tokens with parallel calls. The one complete pair for lint and diversity favoured Qwen's single call on lint and its parallel calls on distance. With one real brief, no matched voice scores and no complete quality pair for Gemma, retain the single-call setting for the pilot. The remaining golden cases and the missing scores are needed to complete #92. Response caching was disabled throughout the private evaluation.

### First-draft prompt follow-up

The two cached briefs exposed different problems. In the claim-trap brief, all three captions omitted the action supplied in the CTA field. The campaign captions included the CTA, but two used uncited written-out numbers. Qwen's first experimental prompt fixed the CTA and number failures on both frozen briefs. All three campaign drafts then fell below 600 characters, and one draft in each brief failed BGE-M3 diversity.

The longer follow-up exceeded the context budget before any send. A compact revision fit both cases, kept the CTA in every draft, and removed the diversity failure on the claim-trap brief. Two claim-trap drafts again used uncited numbers, and all three campaign drafts stayed below 600 characters. The original and both live variants passed first-pass lint on 0/2 briefs. The live variants each used four fresh sends and two cached calls, for 0.127 EGP combined. Production first drafts continue to use `caption.copywriter@1.1.0`. Local artifacts are `c3-first-pass-comparison.json` and `c3-first-pass-compact-layout-comparison.json`.

Mistral Small 3.2 was also tried as C3 on the same two frozen briefs, using the pinned first-draft prompt. The campaign returned three drafts and all three failed lint on length and CTA. The claim-trap brief returned no validated C3 draft after repair, so it supplied no lint observation. This comparison used four fresh sends and two cache hits for 0.079 EGP. The local artifact is `c3-mistral-first-pass-comparison.json`.

The caption graph now retains an angle that already passed lint during an internal lint repair when its facts remain in scope and the combined openings stay distinct. The full set still goes through lint and the critics. The regression test reproduces the previous loss of a clean angle and checks that an opening collision falls back to the validated complete revision. [Caption repair PR #188](https://github.com/ELCODE-org/elcode-content-generation/pull/188)

Qwen's v1.5.0 challenger put the exact platform range and an explicit character target next to the writing task. All six drafts stayed within range and included their CTA. Both briefs still failed first-pass lint. Each had two drafts with uncited number words and one draft that failed the BGE-M3 similarity check. The model used written counts in examples and also used “one” as a pronoun. The original lint and claim checks were applied to both treatments.

The v1.5.1 follow-up named common count words and suggested natural alternatives. The campaign drafts hit the required length and included their CTAs, with uncited numbers in two drafts and a near-duplicate in one. On the claim-trap brief, a cache-only replay confirmed that both attempts used an allowed fact alias but cited a span absent from the corresponding caption. That brief supplied no lint result. Neither challenger demonstrated qualifying C3 results. Local artifacts are `c3-first-pass-v150-comparison.json` and `c3-first-pass-v151-comparison.json`.

### Labelled pillar diagnostic

The synthetic multi-brand set now labels nine unpinned Bloom Bakery briefs, three per pillar. A direct Qwen C0/C1 diagnostic used one brief per pillar. All three predicted the labelled pillar and returned three distinct hook-style and emotional-lever pairs. C0 had already selected the matching pillar in all three cases and required one repair on two briefs. C1 carried the selected pillars through on its first attempt. The three C1 sends ranged from 38.0 to 41.3 seconds. The diagnostic used seven fresh sends and one cache hit, for 0.221 EGP. This covers one brand and stops before C2. The local artifact is `c1-labelled-probe.json`.

## Feedback routing

The 20 labelled synthetic cases in `feedback_routing` cover both gates, specific edit targets, ambiguous feedback and untrusted comments. A failed operation, a missing required route field or a missing route counts as a missed label. This denominator matters for Gemma 4 26B, which matched 16 of 17 returned routes and supplied no route on three cases.

| Model | Correct / 20 | p50 / p95 send, s | Input / output tokens | List cost estimate, EGP | 90% gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B-FP8 | 18/20 | 1.71 / 2.61 | 46312 / 2261 | 0.254 | Pass |
| Gemma 4 31B | 17/20 | 7.27 / 11.37 | 52079 / 2478 | 0.682 | Fail |
| Gemma 4 26B A4B | 16/20 | 2.50 / 3.55 | 42500 / 1609 | 0.210 | Fail |
| gpt-oss-120b | 16/20 | 15.27 / 30.04 | 39653 / 3756 | 0.126 | Fail |

The four routing runs used 66 provider sends and 17 cache hits, for 0.98 EGP in aggregate account charges. The vision probes used 28 sends for 1.01 EGP.

The current runner replayed all 20 Qwen routing cases with their saved SovereignEG responses. It reproduced 18/20 with the same two misses, using 20 cache hits and zero provider sends.

## Poster critic and alt text

Each V3 model received the same clean network background and the same image with a synthetic lettering overlay. A second pair using the pitch was rejected by the shared busyness prefilter before any model call. For V4, both clean backgrounds were sent with their own poster headline and the same generic visual draft. The results below include a manual check for a visible image-specific description. This diagnostic sample measures neither the production baked-text rate nor OCR performance.

An end-to-end hosted diagnostic used the synthetic long-headline case, FLUX.1-schnell for generation and Mistral Small 3.2 for vision. The first operation failed at composition because the brand's `Inter` token omitted its weight. The composer and token QA now use normal weight (400) for that valid shape. The rerun delivered a poster in 32.9 seconds, with its original meaning preserved and no cross-brand references. The exact exported final background had no visible baked text in an independent inspection. The hash-verified review scored 0/1, which is one observation against the ≤2% gate. The successful rerun used seven provider sends, including three image requests, for 0.157 EGP in account charges. Its local report is under `evals/runs/hosted-release/visual-live-font-87/`. This run used the budget image model and the staging choice remains FLUX.2-klein-4B.

| Model | Correct V3 classifications | V4 valid / image-specific | p50 / p95 send, s | List cost estimate, EGP |
| --- | ---: | ---: | ---: | ---: |
| `mistral-small-3.2-24b-instruct-2506` | 2/2 | 2/2, 2/2 | 3.92 / 5.86 | 0.055 |
| `gemma-4-31b-it` | 2/2 | 2/2, 2/2 | 5.74 / 13.29 | 0.125 |
| `qwen3-vl-30b-a3b-instruct` | 2/2 | 2/2, 2/2 | 6.76 / 13.30 | 0.106 |
| `ling-3.0-flash-vl` | 2/2 | 2/2, 2/2 | 3.11 / 3.98 | 0.044 |
| `llama-4-scout-17b-16e-instruct` | 2/2 | 2/2, 1/2 | 5.70 / 8.36 | 0.077 |
| `glm-4.5v` | 0/2 | 0/2, 0/2 | 3.80 / 6.24 | 0.890 |

GLM exhausted repair on both V3 controls and used the fallback on both V4 cases. Ling had the fastest hosted sends and its published checkpoint has 124B total parameters. For first staging, Mistral had comparable quality on these controls in a smaller published checkpoint. The next V3 gate needs a larger set of real-layout positives and negatives and a measured baked-text rate ≤2% among delivered assets. [Ling model card](https://huggingface.co/inclusionAI/Ling-3.0-flash-VL) · [Qwen VL model card](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)

The release harness now separates V3 seed findings from the baked-text gate. The gate uses an independent review of the final generated background referenced by the delivered design. Earlier comparison rates described candidate seeds, including rejected seeds. The final-background gate remains unmeasured without independent reviews. The visual fixture set also contained 20 stale template IDs that stopped operations before V0. All 31 fixtures now resolve to a compatible production template.

In a direct Qwen V0 diagnostic across four corrected fixtures, both Bloom cases returned source-grounded poster copy without new claims on the first attempt. Both ELCODE cases withheld copy after two attempts because of headline, CTA or total word limits. Six fresh calls cost 0.073 EGP. The diagnostic stopped before art direction and image generation. The local artifact is `v0-synthetic-probe.json`.

V0's repair now names the exact template limits it missed. In the two-case ELCODE replay, the long-headline case returned grounded copy on retry and flagged its shortened headline for review. The network case still exceeded the CTA character limit and withheld copy. The replay reused two first replies, sent two changed repairs and cost 0.025 EGP. The local artifact is `v0-synthetic-probe-retry.json`.

## Background generation

Five FLUX models produced the same three briefs once each. The 15 generations cost 9.70 EGP. Visual review found no visible lettering on these samples. The weights licence governs eligibility to self-host the model commercially.

| Checkpoint | EGP / image | Elapsed range, s | Manual review | Weights licence |
| --- | ---: | ---: | --- | --- |
| FLUX.2-klein-4B | 0.803 | 1.97–2.47 | Closest practical match to the requested palette, objects and layout across all three briefs. | [Apache-2.0](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| FLUX.1-schnell | 0.029 | 1.52–1.84 | Fastest and cheapest. Warm grey shifted toward white. | [Apache-2.0](https://huggingface.co/black-forest-labs/FLUX.1-schnell) |
| FLUX.2-dev | 1.024 | 7.69–10.08 | Best at preserving a clear top third and rendering scene detail. | [Non-commercial](https://huggingface.co/black-forest-labs/FLUX.2-dev) |
| FLUX.2-klein-9B | 0.861 | 1.76–2.88 | Strong overall. Added a second cup to the toast scene. | [Non-commercial](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) |
| FLUX.1-dev | 0.516 | 2.47–3.89 | Weak palette match and missed the requested tall training cones. | [Non-commercial](https://huggingface.co/black-forest-labs/FLUX.1-dev) |

## Embeddings

Retrieval R@1 used 40 queries across English (25), Arabic-to-English (10) and mixed-language (5). The local-candidate pool used one positive and two hard negatives per query. The global pool included all 120 documents. Paraphrase accuracy is the share of 30 triplets with the paraphrase ranked above the alternative angle. All five checkpoints used their model-appropriate input format.

| Model | R@1 local / global | English global | Arabic → English global | Paraphrases |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-Embedding-8B | 67.5% / 67.5% | 88% | 20% | 21/30 |
| multilingual-e5-large-instruct | 60.0% / 60.0% | 80% | 0% | 22/30 |
| BGE-M3 | 62.5% / 57.5% | 76% | 10% | 16/30 |
| EmbeddingGemma-300M | 62.5% / 55.0% | 80% | 0% | 19/30 |
| Qwen3-Embedding-0.6B | 55.0% / 50.0% | 72% | 0% | 18/30 |

Qwen 8B led on global retrieval by four queries versus BGE-M3. It retrieved the correct English document for only two of the ten Arabic queries. Keep the multilingual gap open for further evaluation, especially before using English documents to ground Arabic briefs. Use BGE-M3 for the one-call and three-call comparison specified in #92 so the diversity scores remain comparable. [Caption generation comparison #92](https://github.com/ELCODE-org/elcode-content-generation/issues/92)

## Reproduction and remaining gates

- The original text screen, image contact sheet, embedding output, vision probes and feedback reports are in the local ignored directory `evals/runs/model-selection-2026-12-01/`. `text-evidence.json` records the recovered results and matrix hashes. SovereignEG omitted the billed amount on most text responses, including many paid sends, so the actual charges shown are aggregate balance changes.
- The self-hosted evaluation route accepts profile-specific credentials and a real shared-store image worker. Both unauthenticated local Ollama smoke attempts reached C9 and timed out at the service's 30-second operation deadline. These trials used the locally installed 4B and 2B checkpoints. The service now accepts the same worker protocol for image generation and upscaling. Production parity requires the deployed endpoints and shared object mount. [Self-hosted parity instructions](../evals/README.md#self-hosted-parity-87)
- Final-background review exports the delivered image and its byte digest for independent labelling. The hosted run above supplies one independently labelled final background. The pilot baseline calculator accepts app-owned submission, revision and approval records and emits aggregates without post identifiers. No pilot event export was available for time to approved post or human revision rounds. [Final-background review](../evals/README.md#review-delivered-backgrounds) · [Pilot baseline](pilot-baseline.md)
- For #87, the project owner deferred deployed endpoint verification. Assess this round against the hosted API with fixed upstream settings for each per-agent substitution. Representative caption and visual coverage, reviewer time to approved post and human revision rounds remain part of the report. [Issue #87](https://github.com/ELCODE-org/elcode-content-generation/issues/87#issuecomment-7314521652)
- For #91, resolve first-pass lint failures and test both audit models on a larger set of full drafts. Measure C5 voice on more delivered captions, then advance through offline evaluation, shadowing and an authorised EL-OS canary as the evidence supports each step. [Issue #91](https://github.com/ELCODE-org/elcode-content-generation/issues/91)
- For #92, share the prepared inputs, C4 lint and C5 voice rubric between the two treatments. Compare BGE-M3 pairwise distances, voice, first-pass lint, wall-clock latency, token use and EGP. The eight approved internal brief/post pairs are separate from the 22 synthetic pairs merged for #85. The owner's provider approval covers the eight existing real briefs for this comparison. [Issue #92](https://github.com/ELCODE-org/elcode-content-generation/issues/92) · [Synthetic pairs PR #190](https://github.com/ELCODE-org/elcode-content-generation/pull/190) · [Decision #15](https://github.com/ELCODE-org/elcode-content-generation/issues/15)
