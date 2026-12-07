# Content operation contracts

The service implements the shared `elcode-contracts` 0.4.0 protocol. The vendored package under `vendor/elcode-contracts/` supplies the JSON Schemas, Pydantic models and acceptance fixtures. The service validates the original JSON against Draft 2020-12 schemas with a local reference registry before constructing a typed request. The same validator checks serialized responses.

## Transport

- Send requests to `POST /v1/operations` with `X-Service-Secret`, envelope `schema_version: 2` and a `content.*` operation type. Every request carries the app's snapshot UUID. Five operations embed that snapshot in `input.snapshot`. `content.clarify` carries its task context in `input.context`.
- Supply exact revision references in `depends_on`. The service checks which revision types each operation requires. The app retains the pins and checks whether the proposal is still current before applying it.
- On creation, POST returns 202 with `created: true`. Replaying the same `request_id` and `input_hash` in the same brand and operation scope returns 200 with `created: false`. A change to the hash, brand or operation type returns 409 `request_conflict`. The service treats the submitted hash as opaque.
- Poll or cancel an operation to get `operation-status`. Fetch `/result` to get the successful `operation-result` with HTTP 200. The result route returns status with HTTP 202 while work is queued or running and HTTP 409 after failure or cancellation. Failed status includes an error. A cancelled operation is represented by its state.
- Successful content outputs carry `warnings`, `needs_input` and `injection_suspected`. Visual results contain a format-2 design document and up to three background candidate IDs ranked best first. The first candidate is the design background, and every candidate has a receipt in `generated_assets`. Photo, solid and fallback backgrounds have an empty candidate list. Successful provenance captures the pipeline version, logical model calls, supplied snapshot metadata and image seeds.

## Service-owned schemas and examples

`schemas/internal/` contains model-response and poster-template schemas. Selected files under `schemas/operations/` and `schemas/common/` retain the agent shapes and existing schema references used by locked prompts. Regenerate their typed views with `bash scripts/generate_models.sh`. `image-worker.openapi.yaml` describes the separate image-worker port.

`fixtures/index.json` lists service scenarios by shared schema. Each operation has a happy-path request and result for the default fixture dispatcher and eval smoke suite. The scenario fixtures include synthetic brands, proposals and generated asset references.

## Runtime checks

JSON Schema validates shape. The service checks envelope and snapshot identity, required revision pins, exemplar polarity, stable layer IDs and exactly one first background. Generation and rewrite pipelines verify claim grounding, proposal eligibility, approved asset scope and text limits. Clarification checks its default and distinct options. The feedback pipeline resolves patches against the identified layer. Background regeneration preserves text styling and layer order while replacing the background. The browser computes line breaks from each layer's text.

The app remains responsible for storing proposals, applying edits, checking current revisions and controlling approval gates.
