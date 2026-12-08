# ELCODE Content Generation

The AI service that turns an approved Brand Strategy Package into marketing content for the ELCODE Marketing Intelligence product (EL-OS pilot):

- **Caption pipeline (C0–C9):** intent → strategist (three angles) → evidence selection → copywriter (three candidates) → lint → voice critic + claim auditor → rank. Also covers single-field rewrites and clarifying questions.
- **Visual pipeline (V0–V4):** extractive poster copy → art director → asset selection → background generation (self-hosted image models) → vision critic → deterministic composer + QA → editable **design JSON** → alt text.
- **Revision routing (R1):** turns a reviewer comment into the cheapest fix.
- **Prompt platform and evaluation:** versioned prompts and block renderers, structured-output validation, eval sets and quality gates.

> Status: **planning**. Nothing is implemented yet. The plan lives in GitHub issues: start from the issue labelled `wayfinder:map` ("Wayfinder map: Content Generation").

## How it fits

```
React app ──► NestJS app (system of record, owns gates & approvals)
                 │  POST /v1/operations  (generate_captions, generate_visual_draft, …)
                 ▼
        elcode-content-generation  (this repo, FastAPI)
           ├─ OpenAI-compatible client ─► self-hosted LLM / VLM (vLLM)
           └─ image-worker API        ─► self-hosted image models
```

- The app sends a structured context snapshot (package sections 3–7, eligible facts, retrieved evidence and assets). This service renders the prompt blocks.
- Operations are stateless per stage. The app owns the caption gate and the final-approval gate.
- Every result carries provenance: `prompt_id@version`, package version, model and seed.

## Ownership

| Area | Owner | Repo |
|---|---|---|
| Content generation (this repo) | Makrious | `ELCODE-org/elcode-content-generation` |
| Intelligence pipeline (ingestion, extraction, embeddings) | Mina | separate repo |
| App foundation, contracts, canvas, the 7 package sections | Abdelrahman | `ELCODE-org/elcode-marketing-intelligence` |
| Product and design documentation | team | `ELCODE-org/Marketing-Tool-Documentation` |

Teammates' work is **mocked** here behind ports (fixture context snapshots, fake retrieval, provisional contracts and design schema, fake models).

## Planned stack

Python 3.12 · uv · FastAPI · Pydantic v2 · LangGraph (inside operations) · SQLAlchemy 2 + Alembic · PostgreSQL (Docker) · pytest · ruff · mypy

## Running with real models (SovereignEG)

Use synthetic fixture brands only unless the team approves sending real data
([decision #161](https://github.com/ELCODE-org/elcode-content-generation/issues/161)).

Set `SOVEREIGN_API_KEY` in the process environment and configure the service
secret as shown in `.env.example`. From the repository root, check the configured
models with `uv run smoke models --config config/models.sovereign.toml`.

Set `CONTENT_GEN_PIPELINE_BACKEND=live` and
`CONTENT_GEN_MODELS_CONFIG=config/models.sovereign.toml`. Set
`CONTENT_GEN_IMAGE_CONFIG=config/image.sovereign.toml` to use real image generation.
The staging profiles are `config/models.staging.toml` and `config/image.staging.toml`.
With both image settings unset, the service uses the fake image worker.
Caption jobs stop after `CONTENT_GEN_CAPTION_TIMEOUT_S` seconds (default 360).
Hosted models can need over 240.

Start the service with `uv run uvicorn --factory content_gen.main:create_app`,
or uncomment the live environment settings in `docker-compose.yml` and run
`docker compose up --build`. Check `http://localhost:8000/readyz` for the backend
and configured model names.

### Image object storage

`CONTENT_GEN_OBJECTS_BACKEND` defaults to `local`. The built-in image backend
stores objects in `CONTENT_GEN_OBJECTS_DIR`, which defaults to `var/objects`
and must end in `objects`.

Set `CONTENT_GEN_OBJECTS_BACKEND=s3` with `CONTENT_GEN_OBJECTS_BUCKET` and
`CONTENT_GEN_OBJECTS_REGION` to store images in S3. Export `AWS_ACCESS_KEY_ID`
and `AWS_SECRET_ACCESS_KEY` in the service process environment, and export
`AWS_SESSION_TOKEN` when using temporary credentials. Startup fails if any
required setting is missing. The optional `CONTENT_GEN_OBJECTS_ENDPOINT` enables
path-style addressing for an S3-compatible endpoint. Each object is stored at
the exact `s3_key` published in its generated asset receipt.

### Self-hosted image worker

Set `CONTENT_GEN_PIPELINE_BACKEND=live` and point `CONTENT_GEN_MODELS_CONFIG` at
the deployed model profile. For the #25 async worker, set
`CONTENT_GEN_IMAGE_WORKER_CONFIG` to a profile based on
`config/image-worker.example.toml`. Supply the named credential if configured.
With local storage, mount the existing output directory shared by the worker and
the service as `CONTENT_GEN_OBJECTS_DIR`. With S3, configure the worker to write
to the same bucket and return the keys it writes. Set both image configs to use
SovereignEG for generation and upscaling and the worker for segmentation and
matting. See the [cutout worker setup](workers/cutout/README.md).

## Key references

- [Prompt and Context Engineering Plan (doc 12)](https://github.com/ELCODE-org/Marketing-Tool-Documentation/blob/main/docs/System%20Design/12.Prompt%20and%20Context%20Engineering%20Plan.md)
- [Brand Strategy Package Data Collection Spec (doc 13)](https://github.com/ELCODE-org/Marketing-Tool-Documentation/blob/main/docs/System%20Design/13.Brand%20Strategy%20Package%20-%20Data%20Collection%20Specification.md)
- [App architecture](https://github.com/ELCODE-org/elcode-marketing-intelligence/blob/main/docs/architecture.md)
