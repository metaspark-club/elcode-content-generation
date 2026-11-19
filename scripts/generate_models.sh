#!/usr/bin/env bash
# Generated code is never hand-edited; change the schemas or these options instead.
set -euo pipefail

SCHEMA_INPUT="${SCHEMA_INPUT:-contracts/schemas}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUTPUT="src/content_gen/contracts/generated"

# Remove obsolete modules as well as regenerating current ones.
rm -rf "$OUTPUT"
uv run datamodel-codegen \
  --input "$SCHEMA_INPUT" \
  --input-file-type jsonschema \
  --output "$OUTPUT" \
  --output-model-type pydantic_v2.BaseModel \
  --target-python-version 3.12 \
  --use-annotated \
  --field-constraints \
  --use-standard-collections \
  --use-union-operator \
  --use-double-quotes \
  --disable-timestamp \
  --use-schema-description \
  --collapse-root-models \
  --no-treat-dot-as-module \
  --allof-class-hierarchy if-no-conflict \
  --enum-field-as-literal all \
  --read-format-as-annotation \
  --use-tuple-for-closed-arrays \
  --formatters builtin
uv run ruff format "$OUTPUT"
