#!/usr/bin/env bash
# Generated code is never hand-edited; change the schemas or these options instead.
set -euo pipefail

SCHEMA_INPUT="${SCHEMA_INPUT:-contracts/schemas}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUTPUT="src/content_gen/contracts/generated"

# Leave committed output untouched unless generation and formatting both succeed.
TEMP_DIR=$(mktemp -d)
trap 'rm -rf "$TEMP_DIR"' EXIT
# JSON Schema numbers accept integers too. Preserve their JSON representation in
# editable layer props/patches instead of coercing e.g. font_size: 64 to 64.0.
uv run datamodel-codegen \
  --input "$SCHEMA_INPUT" \
  --input-file-type jsonschema \
  --output "$TEMP_DIR/generated" \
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
  --type-overrides '{
    "TextProps.font_size": "int | float",
    "TextProps.opacity": "int | float",
    "ImageProps.opacity": "int | float",
    "ShapeProps.opacity": "int | float",
    "Set.font_size": "int | float | None",
    "Set.opacity": "int | float | None"
  }' \
  --formatters builtin
uv run ruff format --config pyproject.toml "$TEMP_DIR/generated"
# Replacing the whole directory also removes obsolete modules.
rm -rf "$OUTPUT"
mv "$TEMP_DIR/generated" "$OUTPUT"
