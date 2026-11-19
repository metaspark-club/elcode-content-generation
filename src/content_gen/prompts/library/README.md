# Prompt library

Store one TOML file per version at `<prompt_id>/<version>.toml`. IDs are
lowercase dotted names, versions are SemVer `MAJOR.MINOR.PATCH`, and agents
are `C0`–`C9`, `V0`–`V4`, or `R1`. The directory and filename must match the
ID and version. For example, `caption.copywriter/1.2.0.toml` would have this shape:

```toml
prompt_id = "caption.copywriter"
version = "1.2.0"
agent = "C3"
model_alias = "text-main"
reasoning = false
output_schema = "operations/generate_captions.result.schema.json#/$defs/candidate"
renderers = { brand_identity = "1.0.0" }
changelog = "Initial version."

[sampling]
temperature = 0.85
top_p = 0.95
max_tokens = 1200
# seed = 42  # optional integer

[system]
text = """Role and rules only; no placeholders."""

[user]
template = """{brand_identity}
Task instructions.
Return JSON only.
"""
```

`output_schema` is relative to `contracts/schemas` and may include a JSON
pointer. `renderers` maps block names to renderer versions and may be empty.

Any prompt file or renderer change requires a new prompt version. Leave the
old version unchanged, then run `python -m content_gen.prompts.lock --update`
and commit `LOCK.json` with the new file. Run
`python -m content_gen.prompts.lock --check` to verify the lock. Hashes use the
file bytes with CRLF line endings normalized to LF.
