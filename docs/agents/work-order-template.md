# Work order — #NN <issue title>

**Branch:** issue-NN-<slug> · **Model:** <gpt-6.2-sol | gpt-6.2-astra | gpt-6.1-sol> · **Epic:** <epic>

## Goal
<One paragraph: what exists when this is done.>

## Relevant decisions (closed tickets — authoritative)
- <ticket title>: <the part that matters for this task>

## Spec excerpts
<Paste only the doc 12 / doc 13 / contract parts needed (schemas, rules, tables). Workers have no access to other repos.>

## Files you may create or edit
- <path>
- <path>
Everything else is read-only.

## Interfaces to implement or use
```python
# exact signatures, ports and models to use
```

## Guards to enforce in code (testing-standard layer 2)
- <invariant>: <where the guard lives>

## Tests (testing-standard layers 3–5; list them exactly, nothing more)
- Scenario rows in `tests/e2e/test_<operation>.py`: <scenario> → <expected outcome> (cites: <decision or doc 12 rule>)
- Logic table in `tests/unit/<area>/...`: <rows> (only if the logic is tricky and deterministic)
- Status of each: already committed / you write it
- Plus `bash scripts/gates.sh` passes (the suite stays under 60s).

## Out of scope
- <things a worker might be tempted to do but must not>

## Done when
- [ ] <criterion>
- [ ] gates pass and the final report is printed
