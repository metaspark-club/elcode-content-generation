# Pilot approval baseline

Measure human approval from the app's post records under issue #87. Start the clock when a pilot brief is first submitted to the app. Use the first human approval of the post and each explicit human request for revision. Automated schema repair, lint regeneration and model retries belong to model diagnostics.

Export one JSONL row for every submitted post in the pilot cohort, including pending posts. Use a stable `post_id`, timezone-aware `submitted_at`, nullable `approved_at`, and the `revision_requested_at` array. Keep the export in `evals/private/` or its approved storage location. Caption text and personal information are unnecessary.

```json
{"post_id":"example-01","submitted_at":"2026-12-01T09:00:00+02:00","approved_at":"2026-12-01T10:30:00+02:00","revision_requested_at":["2026-12-01T09:45:00+02:00"]}
```

```bash
uv run python -m content_gen.evals.pilot evals/private/pilot-events.jsonl --cutoff 2026-12-01T17:00:00+02:00
```

The command works offline and emits an aggregate JSON report without post IDs. The approval rate uses all posts submitted by the cutoff. Approval time uses posts approved by that cutoff. Revision rounds are counted through the first approval for approved posts, and through the cutoff for pending posts. The report includes sample counts and a separate revision distribution for approved posts.
