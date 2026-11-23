# Revision routing: what the app calls after `content.interpret_feedback`

`content.interpret_feedback` (R1) returns a `routing` proposal and, for `parameter` targets, a `property_patch`. The app is the system of record (AGENTS rule 1): it decides, applies and stores. This page lists the next step for each target. The mapping is implemented and tested in `src/content_gen/pipelines/revision/routing.py` (`plan_next_step`).

Low confidence wins over the target: when `target` is `ambiguous`, or `confidence` is below **0.5** (decision #29), the next step is always `content.clarify`.

| R1 result | Next step | Input this service can fill | The app adds |
|---|---|---|---|
| `ambiguous`, or confidence < 0.5 | `content.clarify` | `ambiguity` = R1's `clarifying_question` (or "Which part of the post should change, and how?"); `context.comment`; on the canvas gate `context.design_summary` (`role: text` per text layer, `role (type)` otherwise) | nothing |
| `parameter` | apply `property_patch` on the canvas. **No AI call.** | the patch (`layer_id` + allowlisted `set`) | nothing |
| `text_field`, canvas gate | `content.rewrite_caption_field` | `target_kind: layer`, `field_role` = layer role (headline, subhead, cta or tag), `layer_id`, `current_text`, `comment` = R1 `constraint_text`, `caption` | `max_chars` from the template slot, `snapshot` |
| `text_field`, caption gate | `content.rewrite_caption_field` | `target_kind: caption`, `field_role` = `cta` if R1's layer role is `cta`, else `hook`; `comment`, `caption` | `current_text`, `max_chars`, `snapshot` |
| `caption` | `content.generate_captions` | `revision_instructions` = R1 `constraint_text` | `brief`, `previous_candidates`, `snapshot` |
| `background` (canvas only) | `content.regenerate_background` | `constraint_text` | `design_document`, the pinned current design, and `snapshot` |

Every next step also carries `language` (English only in release 1).

## Rules the app keeps
- **One clarifying question per comment (#29).** After the user answers, call `content.interpret_feedback` again with the comment and the answer. Do not ask a second time for the same comment.
- **Remember (#19, #29).** When `routing.remember` is true, store a `feedback_event` with `rule_candidate` and `polarity`. Learned rules are not applied in release 1.
- **User edits stay.** `content.regenerate_background` replaces only the background layer, and QA never changes a layer last changed by the user.
- **Proposals only.** Every next step returns a proposal the user approves; nothing is written to the post until they do.
