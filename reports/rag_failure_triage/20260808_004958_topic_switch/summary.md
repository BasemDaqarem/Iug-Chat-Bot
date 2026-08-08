# Follow-up bound to an older topic

Live four-turn guest session, answer cache disabled, four `RAG_TRACE` blobs
supplied by the user.

| turn | question | outcome |
|---|---|---|
| 1 | «بدي اسجل بالتمريض شو بيلزم معدل وسعر وغيرو??» | correct — nursing, 22 JOD/hour, علمي 70% / أدبي 80% |
| 2 | «بدي اسجل باللغة العربية شو بيلزم معدل وسعر وغيرو??» | **failed** — `needs_clarification`, whole turn as one unresolved clause, no program entity, `claims: []` |
| 3 | «معدل الثانوية واريد معلومات كل شي متعلق بالتخصص الي سالت عنه» | **wrong topic** — answered about التمريض |
| 4 | «بس انا سالت عن اللغة العربية» | recovered — 65%, 18 JOD/hour, link |

## Primary layer

`semantic_planner`. Contributing: `conversation_frame` (anchor inheritance had
no recency order), `evidence_sufficiency` (one clause forced insufficiency).

Turn 2 named its subject in the same sentence shape that had just worked one
turn earlier, and the planner returned `entities: {}`. The trace proves the
plan was applied — `plan.domains` became `["fees","admissions","programs"]`,
the semantic list, where the deterministic layer had produced `["fees"]` — and
`semantic_planner_comparison.difference_count: 2` names only `domains` and
`fields`. `entities` did not differ because there was nothing in it.

Grounding is not the culprit. After normalization «اللغه العربيه» is a
substring of «باللغه العربيه», so `semantic_entity_is_grounded` would have
accepted the entity had the planner emitted one.

Turn 3 then read history for an anchor. The scan walked back until it found a
turn with exactly one candidate. Turn 2 had none, so turn 1 won, and the wrong
topic arrived wearing high confidence: `entity 0.98`, `resolution_source:
context`. Nothing downstream could have caught it — retrieval, ranking and
generation all did their job on the subject they were handed.

## The two-line defect

`app/semantic_rag.py`, the anchor scan:

```python
for turn in reversed(dialogue):
    ...
    if len(anchors) != 1:
        continue        # ← keeps walking into older turns
    recent_anchor = anchors[0]
```

`continue` is what makes an older topic reachable. A turn that failed to
resolve is not a turn with nothing to say about the topic — it is the topic,
unread. Skipping past it is what turned one blank turn into a wrong answer two
turns later.

## Fix

Two changes, both in the layer the user asked to focus on, no new LLM call.

1. **`switched_topic_entity`** — a pure function. When this turn is the
   previous turn's sentence with one span replaced, and the previous turn's
   recorded reading held exactly one anchor in that span, the replacement is
   this turn's subject. Recovers «اللغة العربية» from turn 2's own words, plus
   the fields the template was already known to ask for.
2. **The scan gives up instead of walking past** an unreadable turn: `continue`
   → `break`, so a turn the planner failed on can no longer be skipped in
   favour of an older one.

Both are anchored to the previous turn only, so a subject can never be older
than one turn.

## Result

`eval/repro_topic_switch.py`, 3 runs × 4 turns, live planner:

| turn | before | after |
|---|---|---|
| 1 | 0/3 wrong | 0/3 |
| 2 | 3/3 wrong | 0/3 |
| 3 | 3/3 wrong | 0/3 |
| 4 | 0/3 wrong | 0/3 |

Turn 3's rewritten query now carries the right subject:

```text
بدي اسجل باللغه العربيه شو بيلزم معدل وسعر وغيرو?? — معدل الثانويه واريد
معلومات كل شي متعلق بالتخصص الي سالت عنه (تقديم طلب الالتحاق للطالب الجديد ،
معدلات القبول) (مفتاح القبول الحد الأدنى لمعدل الثانوية النسبة والفرع)
(المرحلة: bachelor)
```

No regression elsewhere: nursing pair `retrieval skipped 0/4` both turns;
12-pair generality probe `skipped=0, anchor lost=0`. Suite 78 → **96 passed**.

## Timing

Not the correctness cause — no timeout, provider error or circuit-breaker
altered the path on any turn. **No latency baseline available in the
repository**, so values are raw. Full table in `timing.csv`.

`semantic_verifier` was `disabled_online` on all four turns and
`answer_repair` never ran, so neither could have rewritten turn 3.
`retrieval_cache_hit: false` and a 0% embedding cache hit rate throughout, so
no stale cache is implicated either.

Consistency warnings, both recorded rather than resolved:

- Turn 2 reports `candidate_ids_before_rerank: []` and `reranker_events: []`
  yet one `selected_evidence_ids` entry.
- `mongo_governance.statuses: ["stale"]` on turns 1-3 with
  `last_error.category: "startup_fallback"`; `["ready"]` on turn 4 after a
  155730 ms refresh. Turn 4 is also the turn that recovered, so the two
  co-occur — but turn 4 recovered on an explicit correction that needs no
  inherited anchor, and the repro reproduces both the failure and the fix with
  governance held constant.

## Residual risks

- `claims` still varies 0-4 on identical input, so downstream logic keying on
  claim *presence* remains fragile. Not addressed here.
- The turn-plan cache is process-local, so anchors do not carry across workers
  for guests. Pre-existing.
- The repair reads the previous turn's `planning_summary`; a history arriving
  without one (older browser payloads) leaves it inert rather than wrong.
