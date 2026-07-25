# Improvements Report — July 13, 2026

This report summarizes every problem solved during the session and how it was solved, in chronological order. Each item is associated with a Git commit that can be inspected using `git show <commit>`.

**Final state: 272 passing tests · golden evaluation 6 pass / 0 fail / 4 monitored · no response-speed regression (0.8–4 seconds) · all nine security-review items addressed**

---

## 1. Merge Two Divergent Project Versions

`baca0d5` — Merge Basem’s version (RBAC, employee/admin portals, and structured admissions) with the current work.

**Problem:** A new RAR snapshot contained major features — student/employee/admin RBAC, administrative portals, structured admissions answers, and student-profile prompt injection — but branched from an older commit and lacked recent rate limiting and Markdown chat rendering.

**Solution:** A real Git merge was performed instead of blind replacement. Each state was preserved on a branch, incomplete streaming work was kept on `wip-streaming`, conflicts were resolved by combining the new Principal architecture with rate limiting, and a newly discovered gap was closed: `/api/chat/guest` had no request limit and is now IP-limited.

## 2. Connect Personal Student Questions and Follow-ups to Context

`757fd2d` — Root retrieval-layer fix in the new `app/query_rewrite.py`.

**Original examples:**

- “How can I contact the head of **my department**?” returned Nursing instead of the student’s department.
- “How do I defer the semester?” followed by “How much are the fees for **this request**?” returned graduation fees.

**Diagnosis:** Retrieval saw only the literal current question. “My department” did not contain a program name, and “this request” carried no searchable topic. Conversation history already reached the model; the defect was in retrieved evidence, not memory.

**Solution with pure string operations and zero additional LLM calls:**

- Expand self-references such as “my department/program/faculty” with the student’s program from the profile.
- Let short or anaphoric follow-ups inherit the preceding user question.
- Retrieval sees the expanded query; the model, history, and cache continue to see the student’s literal wording.

**Result:** The department-head question returned the Computer Engineering head’s email on the first attempt, and the follow-up returned the 10-dinar deferment fee.

## 3. Clipped Notice on the Login Page

`a1d5915` — CSS fix.

A notice intended only for new-account mode remained partly visible above the login fields. The `.reveal` animation used `forwards`, permanently overriding hidden opacity, while `max-height: 0` did not collapse padding and border. The fix disabled the reveal animation for hidden registration elements, removed padding and border in the collapsed state, and restored them smoothly in registration mode. DOM verification: login height 0; registration height 37 px with no clipping.

## 4. Field-Training Answer Taken from the Wrong Faculty

`f11a8bc` — Implicit faculty-topic personalization and truthful behavior when data is missing.

The bot answered a field-training question using Information Technology procedures and presented them as Engineering procedures. A complete database inspection confirmed that Engineering field-training information did not exist; only the IT record was available.

Two layers were added:

1. Implicitly faculty-specific topics — field training, graduation project, and study plan — are automatically personalized with the student’s program unless another faculty is explicitly named.
2. A mandatory prompt rule requires the answer to disclose that the student’s faculty data is unavailable, then present another faculty’s information only as a clearly attributed general reference.

**Data action for Basem:** Add Engineering field-training data using the IT record’s structure. Once uploaded, the bot will use it without a code change.

## 5. Semantic Short-Term Memory: Five Vectorized Turns

`c6a8705` — Implementation of the requested memory specification.

Only the latest five FIFO turns are retained, each with its question, answer, and a vector calculated once. Before a new question, vectors are compared and only relevant turns are injected, plus the newest turn for continuity.

Implementation:

- `config.py`: memory limit 5 and `MEMORY_MIN_SIM=0.45`.
- `sessions.py`: stores the question vector once, selects `relevant_turns` by cosine similarity, and inserts the mandatory instruction before memory data.
- `chatbot.py`: reuses cached `embed_query`; embedding failure safely falls back to the old behavior.

The API contract did not change, vectors are not exposed in responses, Mongo’s existing `$slice` enforces FIFO, and latency remained unchanged.

## 6. Understand Ambiguous Questions from the Previous Turn

`a98c60a` — Context-aware prompt and retrieval chain.

Incomplete questions such as “How much will it cost?”, “And for the master’s?”, or “Why?” are treated as continuations of the last question. Without history, the bot asks for clarification rather than inventing a topic.

A chain-jump rule allows retrieval to move one step farther back when the immediately previous question was itself ambiguous. Sensitivity was tuned so a four-word question that already contains its own topic is not polluted by prior context.

A tested chain — Nursing → “And for the master’s?” → deferment request → “How much?” → “What are the conditions?” — remained on the correct topic throughout.

## 7. Map Colloquial Verbs to Formal Academic Terms

`7da82e9` — Small canonical terminology dictionary.

Arabic BM25 literal matching did not connect colloquial verbs such as “defer” with the formal noun “study deferment,” allowing semantic retrieval to drift to semester cost. The query rewriter now appends canonical forms, including defer → study deferment, register → course registration, and withdraw → withdrawal. The dictionary is extensible with one line per term.

The exact misspelled live scenario then returned the correct 10-dinar deferment fee.

## 8. Interpret the Bare Definite Phrase “the Department Head”

`c16e937` — Bare definite forms are treated as implicit ownership for an authenticated student.

Triggers originally covered possessive forms only. “The department,” “the faculty,” “our department,” and “our faculty” now expand to the student’s own context. Explicitly naming another department still takes precedence and remains uncontaminated.

Result: “The department head?” returned `amahdi@iugaza.edu.ps`, while “Who heads Nursing?” returned the Nursing head.

## Architecture After the Improvements

```text
Student question
  ├─ Privacy guard: question about another student → immediate refusal
  ├─ Pure-text query rewrite, zero LLM calls
  │    1. Self expansion using the student program
  │    2. Context inheritance and optional chain jump
  │    3. Canonical terminology expansion
  ├─ Hybrid retrieval: semantic + BM25 fused through RRF
  ├─ Semantic memory: compare with the latest five stored vectors
  │    and inject relevant turns plus the newest turn
  └─ LLM receives the literal question, private profile, evidence, and selected memory
       under rules forbidding invented procedures, requiring source attribution,
       and resolving ambiguity from history.
```

## 9. Security Review — Nine Items Addressed

`5ebb67e` — Validation and remediation of a nine-item security report.

The scan targeted an older snapshot. Two findings had already been fixed; seven were genuine and were remediated.

| Finding | Severity | Resolution |
|---|---|---|
| File classification was not enforced before retrieval | High | `_sanitize_policy` restricts roles at write time, and `allowed_collections` derives them again at read time: two-layer defense |
| Empty `owner_id` made private student/employee files shared | Medium | Owner is mandatory for private classifications; reads fail closed for everyone except admins |
| Rollback published old content under a newer, broader policy | Medium | Policy snapshots are stored with every version and atomically restored during publish or rollback |
| Guest sessions accumulated without a limit | Medium | Guest history is no longer stored because the generated identifier was never reused |
| Registration race could create duplicate accounts | Low | Unique indexes on `user_id`/`student_id`; `DuplicateKeyError` returns 409 |
| Anonymous registration impersonation/flooding | High/Medium | `ALLOW_PUBLIC_REGISTRATION` gate, existing rate limit, and unique index |
| Guest chat lacked a cost ceiling | Medium | Already fixed by `guest_chat_rate_limit`; regression test added |
| Login lacked password-attempt limiting | Medium | Already fixed by `login_rate_limit`; regression test added |

Seventeen new tests in `tests/test_security_findings.py` map each report item to its closure. For production, set `ALLOW_PUBLIC_REGISTRATION=false` and connect registration to the admissions system.

## Remaining Proposals

| Item | State |
|---|---|
| Engineering field-training data | Basem’s data gap; no code solution |
| Progressive answer streaming | Partial work preserved on `wip-streaming` |
| Password recovery/change and token refresh | Not started |
| GitHub upload and Render deployment | Deferred at Basem’s request; `render.yaml` is ready |

## Verification

```bash
PYTHONIOENCODING=utf-8 python -m pytest tests/ -q
PYTHONIOENCODING=utf-8 python eval/run_eval.py
python server.py  # then open http://localhost:8000/app/
```
