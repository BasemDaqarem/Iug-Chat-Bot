# RAG Failure Triage Report

## Run metadata

- Timestamp: 2026-08-21 20:33:38 Africa/Cairo
- Repository revision: `bb76ccb2dd4f4f20f13abc5b84927b1ddb075287` on `bot-enhancement` (working-tree fix)
- Corpus/version: Render Qdrant index ready; local index `df202d5024f53346747419b1dfc901567199e2693af127a1c8b9833f147363e4`, 13 public collections / 642 chunks
- Model/config: answer `openai/gpt-oss-120b`; semantic planner mode remains `assist`
- Final-answer cache: bypassed by product policy
- Input: user transcript plus live Render and local `/api/chat/guest` reproductions
- Questions evaluated: 4 positive failures and 3 negative clarification/resource controls

## Executive summary

- Primary-layer counts: `conversation_frame=4`
- Confidence counts: `high=4`
- Rejected answers: 0
- External-service errors: 4 pre-fix assist-planner failures (`reasoning_budget_exhausted`)
- Timing anomalies: pre-fix semantic planner dominated all four turns (7.3–16.9s); it exposed the deterministic fallback defect
- Missing instrumentation: after-fix HTTP totals and trace IDs are preserved; detailed post-fix component timing is available in runtime logs but not returned by the public guest schema

## Findings

### Registration bundle: Arabic and architecture

The approved corpus already contained Arabic fee/cutoff data (18 JOD, 65%) and architecture fee/cutoff data (28 JOD, 80%). The deterministic plan nevertheless produced no closed admission bundle and treated `أسجل` as lifecycle ambiguity. When the optional assist planner failed, the answer asked a needless clarification or omitted a requested fact. The architecture follow-up then retrieved 28 JOD, proving source coverage.

Primary layer: `conversation_frame`. Contributing layers: `semantic_planner`, `timing_external_service`; the registration-link subtype also exposed `source_link_metadata` risk because neighbouring study-plan URLs could satisfy a generic link claim.

Implemented fix: resolve a unique corpus programme plus two or more explicit admission-profile fields into typed `admission_cutoff`, `fee`, `requirements`, and `link` claims with bachelor scope. Resolve the lifecycle as new-student application, keep neutral programme facts, reject course-registration evidence, and remove unrequested study-plan URL lines. No value or URL is hard-coded as an answer.

### University choice and advantages

Both questions were complete broad requests about IUG advantages. The deterministic plan returned no claim and the failed assist planner left the Answer LLM in clarification mode. A specific named competitor still belongs to the comparison path, while an unnamed “other university” does not prevent an evidence-backed IUG overview.

Primary layer: `conversation_frame`. Contributing layers: `semantic_planner`, `timing_external_service`.

Implemented fix: create one general, evidence-backed advantages claim only when the question has an institution subject and either explicit advantage language or a non-troubleshooting “why choose/enrol” construction. Registration failures such as `ليش ما بقدر أسجل؟` remain procedural.

## Timing summary

See `timing.csv`. Pre-fix correctness depended on an optional planner that failed after consuming most of the wall time. Post-fix plans close deterministically, so planner failure can no longer erase the claims; the existing single Answer-LLM call remains unchanged.

## Verification

- New focused suite: 11 tests pass.
- Relevant semantic/RAG suites: 178 tests pass before the final resource fix and 108 focused tests pass after it.
- Full repository suite: `463 passed, 1 skipped`.
- Local ready check: HTTP 200, `index_ready=true`, 13 files, 642 chunks.
- Final local answers: Arabic 65% / 18 JOD without clarification; architecture 80% / 28 JOD without clarification; both advantages questions answered directly.
- Resource invariant: “registration link” no longer exposes neighbouring `study_plan_url` values. If no direct application-form URL is evidenced, the answer may explicitly say so.

## Residual risks

- The corpus has no consistently identified direct, programme-specific application-form URL. The bot should continue distinguishing a portal/guide from a direct form rather than inventing one.
- Broad advantages retrieval can still include operational facts alongside institutional strengths. The correctness failure (clarification loop) is fixed; a future RAG evaluation can score relevance/conciseness separately.
- Render deployment validation remains required after this working tree is committed and deployed.
