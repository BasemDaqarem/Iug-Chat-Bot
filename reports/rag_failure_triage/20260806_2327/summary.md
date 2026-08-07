# RAG failure triage — 2026-08-06 23:27

Evaluated three regressions against the live local v5 index (13 files, 642
chunks): multi-faculty follow-up binding, multi-constraint scholarship
eligibility, and a conceptual university-choice question.

- `conversation_frame`: 1 primary failure (stale entity anchor provenance).
- `evidence_sufficiency`: 1 primary failure (faculty used as scholarship record identity).
- `semantic_planner`: 1 primary failure (covered deterministic fragment remained unresolved).
- Final rejected answers: 0.
- External-service anomalies: reranker timed out twice on the final scholarship
  run, then the circuit-breaker fallback still produced a grounded answer.

All three live regressions now answer without generic conflict/missing-data or
clarification text. Exact university facts remain evidence-bound.
