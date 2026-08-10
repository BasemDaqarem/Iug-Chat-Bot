# Proposed changes and disposition

## Accepted and implemented

1. Replace the discovery-only eligibility algorithm with the same public constraint kernel used by targeted eligibility.
2. Enumerate a corpus-derived, RBAC-authorized program roster and retain branch-only rules even when a numeric rule is absent.
3. Treat `final_eligible is True` as the only discovery membership condition. Missing or conflicting constraints remain non-members and prevent completeness.
4. Transport structured result-set state directly; keep Arabic rendering as an Answer-LLM view and legacy text parsing only as fallback.
5. Reuse validated members/count/completeness for count and exhaustiveness; invalidate them on explicit rate, branch, or degree changes.
6. Keep Semantic authority by default. Permit a bounded operation correction only after the active set is structurally validated and explicitly referenced.
7. Separate authority diagnostics so validated state is never reported as a deterministic victory.
8. Add stable guest conversation identity to plan-cache scope while preserving RBAC/access-scope hashing.
9. Keep the single-pass cost profile: one Semantic Planner call, one Answer-LLM call, no verifier, no voting, no default reranker, and no added retrieval wave.

## Production-found follow-up repair

The first deployment proved the shared evaluator and state reuse but exposed a Semantic operation mismatch for an incomplete set. The smallest general repair was applied in `45de00d`: bounded operation proof now runs only after active-set validation and may correct `count`/`list` to `exhaustiveness`. Incomplete-set generation receives the structured confirmed/indeterminate/unevaluated counts and may not claim completeness.

## Deliberately not changed

- No Engineering-, Medicine-, Literary-, or phrase-specific admission rule was hard-coded.
- No retrieval, reranking, RBAC, EvidenceMap taxonomy, or canonical fee relationship redesign was performed.
- The final correct exhaustiveness answer was somewhat verbose and repeated the verified list. Per product direction, this is accepted as presentation variance because the operation, state, constraints, counts, and conclusion were correct; it is not recorded as a layer failure.
