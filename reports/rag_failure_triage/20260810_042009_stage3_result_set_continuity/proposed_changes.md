# Implemented architectural changes

1. Extend the Semantic Planner contract with `reference_target`, `reference_confidence`, and the `exhaustiveness` operation.
2. Let a coherent high-confidence Semantic decision bind a compatible validated active set without a lexical gate; retain lexical logic only as a bounded fallback.
3. Require canonical evaluator authority/version for eligible-program state and a validated structured-result authority marker for other collection kinds.
4. Carry safe result-set diagnostics through QueryPlan while removing raw members from QueryPlan and planner trace metadata.
5. Execute bound count/list/exhaustiveness directly from validated state. Reuse unchanged state; dispatch constraint recomputation to the owning structured resolver.
6. Preserve architecture ownership: eligibility membership remains in the canonical evaluator, while result-set runtime owns reuse, invalidation, count, list, and exhaustiveness.
7. Produce first-class structured state for metadata-enumerated program catalogues so the optimization is not eligibility-specific.
8. Skip ordinary search, embeddings, reranker, parent expansion, and evidence retry for a satisfied pure set operation.
9. Build an authoritative `structured_answer` contract from the unbounded verified state, never from rendered text or Top-K chunks.
10. Run exactly one Answer LLM call, then deterministically detect count/list/completeness contradictions. Accept correct verbalization unchanged; use the smallest mechanical fallback on mismatch.
11. Persist the newly recomputed state as the next active set and expose reuse/recompute/invalidation reasons in safe diagnostics.

No new Arabic follow-up phrase list, verifier LLM, retry generation, hardcoded count, Top-K increase, or second eligibility algorithm is introduced.
