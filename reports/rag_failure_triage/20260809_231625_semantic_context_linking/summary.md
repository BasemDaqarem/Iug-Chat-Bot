# Semantic Context-Linking Regression Triage

- Production trace: `973c3863ca8f497bbf648f9101ac3a79`
- Branch/HEAD diagnosed: `agent/semantic-authority-diagnostics-copy` at `f48e0b360ff0060c02b1a47edc978055336b3fac`
- Primary failure layer: `conversation_frame`
- Contributing layers: `query_rewrite`, post-Semantic reconciliation, QueryPlan projection
- Confidence: high

## Executive summary

The Semantic planner produced the correct conversation reading. The first incorrect transition occurred after that result: `semantic_slot_contract` required the provider's raw JSON to satisfy an all-or-nothing closure schema, then preserved only selected fields when closure failed. The downstream reference gate additionally required deterministic context and lexical history detection, so a strong Semantic follow-up could not establish dependency on a validated recent anchor by itself.

This is not a retrieval, reranking, data-coverage, answer-generation, or latency failure. The fix belongs at the Semantic reconciliation/context boundary and must preserve the accepted decision as one coherent unit through QueryPlan.

## Before-fix transition

| Stage | Context | Entity/claim | Query | Result |
|---|---|---|---|---|
| Raw Semantic | `followup`, confidence `0.92` | branch + program; admission claim linked to program | 110 chars, hash `2074ab...fb1e74` | Correct |
| Deterministic reading | `independent` | general lexical projection | 3 chars, hash `d8b163...403c` | Weak fallback |
| Effective Semantic | `independent`; closed decision absent | program relationship lost | deterministic hash won | First incorrect transition |
| QueryPlan | `independent`, `is_followup=false` | claim entity `null`; no history IDs | deterministic query | Wrong execution plan |

## Root cause

1. `_closed_reading_reason` treated every raw provider key as mandatory and required exact raw/validated component counts. An omitted optional/defaultable property or one rejected entity dimension invalidated the whole reading.
2. `_apply_field_authority` then copied fields/claims/operation/domains selectively but did not close and project context/query/entity together, creating a hybrid decision.
3. `semantic_rag.reference_dependency` required both a deterministic follow-up classification and `needs_history_context(question)`. Those weak lexical signals acted as vetoes against a high-confidence Semantic follow-up.
4. A rejected academic entity caused global context/query fallback even when the rejected value did not contaminate those dimensions.

## Implemented general fix

- Build closure first from the normalized, validated Semantic result after the regular parser/contracts.
- Use raw provider JSON for confidence/provenance and narrowly validated text refinements; retain a safe compatibility fallback for internally contradictory legacy dimensions.
- Default omitted optional collections such as `unresolved_clauses` instead of rejecting the reading.
- Merge academic entities per role; rejection of one role cannot erase another validated role or scalar state.
- Treat one validated recent user/Semantic-state anchor plus a strong Semantic reference mode as sufficient context dependency when no explicit new topic is present.
- Preserve deterministic reference signals only as fallback.
- Keep current explicit entities authoritative and convert genuinely multi-anchor references to clarification.
- Sanitize only a query containing a rejected entity; keep an unrelated Semantic query.

## Protected behavior

No new wrapper, LLM call, retry, vote, verifier, reranker, or Top-K change was introduced. RBAC/access scope, literal rate/branch/degree facts, exact-set semantics, active result sets, current-topic switches, ambiguity barriers, and v9/v10 link/compound-evidence behavior remain unchanged.

## Timing analysis

The failing turn took `3544 ms`: retrieval `2656 ms`, answer pipeline `888 ms`, external services `2579 ms`, and local processing `965 ms`. It used two embedding calls for two queries, one Semantic planner call (`1077 ms`), one answer call (`590 ms`), zero repair/verifier calls, zero reranker calls, and zero recorded service errors. Timing is not causal.

## Verification

- Baseline focused suite before the fix: `82 passed`.
- Post-fix focused Semantic/context suite: `86 passed`.
- Post-fix full repository suite, including existing untracked authority/topic-switch regressions: `236 passed`.
- Code commit `1d69971d5a1a0a4e2ca1146cb8df55291a29061a` auto-deployed successfully as Render deploy `dep-d9se59u417fc73b04aq0`.
- Fresh live replay passed on follow-up trace `64f3b50344994f54a6a60cc0f2becad7` (anchor trace `b880b1bccb0f45a0a45dda754ab3d675`). Semantic classified the turn as `followup` at confidence `0.92`; deterministic classification remained `independent`; the effective result stayed `followup` with `deterministic_won=false`.
- The effective and model standalone-query hashes matched, the QueryPlan was `is_followup=true`, one prior history turn was used, the inherited academic entity remained in the claim/plan, and the effective Semantic decision was closed with no clarification.
- The live turn retained the existing single-pass call shape: one Semantic planner call, one answer-generation call, zero verifier/repair/reranker calls, and zero recorded errors.

## Evidence files

- `normalized_trace.jsonl`: privacy-safe normalization of the production trace.
- `trace_validation.json`: schema/timing coverage validation.
- `timing.csv`: normalized component timings.
- `findings.jsonl`: canonical confirmed finding.
- `regression_cases.jsonl`: architecture-level regression requirements.
- `raw_trace_manifest.json`: source provenance and hashes.
- `live_validation.json`: post-deploy replay identifiers and structural assertions.
