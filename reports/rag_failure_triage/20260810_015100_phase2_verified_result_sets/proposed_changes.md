# Phase 2 accepted changes

The following architecture changes were selected and implemented.

## Evidence integrity

- Preserve explicit canonical relationship states instead of collapsing a relationship into a generic resolved flag.
- Keep evidence validation advisory but structurally observable; generation remains allowed only with sufficient mapped evidence.

## Eligibility

- Parse admission policy into per-program rate, branch, and degree constraints.
- Evaluate every applicable constraint independently and intersect the outcomes.
- Use canonical program-catalog rosters as the denominator for faculty-wide claims.
- Treat a branch-only rule as conclusive for a mismatching branch even if no numeric threshold exists.
- Return a qualified/indeterminate result whenever roster coverage or any child outcome is incomplete.
- Protect the confirmed domain rules: Engineering has 15 bachelor programs and all require scientific; Medicine accepts scientific only.

## Verified result sets

- Persist typed members, unique count, completeness, filters, index version, and access-scope hash.
- Reuse the set for count and exhaustiveness operations only when identity and scope still match.
- Invalidate and recompute after an explicit rate, branch, or degree change while inheriting unchanged constraints.
- Redact member contents from production traces.

## Transport and model boundaries

- Permit guest history items up to 20,000 characters so a real prior list can reach the conversation layer.
- Clip history to the existing model-facing bound before planner or answer generation.
- Keep the accepted two-call online path: one planner and one answer generation. Do not introduce a verifier, reranker, or second generation pass.

## Acceptance evidence

- `263 passed in 6.00s` across the full suite.
- Ready live deployment `dep-d9sgb20u01pc73e6emkg`.
- Live structural traces prove Engineering 15/15 rejection for literary, Medicine rejection for literary even at rate 100, stable count/exhaustiveness reuse, and correct recomputation from 79 to 67 to 44 after constraint changes.

No further Phase 2 code change is proposed from the validated cases. New failures should be triaged at their earliest faulty layer and added as generalized regressions rather than special-cased response text.
