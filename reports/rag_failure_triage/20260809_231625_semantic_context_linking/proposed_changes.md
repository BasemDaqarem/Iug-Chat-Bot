# Proposed and Implemented Changes

## `app/semantic_slot_contract.py`

- Make the normalized, contract-validated Semantic result the primary closure candidate.
- Stop requiring literal presence of every raw JSON property and exact raw-to-validated list lengths.
- Merge and validate entity roles independently so one rejected role does not erase unrelated entities or scalars.
- Preserve claim/entity/query relationships when validated; sanitize only contaminated dimensions.
- Continue rejecting genuinely low-confidence, clarifying, ambiguous, invalid-operation, unresolved, claim/field-contradictory, and incomplete comparison readings.

## `app/semantic_rag.py`

- Resolve the latest reference only from prior user turns and their structured planning summaries; never from assistant prose.
- Accept strong Semantic `followup|correction|assistant_reference` plus one safe recent anchor even when deterministic context is `independent` and lexical history detection is false.
- Keep the old deterministic condition as fallback.
- Block history inheritance when the current turn explicitly names a different entity.
- Preserve genuine multi-anchor ambiguity as clarification.
- Fall back from a Semantic query only when it contains a rejected entity value.

## `tests/test_semantic_decision_closure.py`

- Add architecture regressions for Semantic/deterministic disagreement, missing optional raw schema, query survival, entity projection, current entity precedence, genuine ambiguity, and dimension-local entity rejection.

## Performance and safety budget

- LLM calls: unchanged (`1` planner + `1` answer on the observed route).
- Reranker/Top-K: unchanged.
- Network services: unchanged.
- RBAC and metadata allow-lists: unchanged.
- Expected added work: bounded dictionary/list validation over existing in-memory state only.
