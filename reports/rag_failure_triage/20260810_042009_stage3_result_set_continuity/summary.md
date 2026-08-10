# Stage 3 — Semantic result-set continuity

## Outcome

The confirmed production failure was architectural, not a missing university fact. A canonical eligible-program set could survive one follow-up and then disappear on a semantically equivalent wording. Once `referenced_result_set` became empty, ordinary Top-K evidence replaced first-class collection state. A separate failure allowed the Answer LLM to contradict a correct structured count of 79.

The repair integrates collection references into the existing Semantic/QueryPlan/runtime path:

- Semantic meaning selects `result_set` and the current set operation.
- deterministic validation supplies or rejects the referent;
- canonical set state is transported through QueryPlan without raw members in trace metadata;
- count/list/exhaustiveness execute directly over validated state;
- eligibility constraint changes invalidate and recompute through the canonical evaluator;
- a reusable structured-result protocol also covers metadata-enumerated program catalogues;
- Answer Generation receives an authoritative structured contract;
- a deterministic post-generation integrity check accepts a correct answer and repairs a mechanical contradiction without another LLM call.

## Baseline production evidence

| Trace | Effective operation | Bound set | Count | Embeddings | Reranker | Total |
|---|---:|---:|---:|---:|---:|---:|
| `1584a5a84221438395f377d7e921757c` | exhaustiveness | yes | 79 | 2 | 0 | 5361 ms |
| `43fb58d57d6643c0accf488f7495aebb` | count | yes | 79 | 1 | 0 | 3624 ms |
| `4af59fa63c724a77bedbcb7082ac9a61` | count | no | — | 4 | 1 | 6381 ms |
| `5ab617dc22124b41b94f834fd2f86104` | count | no | — | 2 | 0 | 3860 ms |

Trace `43fb...` proves the structured layer had the correct count and completeness while the final answer still reported it as unspecified. Traces `4af...` and `5ab...` prove the set reference disappeared before runtime execution and ordinary retrieval resumed. Trace `1584...` is a control showing that the old path could bind the set for a narrow wording, but still paid avoidable embedding cost.

## Earliest faulty layers

1. `structured_resolver`: a coherent Semantic follow-up was still gated by lexical result-set detection, so valid state did not always reach QueryPlan.
2. `answer_generation`: the online integrity path was advisory even for mechanically authoritative structured values.
3. `semantic_planner` contributed on a list-like variant by selecting count; the Stage 3 schema now explicitly represents `reference_target=result_set` and count/list/exhaustiveness.

Retrieval and timing were downstream symptoms, not the primary correctness cause.

## Local validation

- Targeted Stage 3 result-set tests: 16 passed.
- Semantic slot/runtime/set/plan/closure/diagnostics/contract batch: 120 passed.
- Eligibility and canonical-roster batch: 85 passed, including all 15 engineering programmes and the scientific-only engineering/medicine rules.
- Neighboring regression batch: 93 passed.
- Final focused Stage 3 batch: 91 passed.
- Full local suite: 299 passed.
- Live post-deploy verification was intentionally skipped at the user's request; no post-deploy trace is claimed in this report.

## Data safety

No raw production questions, assistant answers, member lists, or sensitive session identifiers are stored in this report. Trace IDs, counts, layer classifications, timings, hashes, and safe provenance are sufficient for audit.
