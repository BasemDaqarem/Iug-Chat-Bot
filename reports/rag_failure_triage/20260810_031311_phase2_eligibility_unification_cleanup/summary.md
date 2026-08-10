# Phase 2 architectural cleanup — unified eligibility and verified result-set state

## Outcome

The review finding was real and high-severity for admission correctness, but it was not a security exploit. Targeted eligibility and discovery had independent rule-processing paths, so a branch-only restriction could be honored by one path and dropped by the other. The implementation now has one structured constraint evaluator for targeted programs, faculty aggregation, and authorized-roster discovery.

The first production validation of the cleanup also exposed a narrower follow-up defect: on an incomplete verified set, the Semantic Planner classified `في غيرهم؟` as `count`, and the bounded verified-state fallback did not correct an already-coherent Semantic operation. Commit `45de00d6cb1e9bdb2b1c829d7465a578a28014e4` fixed that arbitration and made incomplete-set exhaustiveness wording explicitly non-conclusive.

## Earliest faulty layers

1. `structured_resolver`: discovery filtered facts independently and could discard a branch-only rule when its numeric threshold was absent.
2. `state_transport`: structured members/count/completeness were rendered as Arabic and parsed back into state.
3. `semantic_state_arbitration`: a bounded exhaustiveness phrase on a validated active set could not correct a Semantic `count`/`list` mismatch.
4. Contributing observability and isolation issues: validated state could be labeled as a deterministic victory, and guest plan-cache identity lacked a stable conversation namespace.

## Implemented architecture

- `evaluate_program_constraints()` is the single eligibility kernel and exposes evaluator version `structured-admission-constraints-v2`.
- Targeted program, faculty, and discovery paths all call the same evaluator.
- Discovery enumerates an authorized corpus-derived roster. Missing or indeterminate rules prevent false completeness instead of silently admitting a program.
- `EligibilityResultSet` carries members, filters, count, completeness, evaluator version, index/access provenance, and unresolved counts directly through runtime state and traces.
- Count and exhaustiveness follow-ups reuse the same structured active set when constraints, index version, and RBAC scope match. Explicit rate/branch/degree changes invalidate the members and recompute.
- Bounded lexical operation recognition can override Semantic meaning only when the active set passes structural validation. Fresh unresolved phrases cannot manufacture exhaustiveness.
- Diagnostics distinguish `semantic_model`, `validated_active_reference`, current explicit facts, corpus validation, and legacy deterministic interpretation.
- Guest requests use a stable opaque conversation namespace in plan-cache identity without treating assistant prose as authoritative state.
- No additional planner, verifier, reranker, or retrieval wave was introduced.

## Regression and build evidence

- Semantic slot/runtime contract tests after the production-found follow-up fix: `67 passed`.
- Full repository suite: `283 passed in 11.54s`.
- `git diff --cached --check`: clean before commit.
- Final code commits: `11356bec5d3682544302e50fde0b41ed81a8b7d8` and `45de00d6cb1e9bdb2b1c829d7465a578a28014e4`.

## Production validation

Render deploy `dep-d9shb4gu01pc73e73hv0` reached `live` for commit `45de00d6cb1e9bdb2b1c829d7465a578a28014e4`. `/health` then reached `ready` with 13/13 dense-index collections and 642/642 indexed chunks at index version `df202d5024f53346747419b1dfc901567199e2693af127a1c8b9833f147363e4`.

- Engineering, literary branch, rate 100 — trace `0cb5aa5c88ad423fa77876e44e588a57`: the faculty roster contained exactly 15 evaluations; every rule included scientific, none accepted literary, every branch check failed, and every final eligibility value was false. Aggregate status was `eligible_for_none`, completeness true.
- Human Medicine, literary branch, rate 100 — trace `15c2d74fc9a44ff19d7fbb5eb06e9e7d`: one program evaluation; rate and degree passed, branch failed against scientific-only acceptance, final eligibility false, completeness true.
- Literary discovery, rate 100 — trace `1f4c19d5839646158bc1d9d22fa5aa02`: shared evaluator produced 46 confirmed members, four indeterminate programs, two unevaluated catalog programs, and therefore `completeness_verified=false`.
- Count follow-up — trace `d1b65ed33cad46b2a5e97d09b2d4ef21`: reused the same 46-member state with operation `count`, source `validated_active_reference`, and `deterministic_won=false`.
- Exhaustiveness follow-up — trace `39e435e1741440f3aeb3f67bcb43dd7b`: reused the same state with operation `exhaustiveness`; the answer correctly declined to assert a complete result and preserved the 46/4/2 qualification. The answer was verbose but correct; this was not treated as a layer failure.

Each final production trace used two LLM calls total (Semantic Planner plus Answer LLM), one generation, no online semantic verifier, and no reranker.

## Privacy and workspace scope

No raw production answers, questions, or member lists are committed. Only trace IDs, structural assertions, counts, timings, deployment metadata, and non-secret hashes are stored. Unrelated dirty and untracked workspace files were not staged or modified.
