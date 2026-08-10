# Phase 2 — Evidence Integrity, Eligibility, and Verified Result Sets

## Outcome

Phase 2 is complete on `agent/semantic-authority-diagnostics-copy`. The final runtime code is `6a28f77`; `0b78b6e` adds the explicit medicine/literary regression. The latter was deployed by Render as `dep-d9sgb20u01pc73e6emkg` and reached `live` with a ready Mongo index.

The repair keeps the existing single-pass architecture: one Semantic planner call, one answer-generation call, no online semantic verifier, and no reranker unless independently requested. Eligibility and list completeness are decided by deterministic structured evidence rather than by the answer model.

## Accepted domain facts

- The canonical Engineering bachelor roster contains exactly 15 programs.
- Every one of those 15 Engineering programs requires the scientific secondary-school branch.
- Human Medicine belongs to the scientific branch only; a literary student is ineligible even when the numeric rate requirement is satisfied.

These facts are evaluated as independent constraints. Passing the rate cannot compensate for failing the branch constraint.

## Earliest faulty layers and repairs

1. Canonical relationship evidence could be treated as resolved without preserving a precise relationship state. `6b175c2` made relationship support/conflict/missing states explicit and traceable.
2. Admission eligibility was being inferred from nearby prose or incomplete rows. `1cec7de`, `c8d3cf0`, and `cf2c2e3` introduced structured constraint intersection, qualified incomplete results, and measured faculty-wide conclusions against the authoritative program roster. Branch-only rules now remain usable when no numeric threshold is published.
3. Program lists existed only in generated text, so count/completeness follow-ups could not prove which set they referenced. `e3999ba` persists the verified member set, count, filters, access-scope hash, and index version in session state. Guest transport now accepts the full prior assistant answer while planner/answer prompts still receive bounded history.
4. Exhaustiveness follow-ups and explicit constraint changes were not distinct operations. `7826f8c` answers “any others?” from the verified active set; `945414c` invalidates and recomputes the set on rate, branch, or degree changes; `6a28f77` keeps the boolean completeness reply focused.
5. `0b78b6e` protects the medicine rule explicitly: literary is excluded at a rate of 100, while programs whose own structured rules accept literary remain eligible.

## Regression results

- Targeted admission/runtime/transport suite: `85 passed in 3.97s`.
- Full repository suite after the medicine regression: `263 passed in 6.00s`.
- `git diff --check` was clean for the task-owned changes.

## Live validation

All traces below used index version `df202d5024f53346747419b1dfc901567199e2693af127a1c8b9833f147363e4`.

- Engineering + literary, rate 87: trace `9d1a359d0fc74469a03fe42e456add2f` evaluated all 15/15 programs, found no missing or indeterminate rule, and returned `eligible_for_none`. Every program failed the branch constraint.
- Medicine + literary, rate 100: trace `e3da3f21dcd644ac86292fc2da0a07b3` evaluated 1/1 program. The rate constraint passed (`100 >= 90`), the branch constraint failed (`أدبي` versus accepted `علمي`), and the final result was `eligible_for_none`.
- Initial exact set, rate 75 + scientific: trace `6715047bfa134ae99742ceef187ca091` produced a complete verified set of 67 programs.
- Exhaustiveness follow-up: trace `fdd6609fc72d482e903d86f10666f5a5` reused that exact 67-member set and answered the boolean question without inventing additions.
- Constraint recomputation: traces `67c538016c4b4612a0692048d1a3a239`, `c8bf6008520f43c4ac95a22835b4d7a8`, and `829bb839871d4c7bb65b66c664d85c61` produced complete sets of 79 (rate 91/scientific), 67 (changed rate 75), and 44 (changed branch to literary), respectively.
- The final initial list response was 8,802 characters, proving that the guest history transport no longer rejects the old over-6,000-character follow-up chain.

Each final live trace had one answer generation, two total LLM calls (planner + answer), `reranker_status=not_requested`, and `semantic_verifier.status=disabled_online`.

## Privacy and scope

No raw production answer or member list is committed. The manifest stores trace IDs, structural assertions, timings, hashes, and deployment metadata only. Unrelated dirty/untracked workspace files were excluded from every task commit.
