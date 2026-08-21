# Proposed and implemented changes

1. Keep IUG-specific facts evidence-bound, but allow stable general field-focus and career-direction differences in academic programme comparisons.
2. Restore a deterministic programme only when it is explicit in the current turn, uniquely resolves in the live corpus vocabulary, and the turn is not a comparison.
3. Let the recovered programme own final subject and eligibility projection so a later null semantic slot cannot erase it.
4. Treat omitted branch as unknown, not failed; state the branch requirement conditionally and retry generation that invents a failing branch.
5. Normalize institutional phrase variants without reverting to a first-seen colloquial corpus spelling.
6. Build a distinct retrieval query for every comparison entity using an explicit side marker while retaining the full comparison question.
7. Extend plural comparison follow-ups with exactly one current explicit programme, remove parent-faculty noise promoted from history, and route validated all-programme comparisons through entity-bound programme evidence.
8. Keep `SEMANTIC_PLANNER_MODE=assist`; add no extra planning LLM call and hard-code no programme values or answer text.
