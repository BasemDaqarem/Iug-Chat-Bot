# Proposed and implemented changes

1. In `conversation_frame`, recognise a corpus-backed programme plus a multi-field admission profile as one closed bachelor application intent.
2. Materialise independent claims for cutoff, fee, requirements, and registration link instead of relying on the optional semantic planner.
3. Keep bare `كيف أسجل؟` ambiguous and keep course markers such as `مساق` on the semester-registration path.
4. Resolve broad IUG choice/advantages language to one general RAG claim, while leaving named competitors to comparison and registration failures to procedures.
5. In `query_rewrite`, infer the new-student lifecycle from cutoff/requirements bundles, preserve neutral programme facts, drop course-only chunks, and hide study-plan resources from a registration-link request.
6. Preserve code-owned soft collection preferences when semantic `assist` adds its own preferences or returns an empty list.
7. Add focused positive and negative regressions. Do not add an LLM call, modify approved facts, expand `top_k`, or change `SEMANTIC_PLANNER_MODE=assist`.
