# Applied minimal change

1. Detect a study-plan request whose only canonical claim is `link` and keep
   the programme as the claim entity rather than a second requested field.
2. Read one authorized v2 academic-program record by canonical programme and
   degree. Pass that record to the existing final LLM as evidence.
3. If the exact record has no `study_plan_url`, keep that record so sibling
   variants cannot supply their URLs.
4. If the name is ambiguous or cannot be resolved from the corpus vocabulary,
   use the existing retrieval path unchanged.
5. When exact evidence is found, skip hybrid retrieval, evidence retry, and
   reranking. Keep the semantic-planner and final-answer LLM calls unchanged.

No embeddings, BM25, RRF, top-k, reranker threshold, corpus, context budget,
general prompt, or answer-generation logic is changed.
