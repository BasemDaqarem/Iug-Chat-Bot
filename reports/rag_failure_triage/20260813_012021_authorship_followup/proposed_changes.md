# Accepted changes

1. Add an explicit Semantic instruction for generic authorship pronoun follow-ups and for explicit university-team detail requests.
2. Store the generic project-authorship summary once in `app.prompts` and reuse it in Semantic policy and direct-route validation.
3. Let the exact benign Semantic authorship answer pass stale historical university context, while current explicit university wording continues to force RAG.
4. Add regression coverage for both the generic follow-up and the protected detailed-team route.

No retrieval, ranking, corpus, answer-generation prompt, or LLM-call-count change is proposed.
