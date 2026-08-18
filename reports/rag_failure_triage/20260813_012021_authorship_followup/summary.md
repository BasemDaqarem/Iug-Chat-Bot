# Project-authorship follow-up triage

- Primary layer: `intent_routing`
- Confidence: high
- Findings: 1
- Rejected answers: 0
- Service errors: 0
- Timing anomalies: 0
- Latency comparison: no latency baseline available

## Earliest faulty transition

For «مين هم؟», Semantic correctly returned `scope=outside_university`, `answer_mode=direct`, `context_mode=followup`, and the same 37-character project-authorship answer used by the successful preceding turn. The direct-answer gate then rejected it solely with `reason=university_context`, because the deterministic frame treated the pronoun as a historical follow-up. The fallback RAG path selected seven unrelated evidence items and the answer LLM attributed development to OpenAI.

The failure therefore occurred after correct Semantic interpretation and before retrieval; retrieval and answer generation were downstream symptoms.

## Fix

The Semantic prompt now explicitly distinguishes:

- a generic authorship pronoun follow-up such as «مين هم؟», which keeps the project identity summary and never infers a model provider;
- an explicit university-team detail request such as «مين طورك من الجامعة؟», which remains on RAG so the existing names and contacts response is preserved.

The direct-answer safety gate accepts the exact code-owned authorship summary despite stale university history, but still rejects it when the current question itself names the university. The summary string now has one source of truth in `app.prompts`.

## Verification

- Before fix: the new regression failed because the prompt lacked follow-up/detail guidance; the direct route also rejected the exact Semantic answer under university history.
- Focused contracts after fix: 68 passed.
- Full suite after fix: 292 passed.
- No new LLM call, retrieval call, reranker pass, corpus fact, or final-answer template was added.
- The generic follow-up now uses the existing Semantic LLM answer directly; the detailed university request still reaches the existing answer LLM through RAG.
