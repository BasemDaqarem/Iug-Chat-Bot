# Advantage-follow-up regression triage

- Primary layer: `context_builder`
- Confidence: high
- Affected traces: `1a3b198f164d429e963002d7bd8756ca`, `b93b6b935db545feae6ecd69acaca4fa`, `3ec2a67e6665447a96bee06c330f1db3`, `197c79186d4f4e57ba3476d384d5b8fa`
- Rejected answers: 0
- Service errors: 0
- Timing anomalies: the fourth turn spent 28,803 ms in answer generation, but completed normally; this did not cause the correctness failure.
- Latency comparison: no latency baseline available.

## Evidence

The three follow-ups were correctly resolved as `context_mode=followup`, `operation=list`, `requested_fields=[general]`, with the validated `advantages` concept inherited from conversation state. Retrieval selected 19 evidence IDs on each follow-up. Despite that, every trace lacked `concept_result_set`, proving that the evidence-continuity context hook did not run.

Code inspection found that the hook read `operation` and `requested_fields` from serialized `QueryPlan` metadata. Those properties do not exist on `QueryPlan`; the authoritative values live in `planning_summary`. The hook therefore returned before filtering unseen evidence or adding bounded concept state to the prompt.

## Fix and verification

The hook now reads semantic execution fields from `planning_summary`, with a compatibility fallback to legacy metadata and canonical QueryPlan claims. A regression test reproduces the real conversation wording, proves unseen-evidence batching across turns, and proves exact-link requests remain excluded.

- Before fix: new regression test failed because all 10 chunks remained and no `concept_result_set` was created.
- After fix: focused contract/architecture suite: 68 passed.
- Full suite: 291 passed.
- Python compilation: passed.

No embeddings, BM25, RRF, reranker, top-k, corpus, answer generation, general prompt, LLM-call count, or context budget changed.
