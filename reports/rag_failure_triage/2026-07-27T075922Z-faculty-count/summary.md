# RAG Failure Triage Report

## Run metadata

- Timestamp: `2026-07-27T07:59:22Z`
- Repository revision: `d0ab1c526d1a55eebb722f79c29ada3cfb5ec337`
- Branch: `codex/rag-failure-triage`
- Corpus/index version: `c11d037c6c0fa12053b415cbe705b0fb8db2102257b9e2eb7b5b642f97fd82a3`
- Model: `openai/gpt-oss-20b`
- Pipeline: `bounded-agentic-rag-v4`
- Final-answer cache: not used
- Question evaluated: `عدد الكليات`

## Executive summary

- Primary failure layer: `query_rewrite` (1, high confidence).
- Contributing layers: intent routing, structured admission resolution, metadata filtering, and the evidence contract.
- Source coverage was complete before any code change: two approved sources explicitly state that the university has 11 colleges.
- The first incorrect representation was the deterministic query plan. It mapped `كليات` to `programs`, extracted `عدد` as an entity, and rewrote the question as a program/specialization query.
- The bad plan activated the admission-program resolver and selected IT-only evidence. Generation and verification were downstream symptoms.
- The fix adds a faculty catalog/count domain and strengthens deterministic evidence and number checks. It does not modify prompts, hardcode 11, or add LLM calls.

## Finding: `faculty-count-001`

### Expected behavior

Return `11 كلية` for the count question and return the complete list of 11 colleges for the list question.

### Observed behavior before

- Live behavior was nondeterministic at the answer layer: one run returned an incomplete IT-only answer and another run was rejected after verification.
- Both runs shared the same deterministic failure: the query was represented as a program question and retrieved IT-program evidence instead of university-wide faculty evidence.

### Root cause

`conversation_frame` and query rewrite had no distinct faculty-catalog representation. The plural token `كليات` was grouped with academic programs, while `عدد` survived as an entity. The resulting standalone query explicitly asked retrieval for programs, specializations, and pathways. The structured resolver then narrowed the context to a single program record.

### Implemented general fix

- Added `faculties` as a claim/domain/expected-answer type across deterministic planning and semantic schemas.
- Removed count operators from entity extraction.
- Added faculty-specific retrieval expansion.
- Prevented faculty catalog/count claims from entering the admission-program resolver.
- Made faculty evidence sufficient only when it contains an explicit count or a complete catalog.
- Extended numeric contradiction detection to bare and colloquial Arabic count forms.

### Timing

| Metric | Before | After |
|---|---:|---:|
| End-to-end total | 7,644 ms | 3,266 ms |
| Retrieval | 2,602 ms | 34 ms |
| Answer pipeline | 5,042 ms | 3,232 ms |
| External services | 7,537 ms | 3,223 ms |
| Local/unmeasured | 107 ms | 43 ms |
| Embedding provider calls | 2 | 0 |
| Embedding cache hits/misses | 0 / 2 | 2 / 0 |
| Reranker calls | 0 | 0 |
| Answer generation calls | 1 | 1 |
| Answer repair calls | 1 | 0 |
| Semantic verifier calls | 1 | 1 |

The after run used a warm embedding cache, so the latency difference is diagnostic context rather than a controlled performance benchmark. No service error caused the correctness failure. The stale Mongo governance snapshot in the rejected before trace was cached and non-causal.

### Verification

- Trace validation: both before and after records have complete core and timing fields with no validation warning.
- Full suite: `615 passed, 3 skipped`.
- Live browser, count: `عدد الكليات` → `عدد كليات الجامعة الإسلامية بغزة هو 11 كلية.`
- Live browser, catalog: `كليات الجامعة` → 11 colleges, including medicine through economics and administrative sciences.
- Named-faculty program queries remain classified as programs.
- Admission questions mentioning faculties retain admission routing.

### Residual risks

- The live provider can vary answer wording, but the selected evidence and numeric verification now constrain the fact.
- Other aggregate university nouns may need their own deterministic domains; the regression cases protect the faculty family specifically.
