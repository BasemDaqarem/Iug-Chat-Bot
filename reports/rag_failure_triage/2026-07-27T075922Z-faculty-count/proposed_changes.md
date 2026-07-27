# Proposed Changes

## Smallest general fix

1. Introduce `faculties` as a deterministic conversation, claim, and semantic field instead of treating plural faculty-catalog questions as `programs`.
2. Treat Arabic count words such as `عدد` and `العدد` as operator words, not entities.
3. Expand faculty catalog/count queries with faculty-specific coverage terms.
4. Keep the structured admission resolver limited to admission and program claims so a university-wide faculty question cannot collapse to one program record.
5. Require explicit numeric faculty-count evidence or complete-catalog evidence before the faculty evidence contract is sufficient.
6. Apply numeric contradiction checks to common Arabic count forms, including `عدد الكليات` and `كم كلية`.

## Intentionally unchanged

- No source document was edited.
- No answer fact was hardcoded.
- No generation prompt was changed.
- No new LLM call was introduced.
- Named-faculty program questions remain in the `programs` domain.
- Admission questions that mention faculties still use the admission flow.

## Files

- `app/conversation_frame.py`
- `app/query_rewrite.py`
- `app/semantic_rag.py`
- `app/evidence_contract.py`
- `app/chatbot.py`
- `app/answer_check.py`
- `tests/test_adaptive_rag.py`
- `tests/test_query_rewrite.py`
- `tests/test_answer_check.py`
- `tests/test_chat.py`

## Verification gates

- Deterministic planner and rewrite tests for count, list, and named-faculty program variants.
- Evidence-contract tests that reject one IT program as proof of the university-wide count.
- Numeric contradiction tests for three Arabic count phrasings.
- Chat integration test proving that faculty count bypasses the admission resolver.
- Full local test suite.
- Live browser tests for `عدد الكليات` and `كليات الجامعة`.
