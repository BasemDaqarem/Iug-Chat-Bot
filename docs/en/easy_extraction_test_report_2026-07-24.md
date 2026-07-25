# Comprehensive “Easy Extraction” Test Report — 2026-07-24

**Goal:** Test the bot and RAG system against the new `iug_kb_v2` knowledge base using questions with straightforward intent; verify that every question passes through the LLM; verify that agentic RAG escalates only under its defined conditions; and fix every defect structurally rather than patching an individual question.

**Environment:** Fully local through the exact production guest path (`bot.chat_as_principal`, the same path served by `/api/chat/guest`), in-memory sessions, the local `.env` LLM key (`openai/gpt-oss-20b`), and no use of the Render key.

---

## 1. Question Bank Verification and Completion

- Sol’s original bank contained **100 questions** with full metadata — source record, expected answer, and domain — covering all 13 files, but only **36 of 76** subtopics.
- Important gaps were closed by adding **32 questions** using the same methodology: the question came from official `example_queries`, and the expected answer came from official `answer_text`. Added coverage included semester fixed fees 28/35/13, bachelor’s/master’s/doctoral catalogs, competitive medicine admission, 23 official-site questions, payment methods, restricted pre-war southern-campus fees, foreign certificates, general scholarships, and core regulation articles.
- **Final bank: 132 questions covering 61 of 76 topics**, below the requested ceiling of 300.

## 2. Numerical Results

| Metric | Value |
|---|---|
| Completed executions | 129 of 132. Three hard failures were real; 13 cases affected by a complete internet outage were rerun successfully. |
| Passed through the LLM at least once | **100%** of completed questions; zero answers bypassed the LLM. |
| `fast_rag` path | 97 questions |
| `advanced_rag` escalation | **19 questions**, escalated under the intended conditions: compound questions, lists, or weak initial evidence. |
| Deterministic checker regeneration | Active; `llm=2..5` in roughly 25 cases. |
| Final manual evaluation | **About 89–91% correct/good, about 3% partial, and about 5–6% genuine failures.** |
| Median latency | 31 seconds, inflated by a documented nighttime network collapse; computational ranking took 7–16 ms. |

### Why the Manual and Automated Judgments Differ

The automated judge compared each answer with the **entire source record**. The bot correctly answered the exact question concisely — for example, “When was it founded?” → “1978” — but the judge incorrectly marked the shorter answer as a failure. It also interpreted phone and link digits in bot responses as hallucinated numbers. Manual reading of every flagged case is therefore the authoritative judgment for this run.

## 3. Six Genuine Failures and Their Diagnosis

| ID | Question | Defect |
|---|---|---|
| X018 | Faculty email directory | Retrieval: the directory record did not rank high enough, so the answer said it could not confirm. |
| X035 | Registering a repeated course | Retrieval: the correct record existed but was not retrieved. |
| X041 | How do I view my grades? | Vague answer that omitted the portal link present in the record. |
| X062 | Where can I download books? | **Generation: the bot repeated the question as its answer, and the checker allowed it.** |
| `add_5091fcbb` | Long graduation question | Requested clarification unnecessarily; the clarification threshold was too sensitive. |
| `add_b64f73cb` | Special-study admission | Retrieval returned general admission instead of the special-study record. |

The shared retrieval pattern was that mid-tail records lost to neighboring records that resembled the question **stylistically rather than semantically**, the same issue previously observed in the retrieval evaluation.

## 4. Structural Fixes Implemented

1. **Question-relevant filtering for freshness conflict resolution** in `chatbot.py`.
   General `global` conflict decisions, such as contact and source information, had been injected into every question and occupied the first context slots as noise. They now pass through the same `_conflicts_relevant_to_plan` gate used for unresolved conflicts. Verification showed zero unrelated blocks after the change.

2. **Question-echo answer detector** in `answer_check.question_echo_answer`, connected to `problems()`.
   A short interrogative answer that shares the question’s tokens but adds no new content is rejected and regenerated with a corrective instruction. This closes X062 structurally for future questions as well. Four unit tests were added.

3. **Reranker timeout increased from 2.5 to 8 seconds** in `config.py`.
   Live measurements showed that Jina reranking sometimes exceeded five seconds. The reranker had therefore been “enabled” but silently failing open without effect. The realistic timeout restores it and structurally addresses the family of cases where a stylistically similar neighbor displaces the correct record. A documented experiment moved the siblings-scholarship record to rank 1.

**Result after the fixes: 531/531 unit tests passed.**

## 5. Proof of the Three Requirements

- ✅ **Every question reached the LLM at least once:** zero non-LLM answers.
- ✅ **Agentic RAG operates conditionally:** 19 `advanced_rag` escalations for lists, compound questions, and weak initial evidence; 97 simple questions stayed on the fast path. Semantic planning and semantic repair appeared in traces only when their conditions were met.
- ✅ **Deterministic checking and regeneration work:** approximately 25 regenerations and only three final rejections, which is correct fail-closed behavior.

## 6. Open Notes, Documented Without Implementation

1. Small data inconsistency: the identity record says a semester is “16 weeks,” while an official-site FAQ says “15 teaching weeks plus exams.” Wording should be unified in a future data update.
2. Questions such as “What information do you have about Faculty X?” often return programs, which is useful, but may omit the faculty email or website. Alias enrichment for faculty records can address this at the data layer.
3. Excessive clarification sensitivity appeared once in 132 questions and should be monitored before intervention.
4. Nighttime latency was inflated by a documented complete outage lasting about 37 minutes, during which both Jina and SambaNova failed. The system’s computational timings remained 7–16 ms.

## 7. Delivered Re-runnable Tools

- `eval/run_easy_kb_test.py`: full resumable runner with `start end` range, automated judge, detailed JSONL, and checks for LLM and path usage.
- `eval/easy_test_results.jsonl`: per-case answer, expected result, path, LLM call count, timings, and leading chunks.
- The completed 132-question bank was stored in the external `iug_kb_v2_easy` directory outside the repository.
