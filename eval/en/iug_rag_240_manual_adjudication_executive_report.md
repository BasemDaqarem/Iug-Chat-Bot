# Manual Adjudication Report for IUG-RAG-240 — English Executive Translation

> The Arabic source is approximately 9,900 lines and includes the full question, expected key, answer, retrieved chunks, and judgment for individual cases. This English edition translates the complete executive findings, metrics, diagnostic conclusions, classifications, and case index structure. The original remains the authoritative source for verbatim per-case evidence and retrieved Arabic passages.

## Run Information

- **Completed responses:** 240/240
- **Judgment method:** Manual comparison of the question, adjudication key, answer, and retrieved chunks. No additional LLM judge was used.
- **Important rule:** An answer was not penalized for omitting optional background information that the question did not request.

## Summary

Of 240 cases: **178 accepted**, **20 partial**, **31 rejected**, and **11 invalid for adjudication** because conversation context was not injected correctly.

Score on valid cases only: **188.0/229 = 82.10%**.

The 11 invalid cases must not be counted as RAG failures before rerunning them with the required conversation history.

| Difficulty | Total | Invalid | Valid | Accepted | Partial | Rejected | Points | Score | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Easy | 96 | 0 | 96 | 83 | 9 | 4 | 87.5 | 91.15% | 95% |
| Medium | 96 | 11 | 85 | 64 | 5 | 16 | 66.5 | 78.24% | 90% |
| Hard | 48 | 0 | 48 | 31 | 6 | 11 | 34.0 | 70.83% | 80% |

## Most Important Diagnostic Findings

1. **The answer checker is not a reliable judge by itself.** Some correct answers ended in an internal status other than `verified`, while many incorrect or partial answers were marked `verified`.
   - Correct despite a non-verified status: `E005, E006, E009, E012, E016, E017, E018, E023, E026, E029, E030, E035, E082, E083, M002, M016, M028, M040, M048, M050, M053, M063, M087, H002, H006, H007, H022, H032, H046`.
   - Incorrect or partial despite `turn_status=verified`: `E027, E031, E037, E040, E041, E042, E043, E046, E048, E060, E096, M008, M011, M023, M039, M041, M044, M046, M057, M082, M083, M086, M089, M091, M093, M094, H001, H003, H008, H011, H015, H019, H020, H025, H031, H035, H036, H044, H048`.
2. **Recurring planning defect:** Questions combining price with an admission threshold or secondary-school stream are sometimes classified as fee-only questions. The evidence contract then becomes falsely complete after resolving only the `fee` field.
3. **Existing links are rejected as unsupported:** Clear examples appeared in E096, H019, and H045. The link checker likely captures trailing Markdown punctuation as part of the URL.
4. **Live-information errors:** M091, H029, and H031 converted the absence of dated evidence into a current claim instead of requesting live verification.
5. **Context management:** H013 and H015 failed despite available history, while H020 and H048 invoked lists from an ambiguous pronoun in a fresh session.
6. **Test runner defect:** The specified medium follow-up cases received no conversation history and therefore did not actually measure context handling.

## Manual Error Distribution

| Classification | Count |
|---|---:|
| Missing fields in a compound question | 5 |
| Retrieval/entity-selection failure | 3 |
| Query misunderstanding | 3 |
| Incorrect answer validation despite available evidence | 3 |
| Incorrect eligibility decision | 2 |
| Claim beyond evidence | 2 |
| Live information without verification | 2 |
| Ambiguity/context-bleed management | 2 |
| Missing essential condition | 1 |
| Retrieval failure | 1 |
| Retrieval/comparison failure | 1 |
| Entity mixing and missing fields | 1 |
| Document-description change | 1 |
| Fee-record mixing | 1 |
| Entity mixing and incorrect calculation | 1 |
| Partial comparison retrieval failure | 1 |
| Unsupported number | 1 |
| Forbidden admission guarantee | 1 |
| Unsupported stream assumption | 1 |
| Procedural/UI hallucination | 1 |
| Ambiguity management | 1 |
| Numeric and procedural hallucination | 1 |
| Incorrect authority routing | 1 |
| Failure to answer the special case | 1 |
| Mixing waiver and refund policy | 1 |
| Entity mixing and procedural hallucination | 1 |
| Unrequested scope expansion | 1 |
| Contradictory scholarship condition | 1 |
| Attaching a date to the wrong event | 1 |
| Complex-context management failure | 1 |
| Missing central facts | 1 |
| Failure to use a correction from context | 1 |
| Correct safety behavior with malformed contact data | 1 |
| Hallucinated number/year/link | 1 |
| Hallucinated official procedure | 1 |
| Overly broad refusal | 1 |
| Missing exception/general condition | 1 |

## Non-Acceptable Case Index

The detailed Arabic report contains a row and a full evidence section for every partial or rejected case. The index begins with:

| QID | Difficulty | Judgment | Category | Internal status |
|---|---|---|---|---|
| E004 | Easy | Rejected | Retrieval/entity-selection failure | `validation_failure` |
| E027 | Easy | Rejected | Retrieval/entity-selection failure | `verified` |
| E031 | Easy | Partial | Missing fields in a compound question | `verified` |
| E037 | Easy | Partial | Missing fields in a compound question | `verified` |
| E040 | Easy | Partial | Missing fields in a compound question | `verified` |
| E041 | Easy | Partial | Query misunderstanding | `verified` |
| E042 | Easy | Partial | Missing fields in a compound question | `verified` |
| E043 | Easy | Partial | Missing fields in a compound question | `verified` |
| E046 | Easy | Partial | Query misunderstanding | `verified` |
| E048 | Easy | Partial | Query misunderstanding | `verified` |
| E060 | Easy | Partial | Missing essential condition | `verified` |
| E062 | Easy | Rejected | Retrieval failure | `validation_failure` |
| E096 | Easy | Rejected | Incorrect validation despite evidence | `verified` |
| M003 | Medium | Rejected | Retrieval/comparison failure | `validation_failure` |
| M005 | Medium | Rejected | Entity mixing and missing fields | `validation_failure` |
| M008 | Medium | Partial | Document-description change | `verified` |
| M011 | Medium | Rejected | Retrieval/entity-selection failure | `verified` |
| M014 | Medium | Rejected | Fee-record mixing | `validation_failure` |
| M017 | Medium | Rejected | Entity mixing/incorrect calculation | `validation_failure` |
| M023 | Medium | Partial | Partial comparison retrieval failure | `verified` |
| M029 | Medium | Rejected | Incorrect eligibility decision | `validation_failure` |
| M039 | Medium | Rejected | Unsupported number | `verified` |
| M041 | Medium | Rejected | Incorrect eligibility decision | `verified` |
| M044 | Medium | Rejected | Forbidden admission guarantee | `verified` |

The source continues with the remaining medium and hard cases, preserving trace IDs and complete retrieved evidence. Those Arabic evidence passages were intentionally not machine-rewritten because they are test artifacts whose exact wording matters for auditability.

## Engineering Conclusions

- Separate answer validation from quality adjudication; internal `verified` status must not be treated as ground truth.
- Require planners to represent every requested field in compound questions, especially fee + threshold + stream combinations.
- Normalize URLs before evidence validation by stripping Markdown punctuation and wrappers.
- Add an explicit live-information state that requests current verification instead of converting missing dated evidence into a current fact.
- Repair the benchmark runner so every follow-up test receives its specified history.
- For context-free pronouns in a new session, clarify rather than invoking a stale or arbitrary list.
