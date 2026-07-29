# Engineering Handoff: RAG Stability and MongoDB Governance

This document enables the next engineer to continue testing and remediation
without repeating the analysis from the beginning.

## Completed Scope

The first five cases in the following suite were fixed:

`eval/iug_dialogue_regression_2026-07-26`

Guiding principle: fix the earliest incorrect layer and do not store final
answers in code. The LLM still generates every final response.

## Answer Pipeline After Remediation

1. `conversation_frame` builds context from recent user turns.
2. The system decomposes the question into claims and resolves fields and
   entities.
3. It anchors the registration lifecycle stage in every claim query.
4. It uses structured evidence when appropriate, followed by hybrid retrieval.
5. It filters evidence from conflicting lifecycle stages and hides unrequested
   exact resources.
6. It builds an `evidence_contract` for each claim.
7. The LLM generates the answer.
8. Deterministic checks validate numbers, links, procedures, and interfaces.
9. The semantic verifier runs only on sensitive paths and within a bounded
   loop.
10. Rejected drafts are neither persisted nor streamed.

## Root Causes for T001–T005

### T001

The Arabic term for “eligibility” was classified as admission eligibility.
An independent `institution_type` field and contract were added. The contract
does not accept admission-requirement evidence as proof of institution type.

### T002

“The ones you mentioned” was not recognized as a reference, and the contract
requested the complete program catalog. The following were added:

- Expanded anaphora handling.
- Reading the prior request's scope from the previous user turn only.
- A `list_scope` claim establishing that the prior request asked for two
  examples rather than a complete list.

This path does not require retrieval. It requires one LLM call to express the
documented meaning.

### T003–T005

Claim queries lost the “new-student admission application” anchor, allowing
evidence from:

- Semester and course registration.
- Moodle.
- Special study and bridging.
- Post-admission charges.

A lifecycle-stage anchor and lifecycle filtering were added to every claim.
Payment obligations are excluded from “How do I apply?” unless the user also
asks about payment.

## Link and Procedure Safety

- A malformed `https:/...` URL does not become valid evidence simply because
  it appears in a source file.
- URLs, email addresses, and phone numbers do not reach the prompt unless the
  user requests them.
- The model may not invent a button name from a general procedure description.
- The model may not invent a success message or application state.
- The phrase “required information” may not be expanded from model memory into
  fields such as full name or date of birth.

## Model Stability

- `temperature=0`
- `top_p=1`
- `LLM_SEED=42`
- Generation limit: one initial draft plus one repair attempt.

The goal is stable semantic correctness, not verbatim output. Evidence
variation was the primary source of instability and was addressed before
relying on a seed.

## MongoDB on Render and the Local Server

MongoDB owns the file catalog, effective-state decisions, and conflict
governance. It is not the vector search engine.

The revised mechanism:

- Loads the latest trusted snapshot at startup.
- Refreshes MongoDB in the background rather than blocking every question.
- Uses an in-memory cache with a TTL.
- Records latency, errors, and state (`fresh`, `stale`, or `unavailable`).
- Does not fail a user response during a temporary MongoDB outage.
- Installs `dnspython` explicitly to support SRV/DNS resolution on Render.

Important: a stale snapshot preserves service availability but may not contain
the latest governance decision. Monitor `cache_age_ms` and `last_error`.

## Current Verification Results

- `run_fixed_v4`: 5/5.
- `run_fixed_v5`: 5/5.
- `run_fixed_v6_t003`: T003 passed after form-field validation.
- `run_fixed_v7_t002`: `grounded`, `list_scope`, retrieval=0, LLM calls=1.
- Focused test suite: 255 passed.
- After merging the GitHub security update: 328 focused tests passed.
- Full suite: 601 collected; 598 passed and 3 skipped (`pytest -q -s`, exit
  code 0).

## Continuation Commands

```cmd
set PYTHONIOENCODING=utf-8
set LOG_LEVEL=WARNING
python eval\iug_dialogue_regression_2026-07-26\run_dialogue_regression.py --limit 5 --output-dir eval\iug_dialogue_regression_2026-07-26\run_handoff_verify
```

The focused test paths used for the historical results above are available in
repository history but are intentionally excluded from the deployment-focused
snapshot.

## Recommended Next Steps

1. Run T006–T041 without modifying behavior for a single isolated case.
2. For every failure, identify the earliest incorrect layer:
   `context -> plan -> retrieval -> evidence contract -> generation -> verifier`.
3. Replay the same question twice after each fix.
4. Accept wording differences when the meaning remains correct and grounded.
5. Do not expand validators with rigid keywords unless the claim is
   deterministic and provable.
6. After the focused suite passes, run the full project suite and then the
   50- or 240-question benchmark as budget permits.

## Diagnostic Files

- `summary.md`: summary and decision.
- `findings.jsonl`: earliest root cause for each case.
- `timing.csv`: timing comparison.
- `regression_cases.jsonl`: regression requirements.
- `raw_trace_manifest.json`: trace locations and test commands.
