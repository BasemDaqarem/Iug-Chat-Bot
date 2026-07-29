# Analysis and Remediation of the First Five Cases

Date: 2026-07-26

## Outcome

- Baseline: 4 of 5 cases contained actual errors or rejections, including an
  incorrect answer in T001.
- After remediation: two consecutive successful runs, with 5/5 passing in
  both `run_fixed_v4` and `run_fixed_v5`.
- T003 was replayed independently after inferred form-field checks were
  tightened and passed.
- T002 was replayed independently after `list_scope` was separated from
  program-catalog facts. It became `grounded` without retrieval.
- Related regression tests: 255 passed.

## Earliest Root Causes

1. T001 classified the Arabic term for “eligibility” as admission eligibility,
   causing the system to search admission requirements instead of institution
   type.
2. T002 did not interpret “the ones you mentioned” as a reference to the
   previous turn and did not preserve that the earlier request asked for only
   two examples.
3. T003–T005 claim queries lost the “new-student admission application”
   anchor, allowing evidence about semester registration, special study,
   Moodle, and post-admission payment into the context.
4. A malformed `https:/...` link reached generation, where the model corrected
   it from memory into an unsupported URL.
5. The answer validator conflated an invented interface name with a claim that
   an application had been saved or submitted, replacing all supported steps
   with a generic response.
6. Wording stability was weak because requests had no default seed, although
   noisy evidence remained the larger cause of semantic inconsistency.

## General Fixes

- Added an independent `institution_type` field with an evidence contract that
  does not accept general admission evidence.
- Improved references such as “the ones you mentioned” and preserved
  follow-up scope for example lists using only the previous user turn.
- Added a separate `list_scope` contract so an example-scope follow-up is not
  marked `insufficient_evidence`.
- Added the admission-application stage anchor to every procedural claim.
- Filtered semester registration, Moodle, special-study, and bridging evidence
  from the new-student application path.
- Excluded post-admission fees from “How do I apply?” unless the user also
  asks about payment.
- Hid exact links, email addresses, and phone numbers from generation context
  unless requested, and rejected malformed single-slash URLs.
- Added a dedicated interface-name correction while preserving supported
  procedural steps.
- Rejected confirmation messages, application states, and common inferred form
  fields when they are absent from the evidence.
- Set `LLM_SEED=42` by default and limited generation to an initial answer plus
  one repair attempt.
- Attached retrieval and generation traces and timing data even to rejected
  responses.

## Stability Note

The wording does not need to match exactly between runs; semantic correctness
must remain stable. The final two runs preserved the correct decision for all
five cases, with wording differences only.
