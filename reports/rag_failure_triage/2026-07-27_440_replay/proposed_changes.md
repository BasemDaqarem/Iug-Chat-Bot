# Proposed, Unimplemented Changes — 440-Question Benchmark Triage (2026-07-27)

Implemented and verified changes are documented in `findings.jsonl` with a
`fixed_*` status. The following items were intentionally deferred.

## 1. Move the Clarification Gate After Retrieval

**Priority:** Highest
**Estimated scope:** ~12 cases

Pattern: `chunks=1 + needs_clarification` for questions that can be answered.
The gate currently stops retrieval entirely through `clarification_gate` in
`rag_agent.plan_rag_actions`.

Proposed change: ambiguity should not prevent retrieval. The system should
retrieve evidence first and, if ambiguity remains, generate an informed
clarifying question based on that evidence. Q080 demonstrates the successful
pattern: it produced a precise clarification because 12 chunks were available.

Before implementation, create a dedicated baseline for genuinely ambiguous
questions using a sample such as T006, T010, and T038. The gate intentionally
protects against guessing (commit `e10c8ff`) and should not be dismantled at
the end of a long debugging session.

## 2. Corrective-Generation Budget for List Questions

Case: Q245.

When the validator reports that eligible faculties were omitted, regeneration
uses the original token budget and may truncate the list again. Proposed
change: corrective generation for list questions should use
`LLM_COVERAGE_MAX_TOKENS`. Measure the cost before enabling it.

## 3. Resolve “Equivalency” Using Certificate Context

Cases: C011 and C013.

`_resolve_key_concept` requires an academic anchor for concepts such as
“equivalency,” but does not treat certificate-context words—certificate,
secondary school, or Tawjihi—in the current question or recent turns as
sufficient evidence for the meaning “certificate equivalency.” Implement a
narrow correction in the analyzer's concept table.

## 4. Evaluate `provider_sort=throughput`

This setting contributes to wording variation between attempts and to the
intermittent Q032 result. Pinning one provider would improve consistency but
increase latency. This is a product decision rather than a code-only decision
and should be measured over a full week of production traffic.
