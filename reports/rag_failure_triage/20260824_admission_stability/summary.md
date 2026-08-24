# Admission stability triage — 2026-08-24

## Outcome

The observed answer variation was not caused by passage vectors changing on
restart.  The captured local trace loaded an immutable Qdrant generation and
did not rebuild or publish an index.  The query-embedding cache was cold, but
the admission-options path is now resolved by the canonical structured
eligibility evaluator and does not depend on query embeddings.

The earliest reproducible fault was semantic planning/state routing.  The same
self-contained question could inherit an unrelated active topic (for example
`fees`) or be demoted by the semantic planner from an eligibility list to a
scalar cutoff lookup.  In either case the structured evaluator and its
authoritative list contract could be skipped.

## Fix boundary

- A narrow deterministic current-turn signal now recognizes a complete
  programme eligibility list only when the literal turn contains a plural
  programme noun, admission intent, complete-list wording, and an explicit
  rate in the reconciled slots.
- This signal outranks inherited topic and semantic-planner demotion, but does
  not turn a named/single cutoff lookup into enumeration.
- High-confidence constraint-change follow-ups can bind the latest validated
  eligibility result set and must recompute it with current explicit slots.
- Guest/browser history contains no trusted planning summaries. When the
  immediately preceding literal user turn was a complete eligibility-list
  request, a high-precision constraint-change follow-up recovers only the list
  operation from text and recomputes from the canonical catalogue; it never
  reuses answer text or old members.
- Exact `(faculty, programme)` duplicates are removed at the structured
  evaluator boundary.
- Pure membership answers receive a bounded integrity check that removes
  unsolicited exclusion tails, stale constraint headers, duplicates, and
  unsupported prose numbers. Explicit exclusion questions and multi-part
  answers retain their requested content.

## Verification

- Cluster-2 focused suite: 37 passed.
- Related semantic, conversation, comparison, admission, and result-set suites:
  211 passed.
- Full suite with `VECTOR_BACKEND=legacy`: 664 passed, 1 skipped.
- With the developer's local Qdrant-primary environment, one unrelated test
  fails because its two-dimensional mocked matrix conflicts with the configured
  1024-dimensional Qdrant store. The same test passes with the legacy backend.

## Live read-only Qdrant verification

- The complete literary question produced `unique_count=44`, filters
  `75/أدبي/bachelor`, and an authoritative standalone contract.
- The same structured fingerprint was observed across fresh sessions, an
  unrelated/conflicting scientific+fees history, a process restart, and the
  short guest follow-up `ولو فرعي أدبي ونفس المعدل 75؟`.
- The fingerprint is recorded only for cross-run comparison and is not pinned
  as a permanent corpus assertion.
- A single-program cutoff remained scalar with no result-set contract.
- The marine-science/earth-science comparison retained useful general academic
  differences plus university-specific evidence.
- The medicine check for a scientific 92% student remained a named eligibility
  answer and did not turn into a programme list.
- All live servers used the already-published immutable Qdrant generations via
  the read-only audit harness and were stopped after verification.
