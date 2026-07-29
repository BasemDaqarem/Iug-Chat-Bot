# 440-Question Benchmark Triage Summary — 2026-07-27

**Methodology:** A complete replay of the recorded benchmark from 2026-07-21
through the local production pipeline: 440 questions across 154 scenarios,
using the exact preserved conversation dates. The replay ran in four batches,
with triage and root-cause fixes between batches. Results were reviewed
manually against the live MongoDB data without an external LLM. Timing was
measured from `timing_breakdown` at both required points, including rejected
responses.

## Final Results

| Metric | Result |
|---|---|
| Executed | **440/440** |
| Responses delivered | **424 (96.4%)** |
| Explained rejections | 16 (3.6%); none used the previous generic rejection message |
| Unit tests | **623 passed** (+8 new regression tests for the fixes completed during this run) |
| Question latency P50 | ~6–7 seconds (down from ~32 seconds two days earlier) |

Distribution of the 16 rejections: 3 incomplete list-coverage cases; 2
conflicting project values (fees differed across engineering programs, where
the explained rejection behaved as intended); 4 missing or draft-data cases;
4 cases where the 20B model produced poor output and the guards correctly
rejected it; 2 guard false positives that were fixed and verified by replay;
and 1 network failure.

## Root Causes Fixed in This Run

All nine fixes are general and target the earliest incorrect layer:

1. **The admissions catalog dropped labeled textual keys**
   (`admissions.py`): “92% for male students and 93% for female students” now
   becomes two gender-specific facts, while an unlabeled warning value remains
   excluded. This restored the Faculty of Medicine in aggregate lists and
   eligibility questions.
2. **Negation markers consumed classification terms**
   (`conversation_frame`): masking “not/isn't + two words” now handles
   “number of faculties, not programs” and returns the correct 11 faculties.
3. **Program markers only covered plurals:** singular forms such as “program”
   and “major,” together with study duration, are now recognized. “What is the
   name of the medicine program?” changed from an invented clarification to
   “Human Medicine, six years.”
4. **Instruction clauses became claims:** directives such as “do not guess”
   are now excluded during claim construction.
5. **The Arabic word for medicine (`طب`) was removed by the entity-length
   filter:** a two-character exception and colloquial-negation stop words
   (`مفش`, `بينهم`, `راجع`, `جوابك`) prevent “Isn't medicine among them?” from
   incorrectly denying that medicine exists.
6. **Sentence-initial colloquial `طب` (“okay/well”)** is stripped before a
   question or conditional marker so it does not retrieve medical records for
   unrelated questions, without affecting the phrase “Human Medicine.”
7. **Colloquial existence questions such as “Is there X as well?”:** “also”
   is treated as a question marker through a narrow exception that preserves
   the protection for questions such as “What color is the card?”
8. **The invented-interface guard rejected academic phrases:** rejection now
   requires an actual interface term or workflow state. This eliminated three
   incorrect rejections, all verified by replay.
9. **Descriptions of the questioner became mandatory entities:** stop words
   for “student,” “new,” “incoming,” and “my GPA” changed “new-student
   application fee” from an empty referral to “0 dinars (100% waived).”

## Items Documented for Future Work

See `proposed_changes.md` for:

- Moving the clarification gate after retrieval (~12 cases; highest-priority
  and highest-risk item).
- Increasing the corrective-generation coverage budget for list questions.
- Resolving the meaning of “equivalency” using certificate context.
- Evaluating the `provider_sort` tradeoff.

## Data Follow-Up

These `data_coverage` items are not code defects:

- 102 of 105 contact records remain in draft status, hiding names and email
  addresses.
- A definition for postgraduate diploma programs.
- A link to the undergraduate program guide.
- Deadlines for external certificates.
- Scholarship application timing.
- The admission PDF form; applications are currently online only.
