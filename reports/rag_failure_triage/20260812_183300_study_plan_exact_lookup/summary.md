# RAG Failure Triage Report

## Run metadata

- Repository revision: `b98025b` plus the inspected working-tree fix
- Corpus: `exports/academic_programs.json`, matching the uploaded v2 schema
- Input: supplied `pasted-text.txt` with 17 complete `RAG_TRACE` events
- Scope: named programme study-plan link questions only

## Executive summary

- The supplied trace confirms that only the Development Software question
  reliably returned its plan URL.
- Other link-only turns used broad retrieval, then an evidence-coverage retry.
  Two reranker calls cost about 12.5-12.8 seconds; one timeout path spent
  20.2 seconds in the reranker.
- The existing evidence contract runs before final prompt packing. A
  `SUPPORTED` trace therefore did not prove that the matching programme URL
  survived the final context budget.
- The previous study-plan projection made every retrieved programme projection
  authoritative and packed all of them before claim evidence. Retrieval order
  therefore decided which plan links survived the budget.
- A link-only plan was also marked compound when routing exposed both a
  programme domain and a URL/contact domain, retaining unnecessary hybrid
  retrieval.
- Primary actionable layers: `context_builder` and bounded-agent planning.

## Applied fix

For a named programme study-plan claim, the store now selects exactly one
authorized v2 `academic_program` record by corpus-backed canonical programme
identity and degree. That record, including `data.study_plan_url` when present,
is passed as evidence to the final LLM. The path does not generate an answer
and does not add a canned user-facing message.

A single `link` claim is no longer treated as compound merely because routing
mentions both programme and URL domains. Exact evidence therefore skips broad
hybrid retrieval, evidence retry, and reranking. Ambiguous or unmatched names
fall back to the existing pipeline.

## Verification

- Focused study-plan and stability suite: 80 passed.
- Full suite: 257 passed, with 3 pre-existing comparison-closure failures.
- The same 3 failures reproduce from a clean archive of `b98025b`.
- Live Development Software check: correct URL `29wpjtgq`, final origin LLM,
  two total LLM calls, zero retrieval attempts, no reranker.
