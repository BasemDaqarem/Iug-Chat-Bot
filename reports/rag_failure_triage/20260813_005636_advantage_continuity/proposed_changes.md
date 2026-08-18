# Accepted change

1. In `app/advantage_continuity_contract.py`, consume `operation` and `requested_fields` from the authoritative semantic `planning_summary` instead of expecting duplicate fields in `QueryPlan.as_metadata()`.
2. Retain legacy fallbacks and inspect canonical QueryPlan claim fields when an older summary omits requested fields, preserving exclusion of links and other exact-fact routes.
3. Add a two-turn evidence-pagination regression plus an exact-link isolation regression.

No change is proposed to retrieval, ranking, corpus data, prompts, answer generation, context budget, or LLM calls.
