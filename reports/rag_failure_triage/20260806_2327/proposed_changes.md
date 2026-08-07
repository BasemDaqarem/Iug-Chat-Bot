# Applied changes

1. Separate explicit, contextual-claim, and inherited entity candidates in
   dialogue summaries; expose the latest primary user anchor to 120B.
2. Keep scholarship faculty/program context in claim scope and retrieval text,
   but do not require it inside a university-wide scholarship record or use it
   as a hard metadata filter.
3. Let a confident semantic claim clear deterministic unresolved fragments it
   fully covers.
4. Adopt the reference implementation's bounded general-knowledge supplement
   for explanations/comparisons only. Fees, cutoffs, dates, links, policies,
   scholarships, and named people remain evidence-bound.

No extra LLM call was introduced.
