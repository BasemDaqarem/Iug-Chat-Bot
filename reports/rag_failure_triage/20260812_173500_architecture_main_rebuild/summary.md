# RAG failure triage summary

- Baseline: local `main` (`3ac4a9b`) answered the architectural-admission question correctly in one live run but failed implicit study-plan questions.
- Earliest architectural divergence: the semantic model sometimes emitted an articleless programme spelling and, in another run, one pipe-separated `canonical_field`; validation then dropped the programme or every claim before retrieval.
- Earliest study-plan divergence: implicit `خطة تخصص` did not consistently become a `link` claim. When retrieval found the right record, structured projection omitted `data.study_plan_url`.
- Evidence risk: any URL sharing a broad programme token could previously look supported; this allowed sibling variants to contaminate link coverage.
- Latency was external-service dominated and was not the correctness cause. No retrieval thresholds, budgets, models, or call counts were changed.

Live verification after the patch returned the full architectural answer (80%, 28 JOD, scientific/industrial, `https://tinyurl.com/295z8sox`), the development-software plan (`29wpjtgq`), and the smart-systems plan (`22ubzlgq`). It rejected the smart-energy URL as evidence for AI engineering and did not treat the English business variant as the Arabic/general variant.
