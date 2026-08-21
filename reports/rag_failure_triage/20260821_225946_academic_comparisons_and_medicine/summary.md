# RAG Failure Triage Report

## Run metadata

- Timestamp: 2026-08-21 22:59:46 Africa/Cairo
- Repository revision: `a95ad14e9db82634840ff05b1062ab714003a66c` on `bot-enhancement` (working-tree fix)
- Corpus/version: local index `df202d5024f53346747419b1dfc901567199e2693af127a1c8b9833f147363e4`; 13 public collections / 642 chunks
- Model/config: answer `openai/gpt-oss-120b`; semantic planner remains `assist`
- Input: user transcripts, pre-fix Render traces, and exact local `/api/chat/guest` reproductions

## Executive summary

Four related regressions were reproduced and fixed at their earliest faulty layers:

1. Two-program field comparisons had supported university facts, but answer-generation policy treated missing programme-specific curricula as a reason to reduce the answer to programme names.
2. The deterministic programme `طب` was erased when the assist planner returned a null entity; the resulting answer falsely claimed that medicine was absent from cutoff data.
3. Three-way comparisons used the same dense retrieval query for every side because all side names already appeared in the question. Top-k then omitted the middle programme's evidence.
4. A plural follow-up could retain a parent faculty from assistant prose as a fourth side and label the request `general`, causing identical, non-entity-bound evidence for all programmes.

The fix keeps university facts evidence-bound while permitting stable, clearly general focus/career differences. It restores only corpus-validated explicit programmes, fans comparison retrieval out by side, extends a prior pair with the one programme typed now, removes a promoted parent faculty, and routes validated programme comparisons through programme evidence.

## Verification

- Full repository suite: `478 passed, 1 skipped`.
- Local `/ready`: HTTP 200, 13 uploaded files, 642 chunks.
- Exact local successes:
  - marine sciences vs earth/environment: university facts plus useful general field/career differences (`e1806de836d6447a8e3cd4d93417c2d3`)
  - medicine at 81%: 90% current cutoff, scientific-branch condition, and no invented lower-rate route (`bcbf6f6d8b1143e3b91c2b4cd12183c9`)
  - computer vs AI: both programmes and useful differences (`394a3a7b82e64be69d0b7e669e2d32ef`)
  - plural follow-up adding architecture: exactly three programmes, 28 JOD and scientific/industrial branches for all (`ef281cf2a3c74fe99d120fc34c5841e6`)
  - explicit computer/AI/smart-systems comparison: all three supported and compared (`5c95d7b164c14d8b8a780cac2d370f03`)

## Residual risks

- General curriculum and career descriptions are not claims about IUG's exact course plan; the prompt explicitly preserves that boundary.
- Current admission eligibility remains conditional on every required dimension. If the user omits branch, the answer must state the scientific-branch condition rather than inventing a branch or treating omission as failure.
- Local startup had one transient MongoDB socket timeout on the first attempt; the retry loaded all 13 sources. This was an infrastructure transient, not an index-content failure.
- Render validation is still required after commit and deployment.
