"""One turn orchestration shared by blocking and streaming transport."""

from __future__ import annotations

import json
import time
from typing import Callable
from uuid import uuid4

from app import config, retrieval
from app.errors import ServiceNotReadyError
from app.log import get_logger
from app.rag_trace import redact_trace_payload as _redact_trace_payload
from app.text_norm import repair_structural_typos


log = get_logger("rag_orchestrator")


def run_rag_turn(
    self,
    question: str,
    session_id: str,
    top_k: int = config.TOP_K,
    *,
    private_context: str | None = None,
    allowed_collections: set[str] | None = None,
    role_prompt: str | None = None,
    retrieval_question: str | None = None,
    client_history: list | None = None,
    safety_directive: str | None = None,
    authoritative_evidence: list[str] | None = None,
    trace_id: str | None = None,
    delta_callback: Callable[[str], None] | None = None,
    reset_callback: Callable[[], None] | None = None,
) -> dict:
    """
    Same idea as chat_with_file(), but searches across ALL currently
    uploaded files merged into a single global ranking — the LLM only
    ever sees the best top-K chunks overall.

    retrieval_question normally replaces the literal question for search
    only (e.g. «رئيس قسمي» expanded with the student's major). The narrow
    guest form «معدلي N» is the exception: its implied programme-options
    wording also becomes the current conversation question seen by the
    LLM, while history still records what the user actually typed.
    """
    trace_id = trace_id or uuid4().hex
    # زلّةُ مفتاحٍ في كلمةٍ بنيويّة تُفسد الدور كلَّه لا جزءاً منه: تعطّل
    # مميِّزَ المؤسسات، وتعطّل البحث اللفظيّ، ثم تصل النموذجَ كلمةً غير
    # عربيةٍ فيخترع لها معنى.  إصلاحُها عند الباب — بالقاعدة المُثبَتة على
    # المدوّنة وحدها — يجعل كلَّ طبقةٍ بعدها تقرأ الكلمة نفسها.
    question = repair_structural_typos(question)
    if retrieval_question:
        retrieval_question = repair_structural_typos(retrieval_question)
    trace_token = retrieval.begin_trace()
    turn_started = time.perf_counter()
    retrieval_started = time.perf_counter()
    retrieval_latency_ms: int | None = None
    prepared = None
    validation_metadata = None
    try:
        # A publication can complete while retrieval is in progress.  If
        # the generation changed, discard the mixed preparation and retry
        # once before any LLM call; a second change yields a clean 503.
        with retrieval.trace_phase("retrieval"):
            for preparation_attempt in range(2):
                version_before = self.index_version
                prepared = self._prepare_all_files(
                    question, session_id, top_k,
                    private_context=private_context,
                    allowed_collections=allowed_collections,
                    role_prompt=role_prompt,
                    retrieval_question=retrieval_question,
                    client_history=client_history,
                    safety_directive=safety_directive,
                    authoritative_evidence=authoritative_evidence,
                )
                version_after = self.index_version
                if prepared.get("kind") == "direct_llm":
                    # No university evidence was read, so a concurrent
                    # index publication cannot invalidate this answer and
                    # must not trigger a second planner/answer call.
                    prepared["retrieval_metadata"][
                        "index_version"
                    ] = version_after
                    prepared["retrieval_metadata"][
                        "index_refresh_retry"
                    ] = False
                    break
                if version_before == version_after:
                    prepared["retrieval_metadata"][
                        "index_version"
                    ] = version_after
                    prepared["retrieval_metadata"][
                        "index_refresh_retry"
                    ] = bool(preparation_attempt)
                    break
                retrieval.record_trace({
                    "scope": "index_consistency",
                    "status": "version_changed_retry",
                    "attempt": preparation_attempt + 1,
                })
            else:
                raise ServiceNotReadyError(
                    "تزامن السؤال مع تحديث متكرر للفهرس؛ "
                    "أعد المحاولة بعد لحظة."
                )
        retrieval_latency_ms = round(
            (time.perf_counter() - retrieval_started) * 1000
        )
        with retrieval.trace_phase("answer_pipeline"):
            if prepared.get("kind") == "direct_llm":
                answer, q_vec, validation_metadata = (
                    self._accept_direct_planner_answer(
                        prepared,
                        question,
                    )
                )
            else:
                generation_kwargs = {"client_history": client_history}
                if delta_callback is not None:
                    generation_kwargs["delta_callback"] = delta_callback
                if reset_callback is not None:
                    generation_kwargs["reset_callback"] = reset_callback
                answer, q_vec, validation_metadata = (
                    self._generate_validated_answer(
                        prepared,
                        question,
                        session_id,
                        **generation_kwargs,
                    )
                )
            # Conversation state is committed only after a successful Answer
            # LLM turn.  This overwrites the preliminary semantic cache entry
            # with the enriched result-set/list state used by the next turn.
            from app.conversation_state import finalize_turn_state

            validation_metadata = finalize_turn_state(
                prepared, answer, validation_metadata
            )
    except Exception as exc:
        events = retrieval.end_trace(trace_token)
        trace_summary = self._build_trace_summary(
            trace_id=trace_id,
            question=question,
            session_id=session_id,
            allowed_collections=allowed_collections,
            prepared=prepared,
            validation_metadata=validation_metadata,
            events=events,
            retrieval_latency_ms=(
                retrieval_latency_ms
                if retrieval_latency_ms is not None
                else round(
                    (time.perf_counter() - retrieval_started) * 1000
                )
            ),
            total_latency_ms=round(
                (time.perf_counter() - turn_started) * 1000
            ),
            error_type=type(exc).__name__,
        )
        log.info("RAG_TRACE %s", json.dumps(
            trace_summary, ensure_ascii=False, sort_keys=True
        ))
        details = getattr(exc, "details", None)
        if isinstance(details, dict):
            details.setdefault("trace_id", trace_id)
            details.setdefault(
                "timing_breakdown",
                trace_summary["timing_breakdown"],
            )
            # Rejected answers need the same safe, redacted retrieval
            # diagnostics as accepted answers; otherwise a benchmark can
            # report only "ERROR" and cannot identify the earliest layer.
            details.setdefault("diagnostic_trace", trace_summary)
            prepared_metadata = (
                (prepared or {}).get("retrieval_metadata", {})
            )
            safe_retrieval_metadata = {
                key: prepared_metadata.get(key)
                for key in (
                    "registration_stage",
                    "registration_stage_filter_applied",
                    "list_scope_followup",
                    "exact_resources_removed",
                    "query_plan",
                    "conversation_frame",
                    "evidence_map",
                    "evidence_contract",
                    "claim_coverage",
                    "retrieval_attempts",
                    "semantic_planner",
                    "rerank_status",
                )
                if key in prepared_metadata
            }
            if (
                plan_intent := (
                    (prepared_metadata.get("query_plan") or {}).get("intent")
                    if isinstance(prepared_metadata.get("query_plan"), dict)
                    else None
                )
            ) == "privacy" or not config.TRACE_INCLUDE_QUERY_TEXT:
                safe_retrieval_metadata = _redact_trace_payload(
                    safe_retrieval_metadata,
                    "[redacted:privacy]"
                    if plan_intent == "privacy" else "[redacted:config]",
                )
            details.setdefault("retrieval_metadata", safe_retrieval_metadata)
        raise

    events = retrieval.end_trace(trace_token)
    total_latency_ms = round((time.perf_counter() - turn_started) * 1000)
    trace_summary = self._build_trace_summary(
        trace_id=trace_id,
        question=question,
        session_id=session_id,
        allowed_collections=allowed_collections,
        prepared=prepared,
        validation_metadata=validation_metadata,
        events=events,
        retrieval_latency_ms=retrieval_latency_ms,
        total_latency_ms=total_latency_ms,
    )
    log.info("RAG_TRACE %s", json.dumps(
        trace_summary, ensure_ascii=False, sort_keys=True
    ))

    # لا يدخل الذاكرة إلا الجواب النهائي الذي سيصل للمستخدم.
    self.push_history(
        session_id,
        question,
        answer,
        embedding=q_vec,
        status=validation_metadata["turn_status"],
        verification={
            "trace_id": trace_id,
            "index_version": trace_summary["index_version"],
            "evidence_ids": trace_summary["selected_evidence_ids"],
            "evidence_sufficient": trace_summary["evidence_sufficient"],
        },
        asserted_entities=validation_metadata.get("asserted_entities") or [],
        planning=(prepared or {}).get("planning_summary") or None,
    )

    retrieval_metadata = dict(prepared.get("retrieval_metadata", {}))
    retrieval_metadata.update(validation_metadata)
    retrieval_metadata["trace_id"] = trace_id
    retrieval_metadata["latency_ms"] = trace_summary["latency_ms"]
    retrieval_metadata["timing_breakdown"] = trace_summary[
        "timing_breakdown"
    ]
    retrieval_metadata["diagnostic_trace"] = trace_summary
    result = {
        "answer": answer,
        "top_chunks": prepared["chunks"],
        "source": prepared["source"],
        "trace_id": trace_id,
        "retrieval_metadata": retrieval_metadata,
    }
    return result

__all__ = ["run_rag_turn"]
