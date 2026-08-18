"""Single-call Answer-LLM generation and advisory validation."""

from __future__ import annotations

import hashlib
import time
from typing import Callable

import numpy as np

from app import answer_check, retrieval
from app import sessions as sessions_mod


def generate_validated_answer(
    self,
    prepared: dict,
    question: str,
    session_id: str,
    *,
    client_history: list | None = None,
    delta_callback: Callable[[str], None] | None = None,
    reset_callback: Callable[[], None] | None = None,
) -> tuple[str, np.ndarray | None, dict]:
    """Generate exactly one answer and record non-gating integrity hints.

    Retrieval, RBAC/privacy, prompt construction, and evidence mapping have
    already completed.  No model is allowed to judge another model here;
    semantic verification, repair, and conservative rescue were removed
    from this orchestrator. Offline evaluators consume the emitted trace.
    """
    retrieval_metadata = prepared.get("retrieval_metadata", {})
    conversation_question = str(
        retrieval_metadata.get("conversation_question") or question
    )
    structured_answer = prepared.get("structured_answer")
    if (
        isinstance(structured_answer, dict)
        and structured_answer.get("authoritative") is True
    ):
        # The structured collection is the only discourse authority for
        # this operation. Previous assistant prose is neither evidence nor
        # prompt context, and no answer-pipeline embedding is needed.
        user_message = "السؤال الحالي:\n" + conversation_question
        q_vec = None
        history_turn_ids = []
    else:
        user_message, q_vec, history_turn_ids = self._build_user_message(
            conversation_question,
            session_id,
            client_history,
            user_constraints_only=bool(
                retrieval_metadata.get("admission_intent")
            ),
            context_mode=(
                retrieval_metadata.get("query_plan", {})
                .get("context_mode", "independent")
            ),
        )
    user_message = self._anchor_active_constraints(user_message, prepared)
    prompt_sha256 = hashlib.sha256(
        (prepared["system"] + "\x00" + user_message).encode("utf-8")
    ).hexdigest()
    generation_started = time.perf_counter()
    completion_kwargs = {
        "max_tokens": prepared.get("generation_max_tokens"),
        "component": "answer_generation",
    }
    if delta_callback is not None:
        completion_kwargs["delta_callback"] = delta_callback
    if reset_callback is not None:
        completion_kwargs["reset_callback"] = reset_callback
    answer = self._complete_llm(
        prepared["system"],
        user_message,
        **completion_kwargs,
    )

    validation_sources = list(
        prepared.get("validation_chunks", prepared.get("chunks", []))
    ) + [question]
    active_constraints = retrieval_metadata.get(
        "active_academic_constraints", {}
    )
    if active_constraints.get("branch") is not None:
        validation_sources.append(
            "الفرع الحالي الذي ذكره المستخدم: "
            + str(active_constraints["branch"])
        )
    if active_constraints.get("rate") is not None:
        validation_sources.append(
            "معدل الثانوية الذي ذكره المستخدم: "
            + f"{float(active_constraints['rate']):g}%"
        )

    evidence_map = (
        retrieval_metadata.get("evidence_map")
        or retrieval_metadata.get("evidence_contract")
        or {}
    )
    integrity = answer_check.integrity_findings(
        answer,
        sources=validation_sources,
        excluded=prepared.get("excluded", []),
        question=question,
        entity_terms=evidence_map.get("entity_terms", []),
    )
    resolved_fields = list(evidence_map.get("resolved_fields", []))
    missing_fields = list(evidence_map.get("missing_fields", []))
    plan_metadata = retrieval_metadata.get("query_plan", {})
    if (
        plan_metadata.get("requires_clarification")
        or evidence_map.get("unresolved_clauses")
    ):
        turn_status = sessions_mod.TurnStatus.NEEDS_CLARIFICATION
    elif retrieval_metadata.get("live_policy") == "dated_caveat":
        turn_status = sessions_mod.TurnStatus.LIVE_VERIFICATION_REQUIRED
    elif evidence_map.get("coverage_complete", evidence_map.get("sufficient")):
        turn_status = sessions_mod.TurnStatus.VERIFIED
    elif resolved_fields and missing_fields:
        turn_status = sessions_mod.TurnStatus.PARTIAL
    elif not prepared.get("chunks"):
        turn_status = sessions_mod.TurnStatus.RETRIEVAL_FAILURE
    else:
        turn_status = sessions_mod.TurnStatus.INSUFFICIENT_EVIDENCE

    generation_outcome = (
        "first_pass_with_advisories" if integrity else "first_pass"
    )
    verification_outcome = (
        "advisory_integrity_findings"
        if integrity else "advisory_integrity_clear"
    )
    generation_latency_ms = round(
        (time.perf_counter() - generation_started) * 1000
    )
    semantic_verifier = {
        "called": False,
        "status": "disabled_online",
        "decision": None,
    }
    retrieval.record_trace({
        "scope": "answer_validation",
        "strategy": "single_pass_advisory_integrity",
        "initial_issue_count": len(integrity),
        "final_issue_count": len(integrity),
        "generation_count": 1,
        "turn_status": turn_status,
        "generation_outcome": generation_outcome,
        "final_answer_origin": "llm",
        "semantic_verifier": semantic_verifier,
        "verification_outcome": verification_outcome,
        "advisory_only": True,
    })
    planner_call_count = int(
        retrieval_metadata.get("semantic_planner_call_count", 0)
    )
    return answer, q_vec, {
        "answer_check_retry": False,
        "answer_check_issues": list(integrity),
        "answer_check_post_retry_issues": [],
        "answer_check_safety_fallback": False,
        "answer_integrity_findings": list(integrity),
        "answer_integrity_advisory_only": True,
        "final_answer_origin": "llm",
        "llm_generation_count": 1,
        "llm_call_count": 1 + planner_call_count,
        "semantic_planner_call_count": planner_call_count,
        "semantic_verifier_call_count": 0,
        "llm_generation_limit": 1,
        "generation_outcome": generation_outcome,
        "turn_status": turn_status,
        "semantic_verifier": semantic_verifier,
        "verification_outcome": verification_outcome,
        "history_turn_ids_used": history_turn_ids,
        "prompt_sha256": prompt_sha256,
        "generation_latency_ms": generation_latency_ms,
    }

__all__ = ["generate_validated_answer"]
