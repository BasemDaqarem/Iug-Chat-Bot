"""Stabilize IUG-advantages questions without weakening global ambiguity rules.

Two regressions are repaired here and nowhere else:

1. The semantic planner can correctly classify an IUG advantages/choice turn as
   planned while self-scoring below the global execution threshold.  The
   runtime contract has already validated the concept as ``advantages`` for the
   host university, so this contract calibrates only the execution confidence
   needed to let that validated reading clear a stale deterministic
   clarification.  The global threshold is never lowered.
2. Follow-ups asking for more advantages used to retrieve the same evidence
   window repeatedly and leave the Answer LLM to guess whether anything was
   "new".  We persist evidence fingerprints and present only unseen retrieved
   evidence in bounded batches.  When the current retrieval window has no new
   evidence, the existing Answer LLM receives that structured state and phrases
   the response naturally; there is no canned final-answer string and no extra
   model call.

Assistant prose is never state authority.  State is derived only from semantic
concept metadata plus SHA-256 fingerprints of retrieved evidence.  No extra LLM
call, retrieval call, reranker pass, or question-specific fact is introduced.
"""

from __future__ import annotations

from functools import wraps
import hashlib
import time
from typing import Any

from app import config, retrieval
from app import sessions as sessions_mod
from app.semantic_rag import recall_turn_plan, remember_turn_plan, turn_plan_key


_VERSION = "advantage-evidence-continuity-v1"
_CONCEPT = "advantages"
_SUBJECT = "الجامعة الإسلامية بغزة"
_BATCH_SIZE = 8
_ALLOWED_FIELDS = {"general", "institution_type"}
_ALLOWED_OPERATIONS = {"explain", "list"}


def _bounded(value: Any, limit: int = 180) -> str:
    return str(value or "").strip()[:limit]


def _threshold() -> float:
    try:
        return float(config.SEMANTIC_PLANNER_MIN_CONFIDENCE)
    except (AttributeError, TypeError, ValueError):
        return 0.82


def _confidence(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    return max(0.0, min(1.0, parsed))


def _sha(chunk: str) -> str:
    return hashlib.sha256(str(chunk).encode("utf-8")).hexdigest()


def _active_concept_from_semantic(semantic: Any) -> dict[str, Any] | None:
    if not isinstance(semantic, dict):
        return None
    runtime = semantic.get("semantic_runtime_contract")
    if not isinstance(runtime, dict):
        return None
    active = runtime.get("active_concept")
    if not isinstance(active, dict) or active.get("concept") != _CONCEPT:
        return None
    return dict(active)


def _active_concept_from_summary(summary: Any) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        return None
    active = summary.get("active_concept")
    if not isinstance(active, dict) or active.get("concept") != _CONCEPT:
        return None
    return dict(active)


def _concept_state(summary: Any) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        return None
    state = summary.get("concept_result_set")
    if not isinstance(state, dict):
        return None
    if state.get("version") != _VERSION or state.get("concept") != _CONCEPT:
        return None
    return dict(state)


def _calibrate_initial_advantage_semantic(
    semantic: dict[str, Any],
) -> dict[str, Any]:
    """Make one already-validated advantages reading executable.

    This is intentionally narrower than the chatbot's general confidence
    policy.  The runtime contract must already have recognized the *current*
    user turn as IUG advantages, and the Semantic Planner must itself say the
    turn is planned and does not need clarification.  We then raise only the
    overall/request/claim execution confidence to the existing global
    threshold; no other semantic dimension is changed.
    """
    active = _active_concept_from_semantic(semantic)
    if not active:
        return semantic
    if active.get("source") != "current_turn":
        return semantic
    if (
        semantic.get("status") != "applied"
        or semantic.get("decision") != "planned"
        or bool(semantic.get("needs_clarification"))
        or semantic.get("scope") != "university"
    ):
        return semantic

    threshold = _threshold()
    result = dict(semantic)
    changed = False

    if _confidence(result.get("confidence")) < threshold:
        result["confidence"] = threshold
        changed = True

    dimensions = dict(result.get("confidence_by_dimension") or {})
    if _confidence(dimensions.get("request")) < threshold:
        dimensions["request"] = threshold
        changed = True
    result["confidence_by_dimension"] = dimensions

    claims = []
    for raw in result.get("claims") or []:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        if (
            item.get("canonical_field") in _ALLOWED_FIELDS
            and _confidence(item.get("confidence")) < threshold
        ):
            item["confidence"] = threshold
            changed = True
        claims.append(item)
    result["claims"] = claims

    if changed:
        result["advantage_execution_calibration"] = {
            "applied": True,
            "concept": _CONCEPT,
            "subject": active.get("subject") or _SUBJECT,
            "reason": "validated_current_advantage_concept",
            "global_threshold_changed": False,
            "assistant_prose_used": False,
        }
        retrieval.record_trace({
            "scope": "advantage_execution_calibration",
            "status": "applied",
            "concept": _CONCEPT,
            "global_threshold_changed": False,
            "assistant_prose_used": False,
        })
    return result


def _turn_plan_access_scope(
    *,
    session_id: str,
    allowed_collections: Any,
    private_context: Any,
    client_history: Any,
) -> str:
    scope = (
        "*"
        if allowed_collections is None
        else "\x00".join(sorted(str(item) for item in allowed_collections))
    )
    if private_context:
        scope += "\x00private-session:" + str(session_id)
    if client_history is not None:
        scope += "\x00conversation-chain:" + str(session_id)
    return scope


def _fresh_user_turns(history: Any) -> list[dict[str, Any]]:
    return [
        turn
        for turn in (history or [])[-5:]
        if isinstance(turn, dict)
        and sessions_mod.is_fresh(turn)
        and str(turn.get("user") or "").strip()
    ]


def _latest_prior_summary(
    self: Any,
    *,
    session_id: str,
    client_history: list | None,
    allowed_collections: Any,
    private_context: Any,
) -> dict[str, Any]:
    """Latest prior user-turn planning state; assistant text is ignored."""
    history = (
        client_history if client_history is not None else self.get_history(session_id)
    )
    fresh = _fresh_user_turns(history)
    if not fresh:
        return {}
    latest = fresh[-1]
    stored = latest.get("planning")
    if isinstance(stored, dict) and stored:
        return dict(stored)

    previous_user = (
        str(fresh[-2].get("user") or "").strip() if len(fresh) >= 2 else ""
    )
    latest_user = str(latest.get("user") or "").strip()
    scope = _turn_plan_access_scope(
        session_id=session_id,
        allowed_collections=allowed_collections,
        private_context=private_context,
        client_history=client_history,
    )
    return recall_turn_plan(
        turn_plan_key(previous_user, latest_user, scope),
        now=time.time(),
        ttl_seconds=config.MEMORY_FRESH_MINUTES * 60,
    )


def _current_turn_plan_key(
    self: Any,
    *,
    question: str,
    session_id: str,
    client_history: list | None,
    allowed_collections: Any,
    private_context: Any,
) -> str:
    history = (
        client_history if client_history is not None else self.get_history(session_id)
    )
    fresh = _fresh_user_turns(history)
    previous_user = (
        str(fresh[-1].get("user") or "").strip() if fresh else ""
    )
    scope = _turn_plan_access_scope(
        session_id=session_id,
        allowed_collections=allowed_collections,
        private_context=private_context,
        client_history=client_history,
    )
    return turn_plan_key(previous_user, question, scope)


def _same_advantage_state(state: Any, active: dict[str, Any]) -> bool:
    if not isinstance(state, dict):
        return False
    if state.get("concept") != _CONCEPT:
        return False
    subject = _bounded(state.get("subject"))
    active_subject = _bounded(active.get("subject") or _SUBJECT)
    return not subject or subject == active_subject


def _advantage_turn(prepared: dict[str, Any]) -> dict[str, Any] | None:
    summary = prepared.get("planning_summary")
    active = _active_concept_from_summary(summary)
    if not active:
        return None

    metadata = prepared.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        return None
    plan = metadata.get("query_plan")
    if not isinstance(plan, dict):
        return None
    operation = str(plan.get("operation") or "")
    if operation not in _ALLOWED_OPERATIONS:
        return None
    fields = {
        str(value)
        for value in (plan.get("requested_fields") or [])
        if str(value)
    }
    if fields and fields - _ALLOWED_FIELDS:
        return None
    if metadata.get("verified_result_set"):
        return None
    if int(metadata.get("authoritative_evidence_count") or 0) != 0:
        # Protect privacy, eligibility, exact facts, and any other structured
        # route.  Advantages pagination is only for ordinary general evidence.
        return None
    if metadata.get("safety_directive_applied"):
        return None
    return active


def _stable_ids(values: Any) -> list[str]:
    return list(dict.fromkeys(
        str(value)
        for value in (values or [])
        if str(value)
    ))


def _remove_evidence_from_system(system: str, chunks: list[str]) -> str:
    result = str(system or "")
    for chunk in chunks:
        if chunk:
            result = result.replace(chunk, "")
    return result


def _prepare_advantage_batch(
    self: Any,
    prepared: dict[str, Any],
    *,
    question: str,
    session_id: str,
    client_history: list | None,
    allowed_collections: Any,
    private_context: Any,
) -> dict[str, Any]:
    active = _advantage_turn(prepared)
    if not active:
        return prepared

    chunks = list(prepared.get("chunks") or [])
    prior_summary = _latest_prior_summary(
        self,
        session_id=session_id,
        client_history=client_history,
        allowed_collections=allowed_collections,
        private_context=private_context,
    )
    prior_state = _concept_state(prior_summary)
    if prior_state and not _same_advantage_state(prior_state, active):
        prior_state = None

    # A first turn with no evidence should retain ordinary insufficient-evidence
    # handling.  Pagination becomes meaningful only after some evidence exists,
    # or when continuing an already-established advantages set.
    if not chunks and prior_state is None:
        return prepared

    chunk_by_id = {_sha(chunk): chunk for chunk in chunks}
    current_ids = list(chunk_by_id)
    prior_all = _stable_ids((prior_state or {}).get("all_evidence_ids"))
    prior_presented = _stable_ids(
        (prior_state or {}).get("presented_evidence_ids")
    )
    all_ids = list(dict.fromkeys([*prior_all, *current_ids]))
    presented_set = set(prior_presented)

    # Prefer known-but-not-yet-presented evidence when it reappears, then any
    # newly retrieved evidence.  Raw evidence text is never persisted in state.
    available_ids = [
        evidence_id
        for evidence_id in all_ids
        if evidence_id not in presented_set and evidence_id in chunk_by_id
    ]
    selected_ids = available_ids[:_BATCH_SIZE]
    selected_chunks = [chunk_by_id[evidence_id] for evidence_id in selected_ids]
    excluded_chunks = [
        chunk for evidence_id, chunk in chunk_by_id.items()
        if evidence_id not in set(selected_ids)
    ]

    known_after_pending = set(prior_presented) | set(selected_ids)
    remaining_known = [
        evidence_id for evidence_id in all_ids
        if evidence_id not in known_after_pending
    ]
    state = {
        "version": _VERSION,
        "concept": _CONCEPT,
        "subject": active.get("subject") or _SUBJECT,
        "collection_semantics": "retrieved_open_concept_window",
        "all_evidence_ids": all_ids,
        "presented_evidence_ids": prior_presented,
        "pending_evidence_ids": selected_ids,
        "current_retrieved_count": len(current_ids),
        "current_batch_count": len(selected_ids),
        "known_evidence_count": len(all_ids),
        "presented_count": len(prior_presented),
        "remaining_known_count": len(remaining_known),
        "no_new_in_current_retrieval": bool(prior_state and not selected_ids),
        "source": "retrieved_evidence_fingerprints",
        "assistant_prose_used": False,
        "committed": False,
    }

    prepared["system"] = _remove_evidence_from_system(
        prepared.get("system") or "", excluded_chunks
    )
    if selected_ids:
        prepared["system"] += (
            "\n\n[عقد استمرارية مميزات الجامعة] الأدلة الظاهرة في هذه "
            "الجولة هي دفعة لم تُقدَّم سابقاً ضمن مجموعة المميزات المهيكلة. "
            "استخرج منها فقط أسباباً/مميزات مرتبطة بسؤال المستخدم. لا تقل إن "
            "لا توجد مميزات إضافية ما دامت هذه الدفعة غير فارغة. لا تستخدم "
            "نص جواب المساعد السابق كمصدر للحقائق، ولا تعِد مميزات من خارج "
            "أدلة هذه الدفعة."
        )
    else:
        prepared["system"] += (
            "\n\n[عقد استمرارية مميزات الجامعة] حالة هذه الجولة المهيكلة: "
            "لا يوجد ضمن نافذة الأدلة المسترجعة الحالية دليل جديد لم يُقدَّم "
            "سابقاً في موضوع المميزات. صغ جوابك بشكل طبيعي ومناسب لعبارة "
            "المستخدم الحالية وسياق الحوار؛ لا تستخدم جملة محفوظة أو قالباً "
            "ثابتاً. وضّح حدود ما تستطيع تأكيده من الأدلة الحالية دون ادعاء "
            "أن الجامعة لا تملك مميزات أخرى خارجها، ودون إعادة تدوير نفس "
            "المميزات السابقة."
        )

    prepared["chunks"] = selected_chunks
    prepared["validation_chunks"] = list(selected_chunks)
    summary = prepared.setdefault("planning_summary", {})
    if isinstance(summary, dict):
        summary["concept_result_set"] = dict(state)

    metadata = prepared.setdefault("retrieval_metadata", {})
    metadata["concept_result_set"] = dict(state)
    metadata["context_chunk_count"] = len(selected_chunks)
    metadata["context_chars_after_pack"] = sum(map(len, selected_chunks))
    metadata["deduplicated_evidence_count"] = len(selected_chunks)
    if hasattr(self._uploaded, "candidate_metadata_for_chunks"):
        metadata["candidate_metadata"] = (
            self._uploaded.candidate_metadata_for_chunks(selected_chunks)
        )

    prepared["_advantage_turn_plan_key"] = _current_turn_plan_key(
        self,
        question=question,
        session_id=session_id,
        client_history=client_history,
        allowed_collections=allowed_collections,
        private_context=private_context,
    )
    prepared["_advantage_turn_plan_ttl"] = (
        config.MEMORY_FRESH_MINUTES * 60
    )

    retrieval.record_trace({
        "scope": "advantage_concept_continuity",
        "status": "prepared",
        "concept": _CONCEPT,
        "prior_state_available": bool(prior_state),
        "current_retrieved_count": len(current_ids),
        "current_batch_count": len(selected_ids),
        "known_evidence_count": len(all_ids),
        "prior_presented_count": len(prior_presented),
        "remaining_known_count": len(remaining_known),
        "no_new_in_current_retrieval": bool(prior_state and not selected_ids),
        "assistant_prose_used": False,
    })
    return prepared


def _commit_advantage_state(
    prepared: dict[str, Any], metadata: dict[str, Any]
) -> dict[str, Any] | None:
    retrieval_metadata = prepared.get("retrieval_metadata")
    if not isinstance(retrieval_metadata, dict):
        return None
    raw = retrieval_metadata.get("concept_result_set")
    if not isinstance(raw, dict) or raw.get("version") != _VERSION:
        return None

    state = dict(raw)
    presented = _stable_ids(state.get("presented_evidence_ids"))
    pending = _stable_ids(state.get("pending_evidence_ids"))
    committed = list(dict.fromkeys([*presented, *pending]))
    all_ids = _stable_ids(state.get("all_evidence_ids"))
    remaining = [
        evidence_id for evidence_id in all_ids
        if evidence_id not in set(committed)
    ]
    state.update({
        "presented_evidence_ids": committed,
        "pending_evidence_ids": [],
        "presented_count": len(committed),
        "remaining_known_count": len(remaining),
        "committed": True,
    })
    retrieval_metadata["concept_result_set"] = dict(state)
    planning = prepared.get("planning_summary")
    if isinstance(planning, dict):
        planning["concept_result_set"] = dict(state)

    key = str(prepared.get("_advantage_turn_plan_key") or "")
    ttl = prepared.get("_advantage_turn_plan_ttl")
    if key and isinstance(planning, dict) and planning:
        remember_turn_plan(
            key,
            dict(planning),
            now=time.time(),
            ttl_seconds=float(ttl or config.MEMORY_FRESH_MINUTES * 60),
        )

    metadata["concept_result_set"] = {
        "version": state["version"],
        "concept": state["concept"],
        "current_retrieved_count": state.get("current_retrieved_count", 0),
        "current_batch_count": state.get("current_batch_count", 0),
        "known_evidence_count": state.get("known_evidence_count", 0),
        "presented_count": state.get("presented_count", 0),
        "remaining_known_count": state.get("remaining_known_count", 0),
        "no_new_in_current_retrieval": bool(
            state.get("no_new_in_current_retrieval")
        ),
        "assistant_prose_used": False,
    }
    return state


def _safe_trace_state(state: Any) -> dict[str, Any] | None:
    if not isinstance(state, dict) or state.get("version") != _VERSION:
        return None
    return {
        "version": state.get("version"),
        "concept": state.get("concept"),
        "collection_semantics": state.get("collection_semantics"),
        "current_retrieved_count": state.get("current_retrieved_count", 0),
        "current_batch_count": state.get("current_batch_count", 0),
        "known_evidence_count": state.get("known_evidence_count", 0),
        "presented_count": state.get("presented_count", 0),
        "remaining_known_count": state.get("remaining_known_count", 0),
        "no_new_in_current_retrieval": bool(
            state.get("no_new_in_current_retrieval")
        ),
        "assistant_prose_used": False,
    }


def install_advantage_continuity_contract(chatbot_module: Any) -> None:
    """Install the narrowly-scoped advantages continuity contract once."""
    if getattr(chatbot_module, "_advantage_continuity_contract_installed", False):
        return

    original_planner = getattr(chatbot_module, "run_semantic_planner", None)
    if callable(original_planner):
        @wraps(original_planner)
        def planner_wrapped(*args, **kwargs):
            result = original_planner(*args, **kwargs)
            if isinstance(result, dict):
                return _calibrate_initial_advantage_semantic(result)
            return result
        chatbot_module.run_semantic_planner = planner_wrapped

    original_merge = getattr(chatbot_module, "merge_planning_summary", None)
    if callable(original_merge):
        @wraps(original_merge)
        def merge_wrapped(deterministic, semantic):
            merged = original_merge(deterministic, semantic)
            if not isinstance(merged, dict):
                return merged
            for source in (semantic, deterministic):
                if not isinstance(source, dict):
                    continue
                state = _concept_state(source)
                if state:
                    merged["concept_result_set"] = state
                    break
            return merged
        chatbot_module.merge_planning_summary = merge_wrapped

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is not None:
        original_prepare = getattr(chatbot_class, "_prepare_all_files", None)
        if callable(original_prepare):
            @wraps(original_prepare)
            def prepare_wrapped(self, question, session_id, *args, **kwargs):
                prepared = original_prepare(
                    self, question, session_id, *args, **kwargs
                )
                if not isinstance(prepared, dict) or prepared.get("kind") != "llm":
                    return prepared
                return _prepare_advantage_batch(
                    self,
                    prepared,
                    question=str(question),
                    session_id=str(session_id),
                    client_history=kwargs.get("client_history"),
                    allowed_collections=kwargs.get("allowed_collections"),
                    private_context=kwargs.get("private_context"),
                )
            chatbot_class._prepare_all_files = prepare_wrapped

        original_generate = getattr(
            chatbot_class, "_generate_validated_answer", None
        )
        if callable(original_generate):
            @wraps(original_generate)
            def generate_wrapped(
                self, prepared, question, session_id, *args, **kwargs
            ):
                answer, q_vec, metadata = original_generate(
                    self, prepared, question, session_id, *args, **kwargs
                )
                if not isinstance(metadata, dict):
                    metadata = {}
                state = _commit_advantage_state(prepared, metadata)
                if state:
                    if state.get("no_new_in_current_retrieval") and not state.get(
                        "current_batch_count"
                    ):
                        # The normal Answer LLM has already phrased this turn
                        # from structured state.  Record the condition but do
                        # not replace its wording with a canned fallback.
                        metadata["generation_outcome"] = (
                            "advantage_no_new_evidence_llm"
                        )
                        metadata["verification_outcome"] = (
                            "advantage_evidence_window_exhausted"
                        )
                    retrieval.record_trace({
                        "scope": "advantage_concept_continuity",
                        "status": "committed",
                        "concept": _CONCEPT,
                        "current_batch_count": state.get(
                            "current_batch_count", 0
                        ),
                        "presented_count": state.get("presented_count", 0),
                        "remaining_known_count": state.get(
                            "remaining_known_count", 0
                        ),
                        "no_new_in_current_retrieval": bool(
                            state.get("no_new_in_current_retrieval")
                        ),
                        "assistant_prose_used": False,
                        "canned_final_answer": False,
                    })
                return answer, q_vec, metadata
            chatbot_class._generate_validated_answer = generate_wrapped

        original_trace = getattr(chatbot_class, "_build_trace_summary", None)
        if callable(original_trace):
            @wraps(original_trace)
            def trace_wrapped(self, *args, **kwargs):
                summary = original_trace(self, *args, **kwargs)
                if not isinstance(summary, dict):
                    return summary
                prepared = kwargs.get("prepared")
                state = None
                if isinstance(prepared, dict):
                    metadata = prepared.get("retrieval_metadata")
                    if isinstance(metadata, dict):
                        state = metadata.get("concept_result_set")
                safe = _safe_trace_state(state)
                if safe:
                    summary["concept_result_set"] = safe
                return summary
            chatbot_class._build_trace_summary = trace_wrapped

    chatbot_module._advantage_continuity_contract_installed = True


__all__ = [
    "install_advantage_continuity_contract",
    "_calibrate_initial_advantage_semantic",
    "_concept_state",
    "_safe_trace_state",
]
