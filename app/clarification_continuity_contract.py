"""Preserve the exact request across scalar clarification turns.

A clarification answer such as a bare degree level is a value for the pending
request, not a new request to re-derive from the whole dialogue.  This module
uses only validated planning state from the immediately preceding user turn and
an explicit current scalar.  It never reads assistant prose as authority and it
adds no LLM call, retrieval wave, reranker, or phrase-specific domain rule.
"""

from __future__ import annotations

from functools import wraps
import time
from typing import Any

from app import config, query_rewrite, retrieval
from app import sessions as sessions_mod
from app.semantic_rag import recall_turn_plan, turn_plan_key
from app.text_norm import normalize_arabic, tokenize


_FIELD_QUERY_LABELS = {
    "fee": "سعر الساعة",
    "admission_cutoff": "مفتاح القبول",
    "branch": "فروع الثانوية المقبولة",
    "requirements": "متطلبات القبول",
    "programs": "البرامج المتاحة",
    "documents": "الوثائق المطلوبة",
    "procedures": "الإجراءات المطلوبة",
    "date": "الموعد",
    "contact": "بيانات التواصل",
    "link": "الرابط الرسمي",
}

_ENTITY_KEYS = ("program", "faculty", "department", "person_role")
_ALLOWED_SUMMARY_ENTITY_KEYS = {
    "program", "faculty", "department", "person_role",
    "degree_level", "branch", "rate", "transfer_scope",
}

# Structural words that make a degree mention a new question/request rather
# than a bare value supplied to the pending turn.  This is deliberately a
# negative safety gate, not an Arabic intent parser.
_REQUEST_MARKERS = {
    "كم", "كيف", "هل", "شو", "ايش", "ليش", "مين", "متى", "وين",
    "سعر", "رسوم", "قبول", "مفتاح", "تخصص", "برنامج", "برامج",
    "كلية", "كليه", "قارن", "افضل", "أفضل", "اريد", "بدي", "اعطني",
}


def _bounded(value: Any, limit: int = 180) -> str:
    return str(value or "").strip()[:limit]


def _summary_with_pending(original, semantic: dict[str, Any]) -> dict[str, Any]:
    """Extend the existing semantic summary without changing its authority."""
    summary = dict(original(semantic) or {})
    if not summary:
        return summary

    entities = semantic.get("entities")
    if isinstance(entities, dict):
        safe_entities = {
            str(key): value
            for key, value in entities.items()
            if str(key) in _ALLOWED_SUMMARY_ENTITY_KEYS
            and value not in (None, "")
        }
        if safe_entities:
            summary["entities"] = safe_entities

    needs_clarification = bool(
        semantic.get("needs_clarification")
        or semantic.get("decision") == "clarify"
        or semantic.get("answer_mode") == "clarify"
    )
    summary["needs_clarification"] = needs_clarification
    if not needs_clarification:
        return summary

    requested_fields = [
        str(value)
        for value in (semantic.get("requested_fields") or [])
        if str(value) and str(value) != "general"
    ]
    if not requested_fields:
        requested_fields = [
            str(item.get("canonical_field") or "")
            for item in (semantic.get("claims") or [])
            if isinstance(item, dict)
            and str(item.get("canonical_field") or "")
            and str(item.get("canonical_field") or "") != "general"
        ]
    requested_fields = list(dict.fromkeys(requested_fields))
    if not requested_fields:
        return summary

    summary["pending_clarification"] = {
        "requested_fields": requested_fields,
        "domains": list(semantic.get("domains") or []),
        "operation": str(semantic.get("operation") or "lookup"),
        "entities": dict(summary.get("entities") or {}),
        "entity_candidates": list(summary.get("entity_candidates") or []),
        "source": "validated_semantic_pending_request",
    }
    return summary


def _turn_plan_access_scope(
    *,
    session_id: str,
    allowed_collections: Any,
    private_context: Any,
    client_history: Any,
) -> str:
    scope = (
        "*" if allowed_collections is None
        else "\x00".join(sorted(str(item) for item in allowed_collections))
    )
    if private_context:
        scope += "\x00private-session:" + str(session_id)
    if client_history is not None:
        scope += "\x00conversation-chain:" + str(session_id)
    return scope


def _latest_planning_summary(
    self: Any,
    *,
    session_id: str,
    client_history: list | None,
    allowed_collections: Any,
    private_context: Any,
) -> dict[str, Any]:
    history = (
        client_history if client_history is not None
        else self.get_history(session_id)
    )
    fresh = [
        turn for turn in (history or [])[-5:]
        if isinstance(turn, dict) and sessions_mod.is_fresh(turn)
        and str(turn.get("user") or "").strip()
    ]
    if not fresh:
        return {}
    latest = fresh[-1]
    stored = latest.get("planning")
    if isinstance(stored, dict) and stored:
        return dict(stored)

    previous_user = (
        str(fresh[-2].get("user") or "").strip()
        if len(fresh) >= 2 else ""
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


def _is_bare_degree_update(question: str) -> tuple[bool, str | None]:
    degree = query_rewrite.detect_degree_level(question)
    if not degree:
        return False, None
    normalized = normalize_arabic(question)
    tokens = [normalize_arabic(token) for token in tokenize(normalized)]
    if not tokens or len(tokens) > 4:
        return False, degree
    if any(marker in tokens or marker in normalized for marker in _REQUEST_MARKERS):
        return False, degree
    if "?" in question or "؟" in question:
        return False, degree
    return True, degree


def _pending_request(summary: dict[str, Any]) -> dict[str, Any] | None:
    pending = summary.get("pending_clarification")
    if isinstance(pending, dict) and pending.get("requested_fields"):
        return dict(pending)

    # Safety first: never reinterpret an ordinary completed turn as pending.
    # The compatibility form is accepted only when the stored semantic summary
    # explicitly says the immediately preceding turn still needed clarification.
    if summary.get("needs_clarification") is not True:
        return None
    fields = [
        str(value)
        for value in (summary.get("requested_fields") or [])
        if str(value) and str(value) != "general"
    ]
    if not fields:
        return None
    return {
        "requested_fields": list(dict.fromkeys(fields)),
        "domains": list(summary.get("domains") or []),
        "operation": str(summary.get("operation") or "lookup"),
        "entities": dict(summary.get("entities") or {}),
        "entity_candidates": list(summary.get("entity_candidates") or []),
        "source": "validated_previous_pending_state",
    }


def _entity_phrase(pending: dict[str, Any]) -> str:
    entities = pending.get("entities")
    if isinstance(entities, dict):
        for key in _ENTITY_KEYS:
            value = _bounded(entities.get(key))
            if not value:
                continue
            if key == "faculty" and "كلية" not in normalize_arabic(value):
                return "كلية " + value
            if key == "program" and "برنامج" not in normalize_arabic(value):
                return "برنامج " + value
            return value
    candidates = [
        _bounded(value)
        for value in (pending.get("entity_candidates") or [])
        if _bounded(value)
    ]
    return candidates[0] if len(candidates) == 1 else ""


def _resume_question(
    pending: dict[str, Any], *, degree: str, original_question: str
) -> str | None:
    fields = [
        str(value) for value in (pending.get("requested_fields") or [])
        if str(value) and str(value) != "general"
    ]
    labels = [
        _FIELD_QUERY_LABELS[field]
        for field in fields
        if field in _FIELD_QUERY_LABELS
    ]
    if not labels:
        return None
    entity = _entity_phrase(pending)
    parts = [" و ".join(labels)]
    if entity:
        parts.append(entity)
    parts.append(str(degree))
    return " ".join(part for part in parts if part).strip()


def install_clarification_continuity_contract(chatbot_module: Any) -> None:
    """Install the clarification continuity repair exactly once."""
    if getattr(chatbot_module, "_clarification_continuity_contract_installed", False):
        return

    original_summary = getattr(chatbot_module, "semantic_planning_summary", None)
    if callable(original_summary):
        @wraps(original_summary)
        def summary_wrapped(semantic):
            return _summary_with_pending(original_summary, semantic)
        chatbot_module.semantic_planning_summary = summary_wrapped

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    original_prepare = getattr(chatbot_class, "_prepare_all_files", None)
    if callable(original_prepare):
        @wraps(original_prepare)
        def prepare_wrapped(self, question, session_id, *args, **kwargs):
            client_history = kwargs.get("client_history")
            allowed_collections = kwargs.get("allowed_collections")
            private_context = kwargs.get("private_context")
            summary = _latest_planning_summary(
                self,
                session_id=session_id,
                client_history=client_history,
                allowed_collections=allowed_collections,
                private_context=private_context,
            )
            pending = _pending_request(summary) if summary else None
            bare_degree, degree = _is_bare_degree_update(question)
            resumed_question = (
                _resume_question(
                    pending,
                    degree=str(degree),
                    original_question=question,
                )
                if pending and bare_degree and degree else None
            )

            if not resumed_question:
                return original_prepare(self, question, session_id, *args, **kwargs)

            resumed_kwargs = dict(kwargs)
            # A guest retrieval_question was derived from the literal short
            # answer. Once the pending request is validated, the resumed
            # structured request owns both conversation and retrieval meaning.
            resumed_kwargs["retrieval_question"] = resumed_question
            prepared = original_prepare(
                self,
                resumed_question,
                session_id,
                *args,
                **resumed_kwargs,
            )
            if not isinstance(prepared, dict):
                return prepared

            metadata = prepared.setdefault("retrieval_metadata", {})
            fields = list(dict.fromkeys(
                str(value)
                for value in (pending.get("requested_fields") or [])
                if str(value) and str(value) != "general"
            ))
            metadata["clarification_resume"] = {
                "applied": True,
                "source": pending.get("source"),
                "filled_slot": "degree_level",
                "requested_fields": fields,
                "preserved_field_count": len(fields),
                "assistant_prose_used": False,
            }
            system = str(prepared.get("system") or "")
            prepared["system"] = system + (
                "\n\n[عقد استئناف توضيح مهيكل] المستخدم قدّم قيمة المرحلة "
                "الناقصة للطلب السابق. أجب فقط عن الحقول المطلوبة في ذلك "
                "الطلب ولا توسّع الإجابة إلى معلومات مجاورة. الحقول المطلوبة: "
                + "، ".join(fields)
                + ". لا تضف قائمة برامج أو مفتاح قبول أو رسوم إلا إذا كان "
                "ذلك الحقل موجوداً صراحةً في هذه القائمة."
            )
            planning = prepared.setdefault("planning_summary", {})
            if isinstance(planning, dict):
                planning["clarification_resume"] = {
                    "filled_slot": "degree_level",
                    "requested_fields": fields,
                    "source": "validated_previous_pending_state",
                }
            retrieval.record_trace({
                "scope": "clarification_continuity",
                "status": "resumed",
                "filled_slot": "degree_level",
                "requested_field_count": len(fields),
                "assistant_prose_used": False,
            })
            return prepared
        chatbot_class._prepare_all_files = prepare_wrapped

    chatbot_module._clarification_continuity_contract_installed = True


__all__ = [
    "install_clarification_continuity_contract",
    "_is_bare_degree_update",
    "_pending_request",
    "_resume_question",
]
