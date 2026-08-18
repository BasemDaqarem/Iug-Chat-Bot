"""Conversation-history projection after Semantic planning.

Semantic owns the meaning of the turn.  This contract only executes a bounded
conversation-state operation when the planner already classified the request as
``operation=conversation`` and the user is clearly asking to retrieve prior
turns. It never treats assistant prose as university evidence; the projected
transcript is always verbalized by the normal Answer LLM.
"""

from __future__ import annotations

from typing import Any

import json

from app.text_norm import normalize_arabic


_HISTORY_OBJECT_MARKERS = (
    "سؤال", "اسئل", "جواب", "اجاب", "رد", "رسال", "محادث", "سجل",
)
_HISTORY_TIME_MARKERS = (
    "اخر", "السابق", "سابق", "قبل", "طرحت", "سالت", "حكيت", "قلت", "ذكرت",
)
_HISTORY_RETRIEVAL_MARKERS = (
    "ابعت", "ارسل", "اعط", "هات", "ذكر", "ورج", "شو", "ما هي", "ما كان",
)


def _is_history_recall_request(question: str) -> bool:
    """High-precision execution guard under Semantic ``conversation`` intent.

    This is not a general Arabic intent parser.  Semantic has already selected
    the conversation operation; these three independent lexical dimensions
    merely prevent greetings/opinions from being mistaken for an exact
    transcript-retrieval command.
    """
    text = normalize_arabic(str(question or "")).lower()
    return bool(
        any(marker in text for marker in _HISTORY_OBJECT_MARKERS)
        and any(marker in text for marker in _HISTORY_TIME_MARKERS)
        and any(marker in text for marker in _HISTORY_RETRIEVAL_MARKERS)
    )


def _history_from_call(self: Any, session_id: str, kwargs: dict[str, Any]) -> list[dict]:
    supplied = kwargs.get("client_history")
    history = supplied if supplied is not None else self.get_history(session_id)
    return [
        dict(turn)
        for turn in (history or [])
        if isinstance(turn, dict)
        and str(turn.get("user") or "").strip()
        and str(turn.get("assistant") or "").strip()
    ]


def postprocess_prepared(
    chatbot: Any,
    prepared: Any,
    *,
    question: str,
    session_id: str,
    kwargs: dict[str, Any],
) -> Any:
    """Select exact transcript recall after semantic planning."""
    if not isinstance(prepared, dict) or prepared.get("kind") == "direct_llm":
        return prepared
    metadata = prepared.get("retrieval_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    semantic = metadata.get("semantic_planner")
    semantic = semantic if isinstance(semantic, dict) else {}
    history = _history_from_call(chatbot, str(session_id), kwargs)
    semantic_conversation = bool(
        semantic.get("status") == "applied"
        and str(semantic.get("operation") or "") == "conversation"
    )
    recall = bool(
        semantic_conversation
        and history
        and _is_history_recall_request(str(question))
    )
    metadata["conversation_history_recall"] = {
        "semantic_conversation_operation": semantic_conversation,
        "history_available": bool(history),
        "turn_count": len(history),
        "exact_recall_applied": recall,
    }
    prepared["retrieval_metadata"] = metadata
    if not recall:
        return prepared
    turns = history[-5:]
    prepared["conversation_history_turns"] = turns
    transcript = [
        {
            "user": str(turn.get("user") or "").strip(),
            "assistant": str(turn.get("assistant") or "").strip(),
        }
        for turn in turns
    ]
    prepared["system"] = str(prepared.get("system") or "") + (
        "\n\n[حالة محادثة مهيكلة — ليست دليلاً على حقائق الجامعة]\n"
        + json.dumps(transcript, ensure_ascii=False, separators=(",", ":"))
        + "\nأجب عن طلب استرجاع المحادثة من هذه الحالة فقط، مع إبقاء "
        "النص المنقول واضحًا أنه سجل محادثة لا مصدر معرفة جامعية."
    )
    prepared["source"] = "conversation_history_state_llm"
    metadata["conversation_history_recall"]["answer_llm_required"] = True
    return prepared


def install_conversation_history_contract(chatbot_module: Any) -> None:
    """Register exact transcript recall in the shared RAG lifecycle."""
    if getattr(chatbot_module, "_conversation_history_contract_installed", False):
        return
    from app.rag_lifecycle import register_rag_component

    register_rag_component(chatbot_module, "conversation_history")
    chatbot_module._conversation_history_contract_installed = True


__all__ = [
    "install_conversation_history_contract",
    "_is_history_recall_request",
    "postprocess_prepared",
]
