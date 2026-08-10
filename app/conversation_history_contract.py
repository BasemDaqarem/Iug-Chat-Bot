"""Exact conversation-history recall after Semantic planning.

Semantic owns the meaning of the turn.  This contract only executes a bounded
conversation-state operation when the planner already classified the request as
``operation=conversation`` and the user is clearly asking to retrieve prior
turns.  It never treats assistant prose as university evidence and never runs a
second answer LLM merely to copy text the application already has.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from app import retrieval, sessions as sessions_mod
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


def _exact_history_answer(turns: list[dict]) -> str:
    lines = ["آخر الأسئلة والأجوبة المحفوظة في هذه المحادثة:"]
    for index, turn in enumerate(turns, start=1):
        user = str(turn.get("user") or "").strip()
        assistant = str(turn.get("assistant") or "").strip()
        lines.extend((
            f"{index}. سؤال: {user}",
            f"   جواب: {assistant}",
        ))
    return "\n".join(lines)


def install_conversation_history_contract(chatbot_module: Any) -> None:
    """Install exact transcript recall exactly once, after semantic runtime."""
    if getattr(chatbot_module, "_conversation_history_contract_installed", False):
        return
    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is None:
        return

    original_prepare = getattr(chatbot_class, "_prepare_all_files", None)
    if callable(original_prepare):
        @wraps(original_prepare)
        def prepare_wrapped(self, question, session_id, *args, **kwargs):
            prepared = original_prepare(self, question, session_id, *args, **kwargs)
            if not isinstance(prepared, dict) or prepared.get("kind") == "direct_llm":
                return prepared
            metadata = prepared.get("retrieval_metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            semantic = metadata.get("semantic_planner")
            semantic = semantic if isinstance(semantic, dict) else {}
            history = _history_from_call(self, str(session_id), kwargs)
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
            prepared["kind"] = "conversation_history_recall"
            prepared["conversation_history_turns"] = history[-5:]
            prepared["chunks"] = []
            prepared["validation_chunks"] = []
            prepared["source"] = "conversation_history_state"
            return prepared
        chatbot_class._prepare_all_files = prepare_wrapped

    original_generate = getattr(chatbot_class, "_generate_validated_answer", None)
    if callable(original_generate):
        @wraps(original_generate)
        def generate_wrapped(self, prepared, question, session_id, *args, **kwargs):
            if not isinstance(prepared, dict) or prepared.get("kind") != "conversation_history_recall":
                return original_generate(
                    self, prepared, question, session_id, *args, **kwargs
                )
            turns = [
                dict(turn)
                for turn in (prepared.get("conversation_history_turns") or [])
                if isinstance(turn, dict)
            ]
            answer = _exact_history_answer(turns)
            metadata = prepared.get("retrieval_metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            planner_calls = int(metadata.get("semantic_planner_call_count", 0))
            turn_ids = []
            for turn in turns:
                turn_id = str(turn.get("turn_id") or "").strip()
                if turn_id:
                    turn_ids.append(turn_id)
            validation = {
                "answer_check_retry": False,
                "answer_check_issues": [],
                "answer_check_post_retry_issues": [],
                "answer_check_safety_fallback": False,
                "answer_integrity_findings": [],
                "answer_integrity_advisory_only": False,
                "final_answer_origin": "conversation_history_state",
                "llm_generation_count": 0,
                "llm_call_count": planner_calls,
                "semantic_planner_call_count": planner_calls,
                "semantic_verifier_call_count": 0,
                "llm_generation_limit": 1,
                "generation_outcome": "exact_conversation_history_recall",
                "turn_status": sessions_mod.TurnStatus.GROUNDED,
                "semantic_verifier": {
                    "called": False,
                    "status": "not_applicable",
                    "decision": None,
                },
                "verification_outcome": "conversation_history_exact_state",
                "history_turn_ids_used": turn_ids,
                "prompt_sha256": None,
                "generation_latency_ms": 0,
                "structured_answer_integrity": {
                    "checked": True,
                    "matched": True,
                    "handling": "exact_conversation_history_state",
                    "mismatch_reasons": [],
                },
            }
            retrieval.record_trace({
                "scope": "conversation_history_recall",
                "status": "applied",
                "turn_count": len(turns),
                "answer_generation_calls": 0,
                "semantic_planner_calls": planner_calls,
            })
            return answer, None, validation
        chatbot_class._generate_validated_answer = generate_wrapped

    chatbot_module._conversation_history_contract_installed = True


__all__ = [
    "install_conversation_history_contract",
    "_is_history_recall_request",
]
