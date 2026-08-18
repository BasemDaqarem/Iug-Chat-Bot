"""Typed conversation state derived from completed turns.

This module owns two pieces of state that must survive into the next turn:

* the final planning summary, after structured result-set enrichment; and
* the shape of an explicitly rendered top-level list.

The latter is presentation state, not university evidence.  It can answer a
later reference such as ``كم عددهم؟`` only through the normal Answer LLM and
is never allowed to supply university facts.  Raw assistant prose is neither
persisted nor re-read: only item count and cryptographic fingerprints are
stored.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

from app import config, retrieval
from app import sessions as sessions_mod
from app.semantic_rag import remember_turn_plan, turn_plan_key


PRESENTED_LIST_VERSION = "presented-list-state-v1"
_TOP_LEVEL_ITEM_RE = re.compile(
    r"^(?:[-*+•]\s+|\d{1,3}[.)]\s+)(.+\S)\s*$"
)


def _sha(value: Any) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _fresh_user_turns(history: Any) -> list[dict[str, Any]]:
    return [
        turn
        for turn in (history or [])[-5:]
        if isinstance(turn, dict)
        and sessions_mod.is_fresh(turn)
        and str(turn.get("user") or "").strip()
    ]


def _access_scope(
    *,
    session_id: str,
    allowed_collections: Any,
    private_context: Any,
    client_history: Any,
) -> str:
    value = (
        "*"
        if allowed_collections is None
        else "\x00".join(sorted(str(item) for item in allowed_collections))
    )
    if private_context:
        value += "\x00private-session:" + str(session_id)
    if client_history is not None:
        value += "\x00conversation-chain:" + str(session_id)
    return value


def _valid_presented_list_state(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if value.get("version") != PRESENTED_LIST_VERSION:
        return None
    count = value.get("item_count")
    fingerprints = value.get("item_fingerprints")
    if (
        not isinstance(count, int)
        or count < 2
        or not isinstance(fingerprints, list)
        or len(fingerprints) != count
        or any(not isinstance(item, str) or len(item) != 64 for item in fingerprints)
    ):
        return None
    if value.get("state_authority") != "rendered_answer_structure":
        return None
    return dict(value)


def _top_level_items(answer: Any) -> list[str]:
    """Return explicit, unindented Markdown list items only.

    Requiring explicit top-level markers avoids guessing from prose paragraphs
    or counting nested details.  List-producing contracts can request this
    stable shape without changing answer facts or retrieval.
    """
    items: list[str] = []
    for raw_line in str(answer or "").splitlines():
        if raw_line[:1].isspace():
            continue
        match = _TOP_LEVEL_ITEM_RE.match(raw_line.strip())
        if not match:
            continue
        item = match.group(1).strip()
        if item:
            items.append(item)
    return items


def _presentation_state(
    prepared: dict[str, Any], answer: Any,
) -> dict[str, Any] | None:
    items = _top_level_items(answer)
    if len(items) < 2:
        return None
    summary = prepared.get("planning_summary")
    summary = summary if isinstance(summary, dict) else {}
    operation = str(summary.get("operation") or "")
    if operation in {"count", "conversation", "clarify"}:
        return None
    fields = [
        str(value)
        for value in (summary.get("requested_fields") or [])
        if str(value)
    ]
    active = summary.get("active_concept")
    active = active if isinstance(active, dict) else {}
    return {
        "version": PRESENTED_LIST_VERSION,
        "kind": "presented_items",
        "field": fields[0] if len(fields) == 1 else "general",
        "concept": str(active.get("concept") or "") or None,
        "subject": str(active.get("subject") or "")[:180] or None,
        "item_count": len(items),
        "item_fingerprints": [_sha(item) for item in items],
        "answer_sha256": _sha(answer),
        "collection_semantics": "rendered_complete_top_level_list",
        "state_authority": "rendered_answer_structure",
        "assistant_prose_used_for_university_facts": False,
    }


def _structured_count_contract(state: dict[str, Any]) -> dict[str, Any]:
    count = int(state["item_count"])
    return {
        "version": "structured-presentation-answer-v1",
        "source": "presented_list_state",
        "operation": "count",
        "expected_answer_type": "number",
        "authoritative": True,
        "result_set_kind": "presented_items",
        "field": str(state.get("field") or "general"),
        "unique_count": count,
        "value": count,
        "values": [],
        "member_records": [],
        "completeness_verified": True,
        "collection_semantics": state.get("collection_semantics"),
        "source_turn": "immediately_previous_rendered_list",
        "filters": {},
        "indeterminate_count": 0,
        "unevaluated_count": 0,
        "result_set_sha256": state.get("answer_sha256"),
    }


def postprocess_prepared(
    chatbot: Any,
    prepared: Any,
    *,
    question: str,
    session_id: str,
    kwargs: dict[str, Any],
) -> Any:
    """Attach a final-state cache key and execute validated list references."""
    if not isinstance(prepared, dict):
        return prepared
    client_history = kwargs.get("client_history")
    history = (
        client_history
        if client_history is not None
        else chatbot.get_history(session_id)
    )
    fresh = _fresh_user_turns(history)
    previous_user = str(fresh[-1].get("user") or "").strip() if fresh else ""
    scope = _access_scope(
        session_id=str(session_id),
        allowed_collections=kwargs.get("allowed_collections"),
        private_context=kwargs.get("private_context"),
        client_history=client_history,
    )
    prepared["_conversation_state_cache"] = {
        "key": turn_plan_key(previous_user, str(question), scope),
        "ttl_seconds": config.MEMORY_FRESH_MINUTES * 60,
    }

    summary = prepared.get("planning_summary")
    summary = summary if isinstance(summary, dict) else {}
    referenced = _valid_presented_list_state(
        summary.get("referenced_presented_list")
    )
    if referenced:
        prepared["structured_answer"] = _structured_count_contract(referenced)
        metadata = prepared.setdefault("retrieval_metadata", {})
        metadata["presented_list_reference"] = {
            "version": referenced["version"],
            "field": referenced.get("field"),
            "item_count": referenced["item_count"],
            "state_authority": referenced["state_authority"],
            "assistant_prose_used_for_university_facts": False,
            "answer_llm_required": True,
        }
        retrieval.record_trace({
            "scope": "conversation_state",
            "status": "presented_list_count_bound",
            "item_count": referenced["item_count"],
            "assistant_prose_used_for_university_facts": False,
            "answer_llm_required": True,
        })
    return prepared


def finalize_turn_state(
    prepared: Any, answer: Any, metadata: Any,
) -> dict[str, Any]:
    """Persist the post-generation summary, never its preliminary projection."""
    if not isinstance(metadata, dict):
        metadata = {}
    if not isinstance(prepared, dict):
        return metadata
    summary = prepared.get("planning_summary")
    if not isinstance(summary, dict):
        summary = {}
        prepared["planning_summary"] = summary

    state = _presentation_state(prepared, answer)
    if state:
        summary["presented_list_state"] = state
        metadata["presented_list_state"] = {
            "version": state["version"],
            "field": state["field"],
            "concept": state.get("concept"),
            "item_count": state["item_count"],
            "state_authority": state["state_authority"],
            "assistant_prose_used_for_university_facts": False,
        }
    else:
        summary.pop("presented_list_state", None)

    descriptor = prepared.get("_conversation_state_cache")
    descriptor = descriptor if isinstance(descriptor, dict) else {}
    key = str(descriptor.get("key") or "")
    if key and summary:
        remember_turn_plan(
            key,
            dict(summary),
            now=time.time(),
            ttl_seconds=float(
                descriptor.get("ttl_seconds")
                or config.MEMORY_FRESH_MINUTES * 60
            ),
        )
        retrieval.record_trace({
            "scope": "conversation_state",
            "status": "final_planning_summary_persisted",
            "active_result_set": isinstance(
                summary.get("active_result_set"), dict
            ),
            "presented_list_state": bool(state),
            "pre_generation_summary_persisted": False,
        })
    return metadata


__all__ = [
    "PRESENTED_LIST_VERSION",
    "_top_level_items",
    "_valid_presented_list_state",
    "finalize_turn_state",
    "postprocess_prepared",
]
