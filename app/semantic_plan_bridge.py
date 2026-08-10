"""Bridge validated semantic subjects into the live deterministic QueryPlan.

``semantic_contract`` validates/canonicalizes the language model's subject.
The legacy ``_apply_semantic_plan`` still re-grounds model entities against the
literal current query and therefore can discard a valid canonical alias or keep
a stale deterministic subject.  This bridge runs *after* that legacy merge and
only projects a subject that already passed the semantic contract.

It does not call an LLM, choose evidence, or invent a subject.  Its authority is
limited to replacing the plan's subject/reference and appending the validated
canonical subject to deterministic retrieval queries.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from app.text_norm import normalize_arabic


_TEXTUAL_ENTITY_KEYS = ("faculty", "program", "department", "person_role")
_TRUSTED_ACTIONS = {"current_canonical", "model", "history"}
_REFERENCE_CONTEXTS = {"followup", "correction", "assistant_reference"}
_NON_IDENTITY_FIELDS = {
    "scholarships", "scholarship_rate", "scholarship_retention",
}


def _subject(semantic: Any) -> tuple[str, str] | None:
    if not isinstance(semantic, dict):
        return None
    contract = semantic.get("semantic_contract")
    if not isinstance(contract, dict) or contract.get("action") not in _TRUSTED_ACTIONS:
        return None
    entities = semantic.get("entities")
    if not isinstance(entities, dict):
        return None
    for key in _TEXTUAL_ENTITY_KEYS:
        value = str(entities.get(key) or "").strip()
        if value:
            return key, value
    return None


def _append_subject(query: Any, subject: str, *, limit: int = 1200) -> str:
    text = str(query or "").strip()
    if not text:
        return subject[:limit]
    if normalize_arabic(subject) in normalize_arabic(text):
        return text[:limit]
    return f"{text} — {subject}"[:limit]


def _project_subject(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    found = _subject(semantic)
    if not found:
        return
    entity_key, subject = found

    entities = getattr(plan, "entities", None)
    if not isinstance(entities, dict):
        entities = {}
    else:
        entities = dict(entities)
    for key in _TEXTUAL_ENTITY_KEYS:
        entities.pop(key, None)
    entities[entity_key] = subject
    plan.entities = entities

    if frame is not None:
        if hasattr(frame, "reference"):
            frame.reference = subject
        if hasattr(frame, "active_topic"):
            frame.active_topic = subject

    semantic_fields = {
        str(item.get("canonical_field") or "")
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "")
        and str(item.get("canonical_field") or "") not in _NON_IDENTITY_FIELDS
    }
    requested_fields = {
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value)
    }
    target_fields = semantic_fields or requested_fields

    for claim in getattr(plan, "claims", None) or []:
        field_name = str(getattr(claim, "canonical_field", "") or "")
        if field_name in _NON_IDENTITY_FIELDS:
            continue
        if target_fields and field_name not in target_fields:
            continue
        claim.entity = subject
        if hasattr(claim, "retrieval_query"):
            claim.retrieval_query = _append_subject(
                getattr(claim, "retrieval_query", ""), subject, limit=600
            )
        if hasattr(claim, "resolution_source"):
            claim.resolution_source = "semantic_contract"

    if hasattr(plan, "standalone_query"):
        plan.standalone_query = _append_subject(
            getattr(plan, "standalone_query", ""), subject
        )

    semantic_filters = semantic.get("metadata_filters")
    if isinstance(semantic_filters, dict):
        filters = dict(semantic_filters)
        for key in ("faculty", "program"):
            value = str(filters.get(key) or "").strip()
            if value and key != entity_key:
                filters.pop(key, None)
        if entity_key in {"faculty", "program"}:
            filters[entity_key] = subject
        plan.semantic_metadata_filters = filters

    context_mode = str(semantic.get("context_mode") or "").strip()
    if context_mode in _REFERENCE_CONTEXTS:
        if hasattr(plan, "context_mode"):
            plan.context_mode = context_mode
        if hasattr(plan, "is_followup"):
            plan.is_followup = True
        if frame is not None and hasattr(frame, "context_mode"):
            frame.context_mode = context_mode
    elif context_mode == "independent" and semantic.get("semantic_contract", {}).get(
        "action"
    ) == "current_canonical":
        if hasattr(plan, "context_mode"):
            plan.context_mode = "independent"
        if hasattr(plan, "is_followup"):
            plan.is_followup = False
        if frame is not None and hasattr(frame, "context_mode"):
            frame.context_mode = "independent"

    if (
        not semantic.get("needs_clarification")
        and getattr(plan, "claims", None)
        and hasattr(plan, "requires_clarification")
    ):
        plan.requires_clarification = False


def install_semantic_plan_bridge(chatbot_module: Any) -> None:
    """Install once on ``IUGChatbot._apply_semantic_plan``."""
    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is None:
        return
    if getattr(chatbot_class, "_semantic_plan_bridge_installed", False):
        return
    original = getattr(chatbot_class, "_apply_semantic_plan", None)
    if not callable(original):
        return

    @wraps(original)
    def wrapped(plan, frame, semantic, *, min_confidence=0.82):
        applied = original(
            plan,
            frame,
            semantic,
            min_confidence=min_confidence,
        )
        if isinstance(semantic, dict):
            _project_subject(plan, frame, semantic)
        return applied

    chatbot_class._apply_semantic_plan = staticmethod(wrapped)
    chatbot_class._semantic_plan_bridge_installed = True


__all__ = ["install_semantic_plan_bridge", "_project_subject"]
