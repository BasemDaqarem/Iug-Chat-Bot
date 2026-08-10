"""Bridge validated semantic comparison state into the live QueryPlan.

The semantic model owns comparison meaning and sides. Deterministic contracts
may validate/canonicalize that reading, but a later singular slot projection
must never collapse a valid multi-entity comparison. This bridge is therefore
installed after slot reconciliation and is the final structural owner of the
field × comparison-entity matrix before QueryPlan execution.

It adds no LLM call and does not generate answer text.
"""

from __future__ import annotations

from functools import wraps
from types import SimpleNamespace
from typing import Any

from app import name_vocabulary
from app.entity_mentions import explicit_corpus_entities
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


def _same_entity(left: Any, right: Any) -> bool:
    vocabulary = name_vocabulary.installed()
    left_text = str(left or "").strip()
    right_text = str(right or "").strip()
    if not left_text or not right_text:
        return False
    left_canonical = vocabulary.resolve(left_text)
    right_canonical = vocabulary.resolve(right_text)
    if left_canonical and right_canonical:
        return left_canonical == right_canonical
    return normalize_arabic(left_text) == normalize_arabic(right_text)


def _entity_kind(value: Any) -> str | None:
    vocabulary = name_vocabulary.installed()
    canonical = vocabulary.resolve(value)
    return vocabulary.kind_of(canonical) if canonical else None


def _explicit_comparison_entities(question: str) -> list[str]:
    return [
        str(item["value"])
        for item in explicit_corpus_entities(question, limit=6)
    ]


def _recovery_candidates(
    question: str,
    existing_entities: list[str],
) -> tuple[list[str], int]:
    mentions = explicit_corpus_entities(question, limit=6)
    if not mentions:
        return [], 0

    existing_kinds = {
        kind for kind in (_entity_kind(value) for value in existing_entities)
        if kind
    }
    if len(existing_kinds) == 1:
        wanted_kind = next(iter(existing_kinds))
        compatible = [
            str(item["value"])
            for item in mentions
            if item.get("kind") == wanted_kind
        ]
        return (compatible if len(compatible) == 2 else []), len(mentions)

    if not existing_entities:
        mention_kinds = {item.get("kind") for item in mentions if item.get("kind")}
        if len(mention_kinds) == 1 and len(mentions) == 2:
            return [str(item["value"]) for item in mentions], len(mentions)

    return [], len(mentions)


def _comparison_fields(semantic: dict[str, Any]) -> list[str]:
    requested = [
        str(value).strip()
        for value in (semantic.get("requested_fields") or [])
        if str(value).strip()
    ]
    claim_fields = [
        str(item.get("canonical_field") or "").strip()
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "").strip()
    ]
    fields = list(dict.fromkeys(requested or claim_fields))
    specific = [field for field in fields if field != "general"]
    # `general` is a real comparison dimension when it is the only requested
    # field (e.g. "فرق عام/نبذة/هدف كل تخصص"). It must become one claim per
    # side instead of being discarded as if it were merely metadata noise.
    return specific or (["general"] if "general" in fields else [])


def _matrix_complete(
    claims: list[dict[str, Any]],
    *,
    fields: list[str],
    entities: list[str],
) -> bool:
    for field_name in fields:
        for entity in entities:
            if not any(
                str(item.get("canonical_field") or "") == field_name
                and item.get("entity")
                and _same_entity(item.get("entity"), entity)
                for item in claims
            ):
                return False
    return True


def _complete_comparison_claim_matrix(
    semantic: dict[str, Any],
    *,
    entities: list[str],
    question: str,
) -> None:
    fields = _comparison_fields(semantic)
    if not fields:
        return
    existing = [
        dict(item)
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
    ]
    if _matrix_complete(existing, fields=fields, entities=entities):
        return

    expanded: list[dict[str, Any]] = []
    for field_name in fields:
        templates = [
            item for item in existing
            if str(item.get("canonical_field") or "") == field_name
        ]
        for index, entity in enumerate(entities):
            template = next((
                item for item in templates
                if item.get("entity") and _same_entity(item.get("entity"), entity)
            ), None)
            if template is None and templates:
                template = templates[min(index, len(templates) - 1)]
            item = dict(template or {})
            item["canonical_field"] = field_name
            item["entity"] = entity
            item["surface_text"] = str(item.get("surface_text") or question)[:500]
            item["answer_type"] = str(item.get("answer_type") or "text")[:60]
            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            item["confidence"] = max(confidence, 0.9)
            item["refined_query"] = _append_subject(
                item.get("refined_query")
                or semantic.get("standalone_query")
                or question,
                entity,
                limit=600,
            )
            expanded.append(item)
    if expanded:
        semantic["claims"] = expanded


def _raw_model_comparison_count(semantic: dict[str, Any]) -> int | None:
    model_reading = semantic.get("model_reading")
    if isinstance(model_reading, dict):
        value = model_reading.get("comparison_entity_count")
        if isinstance(value, int):
            return value
    value = semantic.get("raw_model_comparison_entity_count")
    return value if isinstance(value, int) else None


def _prepare_comparison_semantic(plan: Any, semantic: dict[str, Any]) -> dict[str, Any] | None:
    if str(semantic.get("operation") or "") != "compare":
        return None
    if semantic.get("needs_clarification") or str(semantic.get("decision") or "") == "clarify":
        return None

    existing_entities = [
        str(value).strip()
        for value in (semantic.get("comparison_entities") or [])[:6]
        if str(value or "").strip()
    ]
    before_count = len(existing_entities)
    question = str(getattr(plan, "original_question", "") or "")
    candidates, explicit_count = _recovery_candidates(question, existing_entities)
    recovered = False

    if before_count < 2 and len(candidates) == 2:
        existing_entities = list(candidates)
        semantic["comparison_entities"] = list(existing_entities)
        recovered = True

    semantic_claim_count_before = len(semantic.get("claims") or [])
    if len(existing_entities) >= 2:
        _complete_comparison_claim_matrix(
            semantic,
            entities=existing_entities,
            question=question,
        )

    previous = semantic.get("comparison_projection_diagnostics")
    diagnostics = dict(previous) if isinstance(previous, dict) else {}
    diagnostics.update({
        "operation": "compare",
        "raw_model_comparison_entity_count": (
            diagnostics.get("raw_model_comparison_entity_count")
            if diagnostics.get("raw_model_comparison_entity_count") is not None
            else _raw_model_comparison_count(semantic)
        ),
        "semantic_entity_count_before_projection": before_count,
        "explicit_corpus_entity_count": explicit_count,
        "compatible_recovery_entity_count": len(candidates),
        "final_comparison_entity_count": len(existing_entities),
        "requested_comparison_field_count": len(_comparison_fields(semantic)),
        "semantic_claim_count_before": semantic_claim_count_before,
        "semantic_claim_count_after": len(semantic.get("claims") or []),
        "recovery_applied": bool(diagnostics.get("recovery_applied") or recovered),
        "recovery_source": (
            "current_explicit_corpus_validation" if recovered
            else diagnostics.get("recovery_source") or "semantic"
        ),
        "prepared_after_semantic_slot_contract": True,
    })
    semantic["comparison_projection_diagnostics"] = diagnostics
    return diagnostics


def _finalize_comparison_projection(
    plan: Any,
    frame: Any,
    semantic: dict[str, Any],
) -> bool:
    """Make the validated semantic matrix the final QueryPlan identity owner.

    Earlier plan-building code may legitimately create the claim objects, but
    singular stale-slot cleanup must not null or duplicate their identities.
    This runs only after the wrapped plan builder has fully returned.
    """
    if str(semantic.get("operation") or "") != "compare":
        return False
    if semantic.get("needs_clarification") or str(semantic.get("decision") or "") == "clarify":
        return False

    entities = [
        str(value).strip()
        for value in (semantic.get("comparison_entities") or [])[:6]
        if str(value or "").strip()
    ]
    fields = _comparison_fields(semantic)
    if len(entities) < 2 or not fields:
        return False

    question = str(getattr(plan, "original_question", "") or "")
    # Re-close the matrix after all nested semantic/slot wrappers. This also
    # repairs a duplicated side if a singular post-processor copied it twice.
    _complete_comparison_claim_matrix(
        semantic,
        entities=entities,
        question=question,
    )

    semantic_claims = [
        item for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
    ]
    desired: list[dict[str, Any]] = []
    for field_name in fields:
        for entity in entities:
            matched = next((
                item for item in semantic_claims
                if str(item.get("canonical_field") or "") == field_name
                and item.get("entity")
                and _same_entity(item.get("entity"), entity)
            ), None)
            if matched is not None:
                desired.append(matched)

    if len(desired) != len(fields) * len(entities):
        return False

    plan_claims = list(getattr(plan, "claims", None) or [])
    if len(plan_claims) < len(desired):
        return False

    unused_plan = set(range(len(plan_claims)))
    projected_claims = []
    for semantic_claim in desired:
        field_name = str(semantic_claim.get("canonical_field") or "")
        entity = str(semantic_claim.get("entity") or "").strip()
        candidates = [
            index for index in sorted(unused_plan)
            if str(getattr(plan_claims[index], "canonical_field", "") or "") == field_name
        ]
        exact = next((
            index for index in candidates
            if getattr(plan_claims[index], "entity", None)
            and _same_entity(getattr(plan_claims[index], "entity", None), entity)
        ), None)
        index = exact if exact is not None else (candidates[0] if candidates else None)
        if index is None:
            return False

        unused_plan.discard(index)
        claim = plan_claims[index]
        claim.entity = entity
        if hasattr(claim, "retrieval_query"):
            claim.retrieval_query = _append_subject(
                semantic_claim.get("refined_query")
                or getattr(claim, "retrieval_query", "")
                or semantic.get("standalone_query")
                or question,
                entity,
                limit=600,
            )
        if hasattr(claim, "resolution_source"):
            claim.resolution_source = "semantic_comparison_bridge"
        projected_claims.append(claim)

    # A comparison has no single program/faculty identity. Preserve unrelated
    # dimensions such as topic/scalars, but remove singular academic pollution.
    plan_entities = getattr(plan, "entities", None)
    if isinstance(plan_entities, dict):
        cleaned = dict(plan_entities)
        for key in _TEXTUAL_ENTITY_KEYS:
            cleaned.pop(key, None)
        plan.entities = cleaned

    filters = getattr(plan, "semantic_metadata_filters", None)
    if isinstance(filters, dict):
        cleaned_filters = dict(filters)
        cleaned_filters.pop("faculty", None)
        cleaned_filters.pop("program", None)
        plan.semantic_metadata_filters = cleaned_filters

    # Only matrix claims belong to a compare QueryPlan. The wrapped builder
    # supplies their concrete class/ids; the bridge only fixes final identity.
    plan.claims = projected_claims

    context_mode = str(semantic.get("context_mode") or "").strip()
    if context_mode in _REFERENCE_CONTEXTS:
        if hasattr(plan, "context_mode"):
            plan.context_mode = context_mode
        if hasattr(plan, "is_followup"):
            plan.is_followup = True
        if frame is not None and hasattr(frame, "context_mode"):
            frame.context_mode = context_mode
    if hasattr(plan, "is_compound"):
        plan.is_compound = len(projected_claims) > 1
    if hasattr(plan, "requires_clarification"):
        plan.requires_clarification = False

    diagnostics = semantic.get("comparison_projection_diagnostics")
    if isinstance(diagnostics, dict):
        diagnostics["final_projection_applied"] = True
        diagnostics["final_projection_source"] = "effective_semantic_matrix"
        diagnostics["final_plan_claim_entity_count"] = sum(
            1 for claim in projected_claims
            if str(getattr(claim, "entity", "") or "").strip()
        )
        unique_entities: list[str] = []
        for claim in projected_claims:
            value = str(getattr(claim, "entity", "") or "").strip()
            if value and not any(_same_entity(value, old) for old in unique_entities):
                unique_entities.append(value)
        diagnostics["final_plan_unique_entity_count"] = len(unique_entities)
    return True


def _project_subject(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    if str(semantic.get("operation") or "") == "compare":
        return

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


def _project_comparison(plan: Any, frame: Any, semantic: dict[str, Any]) -> bool:
    diagnostics = _prepare_comparison_semantic(plan, semantic)
    if diagnostics is None:
        return False
    diagnostics["plan_claim_count_before"] = len(getattr(plan, "claims", None) or [])
    return True


def _attach_comparison_summary(summary: Any, semantic: Any) -> Any:
    if not isinstance(summary, dict) or not isinstance(semantic, dict):
        return summary
    if str(semantic.get("operation") or "") != "compare":
        summary.pop("comparison_entities", None)
        summary.pop("comparison_state", None)
        return summary
    entities = [
        str(value).strip()
        for value in (semantic.get("comparison_entities") or [])[:6]
        if str(value or "").strip()
    ]
    if len(entities) < 2:
        return summary
    summary["comparison_entities"] = entities
    summary["comparison_state"] = {
        "entities": entities,
        "requested_fields": list(semantic.get("requested_fields") or []),
        "source": "semantic_comparison",
    }
    candidates = list(summary.get("entity_candidates") or [])
    for entity in entities:
        if entity not in candidates:
            candidates.append(entity)
    summary["entity_candidates"] = candidates
    return summary


def install_semantic_plan_bridge(chatbot_module: Any) -> None:
    """Install after semantic_slot_contract so comparison state wins last."""
    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is None:
        return
    if getattr(chatbot_class, "_semantic_plan_bridge_installed", False):
        return

    original_planner = getattr(chatbot_module, "run_semantic_planner", None)
    if callable(original_planner):
        @wraps(original_planner)
        def planner_wrapped(*args, **kwargs):
            semantic = original_planner(*args, **kwargs)
            if isinstance(semantic, dict):
                _prepare_comparison_semantic(
                    SimpleNamespace(
                        original_question=str(kwargs.get("question") or "")
                    ),
                    semantic,
                )
            return semantic
        chatbot_module.run_semantic_planner = planner_wrapped

    original_summary = getattr(chatbot_module, "semantic_planning_summary", None)
    if callable(original_summary):
        @wraps(original_summary)
        def summary_wrapped(semantic):
            return _attach_comparison_summary(original_summary(semantic), semantic)
        chatbot_module.semantic_planning_summary = summary_wrapped

    original = getattr(chatbot_class, "_apply_semantic_plan", None)
    if not callable(original):
        return

    @wraps(original)
    def wrapped(plan, frame, semantic, *, min_confidence=0.82):
        diagnostics = None
        if isinstance(semantic, dict):
            diagnostics = _prepare_comparison_semantic(plan, semantic)
            if diagnostics is not None:
                diagnostics["plan_claim_count_before"] = len(
                    getattr(plan, "claims", None) or []
                )

        applied = original(
            plan,
            frame,
            semantic,
            min_confidence=min_confidence,
        )

        if diagnostics is not None:
            diagnostics["plan_claim_count_after_original"] = len(
                getattr(plan, "claims", None) or []
            )
            _finalize_comparison_projection(plan, frame, semantic)
            diagnostics["plan_claim_count_after"] = len(
                getattr(plan, "claims", None) or []
            )
        elif isinstance(semantic, dict):
            _project_subject(plan, frame, semantic)
        return applied

    chatbot_class._apply_semantic_plan = staticmethod(wrapped)
    chatbot_class._semantic_plan_bridge_installed = True


__all__ = [
    "install_semantic_plan_bridge",
    "_explicit_comparison_entities",
    "_prepare_comparison_semantic",
    "_finalize_comparison_projection",
    "_project_comparison",
    "_project_subject",
    "_attach_comparison_summary",
]
