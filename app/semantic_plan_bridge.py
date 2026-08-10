"""Bridge validated semantic subjects into the live deterministic QueryPlan.

``semantic_contract`` validates/canonicalizes the language model's subject.
The legacy ``_apply_semantic_plan`` still re-grounds model entities against the
literal current query and therefore can discard a valid canonical alias or keep
a stale deterministic subject.  This bridge runs *after* that legacy merge and
only projects a subject that already passed the semantic contract.

It does not call an LLM, choose evidence, or invent a subject.  Its authority is
limited to replacing the plan's subject/reference and appending the validated
canonical subject to deterministic retrieval queries.  For an accepted semantic
comparison it also preserves every corpus-backed entity explicitly named in the
current user turn, so a multi-entity decision cannot collapse back to one
subject during projection.
"""

from __future__ import annotations

from copy import copy
from functools import wraps
from typing import Any

from app import name_vocabulary
from app.text_norm import normalize_arabic, tokenize


_TEXTUAL_ENTITY_KEYS = ("faculty", "program", "department", "person_role")
_TRUSTED_ACTIONS = {"current_canonical", "model", "history"}
_REFERENCE_CONTEXTS = {"followup", "correction", "assistant_reference"}
_NON_IDENTITY_FIELDS = {
    "scholarships", "scholarship_rate", "scholarship_retention",
}
_COMPARISON_ARTICLE_CLITICS = ("وال", "فال", "بال", "كال", "لل")
_COMPARISON_BARE_CLITICS = ("و", "ف", "ب", "ك", "ل")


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


def _comparison_head_forms(token: str) -> tuple[str, ...]:
    """The current token plus corpus-matchable forms after one Arabic clitic."""
    forms = [token]
    for clitic in _COMPARISON_ARTICLE_CLITICS:
        if token.startswith(clitic):
            rest = token[len(clitic):]
            if len(rest) >= 3:
                forms.extend((f"ال{rest}", rest))
            return tuple(dict.fromkeys(forms))
    for clitic in _COMPARISON_BARE_CLITICS:
        if token.startswith(clitic):
            rest = token[len(clitic):]
            if len(rest) >= 3:
                forms.append(rest)
            break
    if token.startswith("ال") and len(token) > 4:
        forms.append(token[2:])
    return tuple(dict.fromkeys(forms))


def _explicit_comparison_entities(question: str) -> list[str]:
    """All non-overlapping corpus names explicitly present in this user turn.

    This recognises identity only; it never decides that a question is a
    comparison.  The semantic model must already have selected
    ``operation=compare`` before a caller may use this list.  At each token
    position the longest corpus-backed name wins, preventing a short faculty or
    programme surface from shadowing a longer programme name that contains it.
    """
    vocabulary = name_vocabulary.installed()
    mapping = getattr(vocabulary, "canonical_by_surface", {}) or {}
    tokens = tokenize(question)
    if not tokens or not mapping:
        return []

    max_tokens = max(1, int(getattr(vocabulary, "_max_tokens", 1) or 1))
    found: list[str] = []
    seen_canonical: set[str] = set()
    start = 0
    while start < len(tokens) and len(found) < 6:
        matched: tuple[str, int] | None = None
        stop = min(len(tokens), start + max_tokens)
        for end in range(stop, start, -1):
            tail = tokens[start + 1:end]
            for head in _comparison_head_forms(tokens[start]):
                phrase = " ".join([head, *tail])
                canonical = mapping.get(phrase)
                if canonical:
                    matched = (canonical, end)
                    break
            if matched:
                break
        if not matched:
            start += 1
            continue

        canonical, end = matched
        if canonical not in seen_canonical:
            official = vocabulary.official_name(canonical) or canonical
            found.append(official)
            seen_canonical.add(canonical)
        start = end
    return found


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


def _comparison_fields(semantic: dict[str, Any], plan: Any) -> list[str]:
    fields = [
        str(value).strip()
        for value in (semantic.get("requested_fields") or [])
        if str(value).strip() and str(value).strip() != "general"
    ]
    if not fields:
        fields = [
            str(item.get("canonical_field") or "").strip()
            for item in (semantic.get("claims") or [])
            if isinstance(item, dict)
            and str(item.get("canonical_field") or "").strip()
            and str(item.get("canonical_field") or "").strip() != "general"
        ]
    if not fields:
        fields = [
            str(getattr(claim, "canonical_field", "") or "").strip()
            for claim in (getattr(plan, "claims", None) or [])
            if str(getattr(claim, "canonical_field", "") or "").strip()
            and str(getattr(claim, "canonical_field", "") or "").strip() != "general"
        ]
    return list(dict.fromkeys(fields))


def _expand_semantic_comparison_claims(
    semantic: dict[str, Any],
    *,
    entities: list[str],
    fields: list[str],
    question: str,
) -> None:
    existing = [
        item for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
    ]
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
            item["surface_text"] = str(
                item.get("surface_text") or question
            )[:500]
            item["answer_type"] = str(item.get("answer_type") or "text")[:60]
            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            item["confidence"] = max(confidence, 0.9)
            item["refined_query"] = _append_subject(
                item.get("refined_query") or semantic.get("standalone_query") or question,
                entity,
                limit=600,
            )
            expanded.append(item)
    if expanded:
        semantic["claims"] = expanded


def _expand_plan_comparison_claims(
    plan: Any,
    *,
    entities: list[str],
    fields: list[str],
) -> None:
    existing = list(getattr(plan, "claims", None) or [])
    comparison_fields = set(fields)
    unrelated = [
        claim for claim in existing
        if str(getattr(claim, "canonical_field", "") or "") not in comparison_fields
    ]
    expanded = []
    next_id = 1
    for field_name in fields:
        templates = [
            claim for claim in existing
            if str(getattr(claim, "canonical_field", "") or "") == field_name
        ]
        if not templates:
            continue
        for index, entity in enumerate(entities):
            template = next((
                claim for claim in templates
                if getattr(claim, "entity", None)
                and _same_entity(getattr(claim, "entity", None), entity)
            ), None)
            if template is None:
                template = templates[min(index, len(templates) - 1)]
            claim = copy(template)
            if hasattr(claim, "claim_id"):
                claim.claim_id = f"claim_{next_id}"
            next_id += 1
            claim.entity = entity
            if hasattr(claim, "retrieval_query"):
                claim.retrieval_query = _append_subject(
                    getattr(claim, "retrieval_query", ""), entity, limit=600
                )
            if hasattr(claim, "resolution_source"):
                claim.resolution_source = "current_explicit_corpus_comparison"
            if hasattr(claim, "confidence"):
                try:
                    claim.confidence = max(float(claim.confidence or 0), 0.9)
                except (TypeError, ValueError):
                    claim.confidence = 0.9
            expanded.append(claim)
    if expanded:
        plan.claims = [*unrelated, *expanded]


def _project_comparison(plan: Any, frame: Any, semantic: dict[str, Any]) -> bool:
    """Preserve a semantic comparison without letting projection pick one side."""
    if str(semantic.get("operation") or "") != "compare":
        return False

    existing_entities = [
        str(value).strip()
        for value in (semantic.get("comparison_entities") or [])[:6]
        if str(value or "").strip()
    ]
    question = str(getattr(plan, "original_question", "") or "")
    explicit_entities = _explicit_comparison_entities(question)
    recovered = False

    # Recovery is deliberately narrow: semantic meaning already says compare,
    # and the current user turn itself must contain at least two names that the
    # loaded corpus recognises.  No history, keyword guess, or answer text can
    # manufacture a comparison side.
    if len(existing_entities) < 2 and len(explicit_entities) >= 2:
        existing_entities = explicit_entities[:6]
        semantic["comparison_entities"] = list(existing_entities)
        recovered = True

    raw_model_count = None
    model_reading = semantic.get("model_reading")
    if isinstance(model_reading, dict):
        value = model_reading.get("comparison_entity_count")
        if isinstance(value, int):
            raw_model_count = value

    claims_before = len(getattr(plan, "claims", None) or [])
    semantic_claims_before = len(semantic.get("claims") or [])
    fields = _comparison_fields(semantic, plan)

    if len(existing_entities) >= 2 and fields:
        _expand_semantic_comparison_claims(
            semantic,
            entities=existing_entities,
            fields=fields,
            question=question,
        )
        _expand_plan_comparison_claims(
            plan,
            entities=existing_entities,
            fields=fields,
        )

        # A multi-entity decision has no singular academic subject.  Keep
        # scalar state, but remove one-sided identity/filter residue that could
        # bias all claim searches back to the first programme/faculty.
        plan_entities = getattr(plan, "entities", None)
        if isinstance(plan_entities, dict):
            plan.entities = {
                key: value for key, value in plan_entities.items()
                if key not in _TEXTUAL_ENTITY_KEYS
            }
        semantic_entities = semantic.get("entities")
        if isinstance(semantic_entities, dict):
            semantic["entities"] = {
                key: value for key, value in semantic_entities.items()
                if key not in _TEXTUAL_ENTITY_KEYS
            }
        semantic_filters = semantic.get("metadata_filters")
        if isinstance(semantic_filters, dict):
            semantic["metadata_filters"] = {
                key: value for key, value in semantic_filters.items()
                if key not in {"faculty", "program"}
            }
        plan_filters = getattr(plan, "semantic_metadata_filters", None)
        if isinstance(plan_filters, dict):
            plan.semantic_metadata_filters = {
                key: value for key, value in plan_filters.items()
                if key not in {"faculty", "program"}
            }

    semantic["comparison_projection_diagnostics"] = {
        "operation": "compare",
        "raw_model_comparison_entity_count": raw_model_count,
        "semantic_entity_count_before_projection": len(
            [
                str(value).strip()
                for value in (semantic.get("comparison_entities") or [])[:6]
                if str(value or "").strip()
            ]
        ) if not recovered else len(existing_entities),
        "explicit_corpus_entity_count": len(explicit_entities),
        "final_comparison_entity_count": len(existing_entities),
        "requested_comparison_field_count": len(fields),
        "plan_claim_count_before": claims_before,
        "plan_claim_count_after": len(getattr(plan, "claims", None) or []),
        "semantic_claim_count_before": semantic_claims_before,
        "semantic_claim_count_after": len(semantic.get("claims") or []),
        "recovery_applied": recovered,
        "recovery_source": (
            "current_explicit_corpus_validation" if recovered else "semantic"
        ),
    }
    return True


def _project_subject(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    # Comparison is a coherent multi-entity semantic decision.  It must never
    # pass through the singular-subject bridge below, even if legacy state or
    # ``entities`` still contains one programme/faculty.
    if _project_comparison(plan, frame, semantic):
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


__all__ = [
    "install_semantic_plan_bridge",
    "_explicit_comparison_entities",
    "_project_comparison",
    "_project_subject",
]
