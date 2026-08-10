"""Calibrate only over-eager clarification around validated semantic state.

Semantic remains the language authority. This contract does two narrow things:
1) a semantic entity reference may bind to the latest validated user/semantic
   anchor without requiring the omitted entity to be re-named in this turn;
2) when Semantic resolves a broad registration request that the deterministic
   parser left partially open, expose the remaining canonical registration
   fields instead of turning that harmless residual into a blocking question.

A reference already resolved by the runtime contract as a concept or result set
is not an academic-entity reference and must not be reinterpreted here.

No global threshold is lowered, no phrase/regex intent list is added, assistant
prose is never state authority, and no extra LLM/retrieval/reranker call exists.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from app import config, name_vocabulary, retrieval
from app import semantic_rag as semantic_rag_mod
from app.text_norm import normalize_arabic


_ENTITY_KEYS = ("program", "faculty", "department", "person_role")
_REFERENCE_MODES = {"followup", "correction", "assistant_reference"}
_EXPANSION_FIELDS = ("requirements", "documents", "procedures", "link")
_FIELD_LABELS = {
    "requirements": "متطلبات القبول",
    "documents": "الوثائق المطلوبة",
    "procedures": "إجراءات التسجيل",
    "link": "الرابط الرسمي",
}
_FIELD_DOMAINS = {
    "requirements": "admissions",
    "documents": "documents",
    "procedures": "procedures",
    "link": "contacts",
}


def _confidence(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value))


def _threshold() -> float:
    try:
        return float(config.SEMANTIC_PLANNER_MIN_CONFIDENCE)
    except (AttributeError, TypeError, ValueError):
        return 0.82


def _same_entity(left: Any, right: Any) -> bool:
    left = str(left or "").strip()
    right = str(right or "").strip()
    if not left or not right:
        return False
    vocabulary = name_vocabulary.installed()
    left_resolved = vocabulary.resolve(left)
    right_resolved = vocabulary.resolve(right)
    if left_resolved and right_resolved:
        return left_resolved == right_resolved
    return normalize_arabic(left) == normalize_arabic(right)


def _current_subject(semantic: dict, question: str) -> tuple[str | None, str | None]:
    entities = semantic.get("entities") or {}
    if not isinstance(entities, dict):
        return None, None
    for key in _ENTITY_KEYS:
        value = str(entities.get(key) or "").strip()
        if value and semantic_rag_mod.semantic_entity_is_grounded(value, [question]):
            return key, value
    return None, None


def _anchor_key(state: dict, anchor: str) -> str:
    kind = str(state.get("kind") or "").strip()
    if kind in _ENTITY_KEYS:
        return kind
    return "faculty" if "كليه" in normalize_arabic(anchor) else "program"


def _runtime_reference_resolution(semantic: dict) -> dict[str, Any]:
    runtime = semantic.get("semantic_runtime_contract")
    if not isinstance(runtime, dict):
        return {}
    reference = runtime.get("reference_resolution")
    return dict(reference) if isinstance(reference, dict) else {}


def _validated_reference(
    semantic: dict,
    *,
    question: str,
    recent_dialogue: list[dict],
) -> dict | None:
    """Resolve semantic anaphora against exactly one validated prior anchor.

    This calibration only owns academic *entity* anaphora. A concept/result-set
    reference resolved by a later semantic authority is already closed meaning;
    falling back to an older academic anchor would change the user's referent.
    """
    reference_target = str(semantic.get("reference_target") or "").strip()
    if reference_target in {"concept", "result_set"}:
        return None

    runtime_reference = _runtime_reference_resolution(semantic)
    runtime_kind = str(runtime_reference.get("kind") or "").strip()
    runtime_source = str(runtime_reference.get("source") or "").strip()
    if (
        runtime_kind in {"concept", "result_set"}
        and runtime_source in {"validated_active_reference", "corpus_validation"}
    ):
        return None

    state = semantic_rag_mod._latest_reference_state(recent_dialogue)
    anchor = str(state.get("value") or "").strip()
    if not anchor or state.get("ambiguous"):
        return None

    current_key, current = _current_subject(semantic, question)
    if current and not _same_entity(current, anchor):
        return None

    dimensions = semantic.get("confidence_by_dimension") or {}
    context_conf = _confidence(dimensions.get("context", semantic.get("confidence")))
    reference_conf = _confidence(semantic.get("reference_confidence"))
    semantic_says_reference = bool(
        str(semantic.get("context_mode") or "") in _REFERENCE_MODES
        and max(context_conf, reference_conf) >= _threshold()
    )
    if not semantic_says_reference:
        return None

    requested = [str(value) for value in semantic.get("requested_fields") or [] if str(value)]
    claims = [item for item in semantic.get("claims") or [] if isinstance(item, dict)]
    if not requested and not claims:
        return None

    unresolved = [str(value).strip() for value in semantic.get("unresolved_clauses") or [] if str(value).strip()]
    question_norm = normalize_arabic(question)
    only_whole_turn = bool(unresolved) and all(
        normalize_arabic(value) == question_norm for value in unresolved
    )
    return {
        "anchor": anchor,
        "anchor_key": current_key or _anchor_key(state, anchor),
        "clear_clarification": not unresolved or only_whole_turn,
        "drop_whole_turn": only_whole_turn,
        "state_source": state.get("source") or "validated_user_semantic_state",
    }


def _latest_request_scope(recent_dialogue: list[dict]) -> dict:
    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        summary = item.get("planning_summary") or {}
        scope = summary.get("request_scope") if isinstance(summary, dict) else None
        return dict(scope) if isinstance(scope, dict) else {}
    return {}


def _registration_scope(
    semantic: dict,
    *,
    deterministic_plan: dict,
    recent_dialogue: list[dict],
    reference: dict | None,
    question: str,
) -> dict | None:
    """Infer broad scope from planner/state structure, never surface phrases."""
    fields = list(dict.fromkeys(
        str(value) for value in semantic.get("requested_fields") or [] if str(value)
    ))
    concrete = [value for value in fields if value != "general"]
    domains = {str(value) for value in semantic.get("domains") or []}
    prior_scope = _latest_request_scope(recent_dialogue)
    subject_key, subject = _current_subject(semantic, question)
    if not subject and reference:
        subject = reference["anchor"]
        subject_key = reference["anchor_key"]
    if not subject:
        return None

    mode = None
    source = None
    if (
        prior_scope.get("domain") == "registration_details"
        and reference
        and "general" in fields
        and str(semantic.get("operation") or "lookup") in {"lookup", "explain"}
    ):
        mode, source = "exhaustive", "validated_prior_scope"
    else:
        deterministic_open = bool(
            deterministic_plan.get("requires_clarification")
            or deterministic_plan.get("unresolved_clauses")
        )
        semantic_resolved = bool(
            semantic.get("decision") == "planned"
            and not semantic.get("needs_clarification")
            and not semantic.get("unresolved_clauses")
        )
        registration_shape = bool(
            "admissions" in domains and ("fees" in domains or "fee" in concrete)
        )
        if deterministic_open and semantic_resolved and registration_shape and len(concrete) >= 2:
            mode, source = "expanded", "semantic_resolved_residual"

    if not mode:
        return None
    return {
        "mode": mode,
        "domain": "registration_details",
        "source": source,
        "subject": subject,
        "subject_key": subject_key or "program",
    }


def _apply_scope(semantic: dict, scope: dict) -> dict:
    result = dict(semantic)
    fields = list(dict.fromkeys(
        str(value) for value in result.get("requested_fields") or []
        if str(value) and str(value) != "general"
    ))
    claims = [dict(item) for item in result.get("claims") or [] if isinstance(item, dict)]
    existing = {str(item.get("canonical_field") or "") for item in claims}
    subject = str(scope["subject"])
    confidence = max(
        _confidence((result.get("confidence_by_dimension") or {}).get("request")),
        _threshold(),
    )
    for field_name in _EXPANSION_FIELDS:
        if field_name not in fields:
            fields.append(field_name)
        if field_name not in existing:
            label = _FIELD_LABELS[field_name]
            claims.append({
                "surface_text": label,
                "canonical_field": field_name,
                "entity": subject,
                "answer_type": "url" if field_name == "link" else "text",
                "confidence": confidence,
                "refined_query": f"{label} {subject}",
            })
    domains = list(dict.fromkeys(str(value) for value in result.get("domains") or [] if str(value)))
    for field_name in _EXPANSION_FIELDS:
        domain = _FIELD_DOMAINS[field_name]
        if domain not in domains:
            domains.append(domain)
    result.update({
        "requested_fields": fields,
        "claims": claims,
        "domains": domains,
        "decision": "planned",
        "answer_mode": "rag",
        "needs_clarification": False,
        "unresolved_clauses": [],
        "request_scope": {
            "mode": scope["mode"],
            "domain": scope["domain"],
            "source": scope["source"],
        },
    })
    return result


def _calibrate(
    semantic: dict,
    *,
    question: str,
    deterministic_plan: dict,
    recent_dialogue: list[dict],
) -> dict:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return semantic
    result = dict(semantic)
    result["entities"] = dict(semantic.get("entities") or {})
    result["claims"] = [dict(item) for item in semantic.get("claims") or [] if isinstance(item, dict)]

    reference = _validated_reference(
        result, question=question, recent_dialogue=recent_dialogue
    )
    if reference:
        anchor, key = reference["anchor"], reference["anchor_key"]
        result["entities"][key] = anchor
        for claim in result["claims"]:
            if claim.get("canonical_field") not in {"scholarships", "scholarship_rate", "scholarship_retention"}:
                claim["entity"] = anchor
        result["context_mode"] = (
            result.get("context_mode")
            if result.get("context_mode") in {"correction", "assistant_reference"}
            else "followup"
        )
        dimensions = dict(result.get("confidence_by_dimension") or {})
        dimensions["context"] = max(_confidence(dimensions.get("context")), _threshold())
        dimensions["entity"] = max(_confidence(dimensions.get("entity")), _threshold())
        result["confidence_by_dimension"] = dimensions
        result["confidence"] = max(_confidence(result.get("confidence")), _threshold())
        if reference["clear_clarification"]:
            result["decision"] = "planned"
            result["answer_mode"] = "rag"
            result["needs_clarification"] = False
            if reference["drop_whole_turn"]:
                result["unresolved_clauses"] = []
        result["clarification_calibration"] = {
            "validated_reference_applied": True,
            "anchor_key": key,
            "state_source": reference["state_source"],
            "clarification_cleared": bool(reference["clear_clarification"]),
            "assistant_prose_used": False,
            "global_threshold_changed": False,
        }

    scope = _registration_scope(
        result,
        deterministic_plan=deterministic_plan,
        recent_dialogue=recent_dialogue,
        reference=reference,
        question=question,
    )
    if scope:
        result = _apply_scope(result, scope)
        calibration = dict(result.get("clarification_calibration") or {})
        calibration.update({
            "scope_expansion_applied": True,
            "request_scope_mode": scope["mode"],
            "request_scope_domain": scope["domain"],
            "assistant_prose_used": False,
            "global_threshold_changed": False,
        })
        result["clarification_calibration"] = calibration

    if result.get("clarification_calibration"):
        retrieval.record_trace({
            "scope": "clarification_calibration",
            "status": "applied",
            **result["clarification_calibration"],
        })
    return result


def install_semantic_clarification_calibration(chatbot_module: Any) -> None:
    if getattr(chatbot_module, "_semantic_clarification_calibration_installed", False):
        return

    original_planner = getattr(chatbot_module, "run_semantic_planner", None)
    if callable(original_planner):
        @wraps(original_planner)
        def planner_wrapped(*args, **kwargs):
            semantic = original_planner(*args, **kwargs)
            return _calibrate(
                semantic,
                question=str(kwargs.get("question") or ""),
                deterministic_plan=(kwargs.get("deterministic_plan") or {}),
                recent_dialogue=(kwargs.get("recent_dialogue") or []),
            )
        chatbot_module.run_semantic_planner = planner_wrapped

    original_summary = getattr(chatbot_module, "semantic_planning_summary", None)
    if callable(original_summary):
        @wraps(original_summary)
        def summary_wrapped(semantic):
            summary = dict(original_summary(semantic) or {})
            if isinstance(semantic.get("request_scope"), dict):
                summary["request_scope"] = dict(semantic["request_scope"])
            if isinstance(semantic.get("clarification_calibration"), dict):
                summary["clarification_calibration"] = dict(
                    semantic["clarification_calibration"]
                )
            return summary
        chatbot_module.semantic_planning_summary = summary_wrapped

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    original_apply = getattr(chatbot_class, "_apply_semantic_plan", None)
    if callable(original_apply):
        @wraps(original_apply)
        def apply_wrapped(plan, frame, semantic, *args, **kwargs):
            applied = original_apply(plan, frame, semantic, *args, **kwargs)
            calibration = semantic.get("clarification_calibration") or {}
            if not calibration.get("validated_reference_applied"):
                return applied
            key = str(calibration.get("anchor_key") or "")
            entities = semantic.get("entities") or {}
            anchor = str(entities.get(key) or "").strip() if isinstance(entities, dict) else ""
            if not anchor:
                return applied
            plan.context_mode = "followup"
            plan.is_followup = True
            plan.is_ambiguous = False
            frame.context_mode = "followup"
            frame.followup = True
            frame.ambiguous = False
            frame.reference = anchor
            frame.active_topic = anchor
            if calibration.get("clarification_cleared"):
                plan.requires_clarification = False
            if not isinstance(plan.entities, dict):
                plan.entities = {}
            plan.entities[key] = anchor
            for claim in plan.claims:
                if claim.canonical_field not in {"scholarships", "scholarship_rate", "scholarship_retention"}:
                    claim.entity = anchor
            return applied
        chatbot_class._apply_semantic_plan = staticmethod(apply_wrapped)

    chatbot_module._semantic_clarification_calibration_installed = True


__all__ = ["install_semantic_clarification_calibration"]
