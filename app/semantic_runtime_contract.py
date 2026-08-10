"""Runtime result-set, semantic-ambiguity, and routing contracts.

This module runs after semantic reconciliation. It does not reinterpret the
user's language and it introduces no additional LLM calls. Its job is to make
the already-selected semantic decision executable:

* filtered programme eligibility uses the complete structured AdmissionCatalog;
* generic concept follow-ups (for example «وغيرها؟» after IUG advantages)
  preserve a concept reference without inventing an academic entity;
* unresolved semantic ambiguity remains a planning state while the Answer LLM
  phrases the final clarification;
* evidence coverage is diagnostic/advisory and never blocks that Answer LLM;
  and
* a high-confidence independent outside-university turn is not forced back into
  IUG RAG merely because older dialogue was about the university.
"""

from __future__ import annotations

from functools import wraps
import hashlib
import json
import re
import time
from typing import Any

from app import name_vocabulary, retrieval
from app.admissions import (
    ELIGIBILITY_EVALUATOR_VERSION,
    EligibilityResultSet,
    evaluate_eligible_programs,
)
from app.semantic_rag import question_claims_this_university
from app.semantic_slot_contract import _record_semantic_override
from app.text_norm import normalize_arabic, tokenize


_FILTERED_HEADER = "[مجموعة أهلية مهيكلة|eligible_programs]"
_LEGACY_FILTERED_HEADER = "[مجموعة قبول مهيكلة كاملة|eligible_programs]"
_EXISTING_COMPLETE_HEADER = "[مجموعة مهيكلة كاملة|programs]"
_STRUCTURED_RESULT_SET_OPERATIONS = {"count", "list", "exhaustiveness"}
_STRUCTURED_ANSWER_MARKER = "[عقد جواب مهيكل سلطوي|result_set]"
_FACT_SENSITIVE_FIELDS = {
    "admission_cutoff", "branch", "requirements", "documents", "fee",
    "procedures", "date", "link", "contact",
}
_ACADEMIC_FACT_FIELDS = _FACT_SENSITIVE_FIELDS | {
    "programs", "faculties", "scholarships", "people", "privacy",
}
_UNIVERSITY_FACTUAL_DOMAINS = {
    "fees", "admissions", "programs", "scholarships", "procedures",
    "documents", "contacts", "people", "deadlines", "account_access",
    "faculties", "privacy",
}
_GENERAL_ONLY_DOMAINS = {"general"}
_SHORT_AMBIGUOUS_MAX_TOKENS = 4
_FACT_FIELD_BY_DOMAIN = {
    "fees": "fee",
    "admissions": "admission_cutoff",
    "programs": "programs",
    "scholarships": "scholarships",
    "procedures": "procedures",
    "documents": "documents",
    "contacts": "contact",
    "people": "people",
    "deadlines": "date",
    "account_access": "account_access",
    "faculties": "faculties",
    "privacy": "privacy",
}
_PROGRAM_MARKERS = {
    "تخصص", "تخصصات", "برنامج", "برامج", "كلية", "كليه", "قسم", "اقبل",
    "انقبل", "بتقبلني", "تقبلني", "بيناسبني",
}
_ADVANTAGE_MARKERS = {
    "مميزات", "مميزه", "مميزة", "ميزة", "مزايا", "ليش اختار", "ليش اسجل",
}
_CONTINUE_MARKERS = {
    "غيرها", "غيرهم", "غيره", "اخرى", "أخرى", "كمان", "زيادة", "زياده",
}
_DEGREE_ALIASES = {
    "bachelor": {"بكالوريوس", "بكلوريوس", "bachelor"},
    "masters": {"ماجستير", "دراسات عليا", "masters", "master"},
    "phd": {"دكتوراه", "phd", "doctorate"},
    "diploma": {"دبلوم", "diploma"},
}
_DIGIT_TRANS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


def _norm(value: Any) -> str:
    return normalize_arabic(str(value or "")).strip()


def _bounded(value: Any, limit: int = 1200) -> str:
    return str(value or "").strip()[:limit]


def _runtime(semantic: dict[str, Any]) -> dict[str, Any]:
    value = semantic.get("semantic_runtime_contract")
    if not isinstance(value, dict):
        value = {}
        semantic["semantic_runtime_contract"] = value
    return value


def _query_plan(prepared: Any) -> dict[str, Any]:
    if not isinstance(prepared, dict):
        return {}
    metadata = prepared.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        return {}
    plan = metadata.get("query_plan")
    return dict(plan) if isinstance(plan, dict) else {}


def _evidence_contract(prepared: Any) -> dict[str, Any]:
    if not isinstance(prepared, dict):
        return {}
    metadata = prepared.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        return {}
    contract = metadata.get("evidence_map") or metadata.get("evidence_contract")
    return dict(contract) if isinstance(contract, dict) else {}


def _concept_from_question(question: str) -> str | None:
    text = _norm(question)
    if any(_norm(marker) in text for marker in _ADVANTAGE_MARKERS):
        return "advantages"
    return None


def _is_advantage_reference(question: str) -> bool:
    text = _norm(question)
    tokens = set(tokenize(text))
    tokens.update(
        token[1:] for token in tuple(tokens)
        if token.startswith("و") and len(token) > 3
    )
    if tokens & {_norm(value) for value in _PROGRAM_MARKERS}:
        return False
    if "مميزات" in text or "مزايا" in text or "مميزاتها" in text:
        return True
    return bool(tokens & {_norm(value) for value in _CONTINUE_MARKERS})


def _active_concept_from_summary(summary: Any) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        return None
    value = summary.get("active_concept")
    if not isinstance(value, dict):
        return None
    if value.get("concept") != "advantages":
        return None
    return dict(value)


def _latest_active_concept(recent_dialogue: Any) -> dict[str, Any] | None:
    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        found = _active_concept_from_summary(item.get("planning_summary") or {})
        if found:
            return found
        text = _norm(item.get("text"))
        if text:
            # An active concept is turn-local state, not a global session tag.
            # Any intervening substantive user turn is a topic barrier.
            break
    return None


def _stabilize_scope(semantic: dict[str, Any], question: str) -> None:
    if not question_claims_this_university(question):
        return
    old_scope = str(semantic.get("scope") or "")
    old_mode = str(semantic.get("answer_mode") or "")
    if old_scope == "university" and old_mode != "direct":
        return
    _record_semantic_override(
        semantic,
        field="scope",
        before=old_scope or None,
        after="university",
        source="corpus_validation",
        reason="current_question_names_host_university",
        applied=True,
    )
    semantic["scope"] = "university"
    if old_mode == "direct":
        _record_semantic_override(
            semantic,
            field="answer_mode",
            before=old_mode,
            after="rag",
            source="corpus_validation",
            reason="host_university_facts_require_indexed_route",
            applied=True,
        )
        semantic["answer_mode"] = "rag"
        semantic["direct_answer"] = None
        semantic["direct_answer_available"] = False
    _runtime(semantic)["scope_stabilization"] = {
        "from": old_scope or None,
        "to": "university",
        "reason": "current_question_claims_iug",
    }


def _apply_general_reference(
    semantic: dict[str, Any], *, question: str, recent_dialogue: Any
) -> None:
    current_concept = _concept_from_question(question)
    if current_concept and question_claims_this_university(question):
        _runtime(semantic)["active_concept"] = {
            "concept": "advantages",
            "subject": "الجامعة الإسلامية بغزة",
            "collection_semantics": "open_concept_set",
            "source": "current_turn",
        }
        return

    if not _is_advantage_reference(question):
        return
    current_fields = {
        str(value)
        for value in (semantic.get("requested_fields") or [])
        if str(value)
    }
    current_fields.update(
        str(item.get("canonical_field") or "")
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict) and str(item.get("canonical_field") or "")
    )
    if current_fields - {"general", "institution_type"}:
        # «في رسوم زيادة؟» has a current explicit field; «زيادة» must not
        # resurrect the older advantages concept and overwrite that field.
        return
    active = _latest_active_concept(recent_dialogue)
    if not active:
        return

    reference_projection = {
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": "list",
        "decision": "planned",
        "needs_clarification": False,
        "domains": ["general"],
        "requested_fields": ["general"],
    }
    for key, value in reference_projection.items():
        old_value = semantic.get(key)
        if old_value != value:
            _record_semantic_override(
                semantic,
                field=key,
                before=old_value,
                after=value,
                source="validated_active_reference",
                reason="resolved_general_concept_reference",
                applied=True,
            )
        semantic[key] = value
    semantic["entities"] = {}
    semantic["metadata_filters"] = {}
    query = "مميزات إضافية للجامعة الإسلامية بغزة غير المذكورة سابقًا"
    semantic["standalone_query"] = query
    semantic["claims"] = [{
        "surface_text": question,
        "canonical_field": "general",
        "entity": None,
        "answer_type": "list",
        "refined_query": query,
        "confidence": 1.0,
    }]
    runtime = _runtime(semantic)
    runtime["reference_resolution"] = {
        "kind": "concept",
        "concept": "advantages",
        "subject": active.get("subject") or "الجامعة الإسلامية بغزة",
        "source": "validated_active_reference",
        "origin": "history_active_concept",
    }
    runtime["active_concept"] = {
        **active,
        "source": "validated_active_reference",
        "origin": "history_active_concept",
    }


def _confidence_at_least(
    semantic: dict[str, Any], dimension: str, threshold: float = 0.82
) -> bool:
    values = semantic.get("confidence_by_dimension")
    raw = (
        values.get(dimension)
        if isinstance(values, dict) and dimension in values
        else semantic.get("confidence")
    )
    try:
        return float(raw or 0.0) >= threshold
    except (TypeError, ValueError):
        return False


def _plan_claim_fields(plan: Any) -> set[str]:
    if not isinstance(plan, dict):
        return set()
    return {
        str(item.get("canonical_field") or "")
        for item in (plan.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "")
    }


def _deterministic_domain_fact_fields(plan: Any) -> set[str]:
    if not isinstance(plan, dict):
        return set()
    domains = {
        str(value) for value in (plan.get("domains") or []) if str(value)
    }
    return {
        _FACT_FIELD_BY_DOMAIN[domain]
        for domain in domains & _UNIVERSITY_FACTUAL_DOMAINS
        if domain in _FACT_FIELD_BY_DOMAIN
    }


def _deterministic_fact_fields(plan: Any) -> set[str]:
    fields = _plan_claim_fields(plan)
    factual = fields & _ACADEMIC_FACT_FIELDS
    if factual:
        return factual
    return _deterministic_domain_fact_fields(plan)


def _history_dependency(
    semantic: dict[str, Any], deterministic_plan: Any
) -> bool:
    slot_contract = semantic.get("semantic_slot_contract")
    if isinstance(slot_contract, dict):
        dependencies = slot_contract.get("history_dependency")
        if isinstance(dependencies, dict) and any(
            bool(value) for value in dependencies.values()
        ):
            return True
        referenced = slot_contract.get("referenced_result_set")
        if isinstance(referenced, dict) and referenced.get("field") in {
            "programs", "faculties",
        }:
            return True
    semantic_mode = str(semantic.get("context_mode") or "independent")
    deterministic_mode = (
        str(deterministic_plan.get("context_mode") or "independent")
        if isinstance(deterministic_plan, dict) else "independent"
    )
    if semantic_mode != "independent" and _confidence_at_least(
        semantic, "context"
    ):
        subject = (
            str(slot_contract.get("subject") or "").strip()
            if isinstance(slot_contract, dict) else ""
        )
        role = (
            str(slot_contract.get("role_hint") or "").strip()
            if isinstance(slot_contract, dict) else ""
        )
        if subject and role in {"faculty", "program"}:
            if name_vocabulary.installed().resolve_as(subject, role):
                return True
        reference = _runtime(semantic).get("reference_resolution")
        if isinstance(reference, dict) and reference.get("source") in {
            "validated_active_reference", "corpus_validation",
        }:
            return True
    # A lexical/deterministic follow-up guess is only a fallback when Semantic
    # is weak or incomplete.  It cannot veto a coherent high-confidence
    # independent/general reading and thereby suppress a real ambiguity.
    semantic_weak = not _confidence_at_least(semantic, "context") or not (
        semantic.get("claims") or semantic.get("requested_fields")
    )
    return bool(semantic_weak and deterministic_mode != "independent")


def _has_current_academic_anchor(
    semantic: dict[str, Any], question: str
) -> bool:
    if question_claims_this_university(question):
        return True
    vocabulary = name_vocabulary.installed()
    if vocabulary.longest_name_in(question):
        return True
    entities = semantic.get("entities")
    return bool(
        isinstance(entities, dict)
        and any(
            str(entities.get(key) or "").strip()
            for key in ("faculty", "program", "department")
        )
    )


def _apply_cross_scope_ambiguity(
    semantic: dict[str, Any], *, question: str, deterministic_plan: Any
) -> bool:
    """Preserve a real sense disagreement instead of selecting either guess.

    This is intentionally structural: short, self-contained language with no
    current academic anchor, a high-confidence outside/general semantic
    reading, and a conflicting deterministic university-fact reading.  It does
    not name a particular phrase or choose among its possible meanings.
    """
    semantic_domains = {
        str(value) for value in (semantic.get("domains") or []) if str(value)
    }
    semantic_fields = {
        str(value)
        for value in (semantic.get("requested_fields") or [])
        if str(value) and str(value) != "general"
    }
    semantic_fields.update(
        str(item.get("canonical_field") or "")
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "")
        and str(item.get("canonical_field") or "") != "general"
    )
    semantic_general_reading = bool(
        not semantic_fields
        and (
            not semantic_domains
            or semantic_domains <= _GENERAL_ONLY_DOMAINS
        )
    )
    deterministic_claim_fields = _plan_claim_fields(deterministic_plan)
    deterministic_domain_fields = _deterministic_domain_fact_fields(
        deterministic_plan
    )
    deterministic_fields = _deterministic_fact_fields(deterministic_plan)
    tokens = [token for token in tokenize(question) if _norm(token)]
    current_anchor = _has_current_academic_anchor(semantic, question)
    history_dependency = _history_dependency(semantic, deterministic_plan)
    cross_scope_disagreement = bool(
        semantic.get("scope") == "outside_university"
        and semantic_general_reading
        and _confidence_at_least(semantic, "scope")
        and _confidence_at_least(semantic, "domain")
    )
    deterministic_domain_claim_disagreement = bool(
        semantic_general_reading
        and deterministic_domain_fields
        and not (
            deterministic_claim_fields & _ACADEMIC_FACT_FIELDS
        )
    )
    disagreement = bool(
        deterministic_fields
        and 0 < len(tokens) <= _SHORT_AMBIGUOUS_MAX_TOKENS
        and not current_anchor
        and not history_dependency
        and (
            cross_scope_disagreement
            or deterministic_domain_claim_disagreement
        )
    )
    if not disagreement:
        return False

    semantic_domains_before = sorted(semantic_domains)
    semantic_scope_before = str(semantic.get("scope") or "")
    ambiguity_reason = (
        "cross_scope_sense_disagreement"
        if cross_scope_disagreement
        else "deterministic_domain_claim_disagreement"
    )
    ambiguity_projection = {
        "decision": "clarify",
        "scope": "ambiguous",
        "answer_mode": "clarify",
        "context_mode": "ambiguous",
        "operation": "clarify",
        "domains": ["general"],
        "requested_fields": [],
        "needs_clarification": True,
    }
    for key, value in ambiguity_projection.items():
        old_value = semantic.get(key)
        if old_value != value:
            _record_semantic_override(
                semantic,
                field=key,
                before=old_value,
                after=value,
                source="corpus_validation",
                reason="cross_scope_sense_disagreement",
                applied=True,
            )
        semantic[key] = value
    semantic["direct_answer"] = None
    semantic["direct_answer_available"] = False
    semantic["entities"] = {}
    semantic["metadata_filters"] = {}
    semantic["claims"] = []
    semantic["standalone_query"] = question
    semantic["unresolved_clauses"] = list(dict.fromkeys([
        *(semantic.get("unresolved_clauses") or []),
        question,
    ]))
    slot_contract = semantic.get("semantic_slot_contract")
    if isinstance(slot_contract, dict):
        slot_contract.pop("active_result_set", None)
        slot_contract.pop("referenced_result_set", None)
    set_contract = semantic.get("semantic_set_contract")
    if isinstance(set_contract, dict):
        set_contract.pop("active_set", None)
    _runtime(semantic)["ambiguity_resolution"] = {
        "reason": ambiguity_reason,
        "deterministic_fact_fields": sorted(deterministic_fields),
        "deterministic_claim_fields": sorted(deterministic_claim_fields),
        "deterministic_domain_fields": sorted(deterministic_domain_fields),
        "semantic_scope": semantic_scope_before,
        "semantic_domains": semantic_domains_before,
        "short_surface": True,
        "current_academic_anchor": current_anchor,
        "history_dependency": history_dependency,
        "answer_generation_policy": "answer_llm_clarification",
    }
    return True


def reconcile_runtime_semantics(
    semantic: dict[str, Any], *, question: str, recent_dialogue: Any = None,
    deterministic_plan: Any = None,
) -> dict[str, Any]:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return semantic
    ambiguous = _apply_cross_scope_ambiguity(
        semantic, question=question, deterministic_plan=deterministic_plan
    )
    if not ambiguous:
        _stabilize_scope(semantic, question)
        _apply_general_reference(
            semantic, question=question, recent_dialogue=recent_dialogue or []
        )
    _runtime(semantic)["version"] = "semantic-runtime-contract-v2"
    return semantic


def _degree_matches(requested: str | None, actual: str) -> bool:
    if not requested:
        return True
    requested = str(requested).strip().lower()
    actual_norm = _norm(actual).lower()
    aliases = _DEGREE_ALIASES.get(requested, {requested})
    return any(_norm(alias).lower() in actual_norm for alias in aliases)


def _eligible_fact_rows(
    facts: Any,
    *,
    rate: float,
    branch: str | None,
    degree: str | None,
    allowed_collections: set[str] | None,
) -> list[dict[str, Any]]:
    """Compatibility view backed only by the shared eligibility evaluator."""
    result = evaluate_eligible_programs(
        tuple(facts or ()),
        rate=rate,
        branch=branch,
        degree=degree,
        allowed_collections=allowed_collections,
    )
    if result is None:
        return []
    rows = result.as_state()["members"]
    rows.sort(key=lambda row: (
        _norm(row["faculty"]),
        float(row["min_percentage"] or 0),
        _norm(row["program"]),
    ))
    return rows


def _plan_result_set_diagnostics(plan: Any) -> dict[str, Any]:
    value = getattr(plan, "result_set_diagnostics", None)
    if not isinstance(value, dict):
        value = {}
        if hasattr(plan, "result_set_diagnostics") or hasattr(plan, "__dict__"):
            plan.result_set_diagnostics = value
    return value


def _set_plan_verified_result_set(plan: Any, state: dict[str, Any]) -> None:
    if hasattr(plan, "verified_result_set") or hasattr(plan, "__dict__"):
        plan.verified_result_set = dict(state)
    referenced = getattr(plan, "referenced_result_set", None)
    diagnostics = _plan_result_set_diagnostics(plan)
    if not isinstance(referenced, dict) or not referenced:
        return
    operation = str(referenced.get("operation") or "")
    reused = state.get("source") == "validated_active_reference"
    recomputed = bool(
        not reused
        and (
            referenced.get("requires_recompute")
            or diagnostics.get("reference_binding_applied")
        )
    )
    diagnostics.update({
        "result_set_reused": reused,
        "result_set_recomputed": recomputed,
        "operation_on_result_set": (
            operation if operation in _STRUCTURED_RESULT_SET_OPERATIONS else None
        ),
        "runtime_result_set_validated": True,
        "runtime_result_set_source": state.get("source"),
        "runtime_result_set_rejected_reason": None,
    })


def _result_set_member_value(
    field: str, member: Any,
) -> tuple[str, str | None]:
    if isinstance(member, str):
        return member.strip(), None
    if not isinstance(member, dict):
        return "", None
    if field == "programs":
        return (
            str(member.get("program") or "").strip(),
            str(member.get("faculty") or "").strip() or None,
        )
    if field == "faculties":
        return str(member.get("faculty") or "").strip(), None
    return (
        str(member.get("name") or member.get("value") or "").strip(),
        str(member.get("context") or "").strip() or None,
    )


def _render_eligibility_result_set(state: dict[str, Any]) -> str:
    """Render structured state for the Answer LLM; never parse it for state."""
    filters = dict(state.get("filters") or {})
    members = list(state.get("members") or [])
    completeness = bool(state.get("completeness_verified"))
    unevaluated = list(state.get("unevaluated_programs") or [])
    indeterminate = list(state.get("indeterminate_programs") or [])
    rate = filters.get("rate")
    branch = filters.get("branch")
    degree = filters.get("degree_level")
    lines = [
        _FILTERED_HEADER,
        (
            f"المعدل: {float(rate):g}%"
            if rate not in (None, "") else "المعدل: غير محدد"
        ),
        f"الفرع: {branch or 'غير محدد'}",
        f"المرحلة: {degree or 'غير محدد'}",
        f"إصدار مقيّم الأهلية: {state.get('evaluator_version') or ELIGIBILITY_EVALUATOR_VERSION}",
        f"استراتيجية المجموعة: {state.get('strategy') or 'shared_admission_constraint_evaluator'}",
        (
            "اكتمال المجموعة: مكتملة ومتحقق منها؛ لا توجد نتائج مطابقة "
            "للقيود خارجها."
            if completeness
            else "اكتمال المجموعة: غير مكتملة؛ توجد برامج ذات قيود "
            "غير كافية للحكم، فلا تنفِ وجود نتائج أخرى."
        ),
        f"عدد البرامج المؤهلة المؤكدة: {len(members)}",
        f"عدد البرامج الفريدة: {len(members)}",
        "البرامج:",
    ]
    for member in members:
        branches = "، ".join(member.get("branches") or []) or "غير محدد"
        threshold = member.get("min_percentage")
        threshold_text = (
            f"{float(threshold):g}%" if threshold not in (None, "")
            else "غير مسجل"
        )
        year = (
            f" | السنة: {member['effective_year']}"
            if member.get("effective_year") else ""
        )
        lines.append(
            f"- {member.get('faculty') or ''} | {member.get('program') or ''} | "
            f"الحد الأدنى: {threshold_text} | الفروع: {branches}{year}"
        )
    if indeterminate:
        lines.append(
            "برامج غير محسومة بسبب نقص/تعارض قاعدة مهيكلة: "
            + "، ".join(str(value) for value in indeterminate)
        )
    if unevaluated:
        lines.append(
            "برامج في الكتالوج بلا قاعدة قبول مهيكلة كافية للتقييم: "
            + "، ".join(str(value) for value in unevaluated)
        )
    sources = sorted({
        str(source)
        for member in members
        for source in (member.get("sources") or [])
        if str(source)
    })
    if sources:
        lines.append("المصادر المهيكلة: " + "، ".join(sources))
    return "\n".join(lines)


def _render_validated_result_set(state: dict[str, Any]) -> str:
    """Render any state that implements the validated-result-set protocol."""
    if state.get("kind") == "eligible_programs":
        return _render_eligibility_result_set(state)
    field = str(state.get("field") or "items")
    members = list(state.get("members") or [])
    lines = [
        f"[مجموعة نتائج مهيكلة موثقة|{state.get('kind') or 'result_set'}]",
        f"الحقل: {field}",
        f"عدد العناصر الفريدة: {len(members)}",
        (
            "اكتمال المجموعة: مكتملة ومتحقق منها."
            if state.get("completeness_verified")
            else "اكتمال المجموعة: غير مكتملة أو غير متحقق منها."
        ),
        "العناصر:",
    ]
    for member in members:
        value, context = _result_set_member_value(field, member)
        if not value:
            continue
        lines.append(f"- {value}" + (f" | {context}" if context else ""))
    return "\n".join(lines)


def _filtered_eligible_program_set(
    bot: Any, plan: Any, allowed_collections: set[str] | None
) -> str | None:
    claim_fields = {
        str(getattr(claim, "canonical_field", "") or "")
        for claim in (getattr(plan, "claims", []) or [])
    }
    entities = getattr(plan, "entities", {}) or {}
    if not isinstance(entities, dict):
        return None
    domains = {
        str(value) for value in (getattr(plan, "domains", []) or [])
    }
    cutoff_program_discovery = bool(
        "admission_cutoff" in claim_fields
        and "programs" in domains
        and bool(getattr(plan, "is_list_question", False))
        and entities.get("rate") not in (None, "")
    )
    if "programs" not in claim_fields and not cutoff_program_discovery:
        return None
    referenced = getattr(plan, "referenced_result_set", None)
    if isinstance(referenced, dict) and referenced:
        reused = _verified_active_result_set_chunk(
            bot, plan, allowed_collections
        )
        if reused is not None:
            return reused
    diagnostics = _plan_result_set_diagnostics(plan)
    if (
        isinstance(referenced, dict) and referenced
        and referenced.get("kind") != "eligible_programs"
    ):
        diagnostics["runtime_result_set_rejected_reason"] = (
            "unsupported_bound_result_set_kind"
        )
        return None
    invalidated = set(
        diagnostics.get("result_set_invalidated_dimensions") or []
    )
    if isinstance(referenced, dict) and "transfer_scope" in invalidated:
        diagnostics["runtime_result_set_rejected_reason"] = (
            "unsupported_transfer_scope_recompute"
        )
        return None
    rate = entities.get("rate")
    branch = entities.get("branch")
    degree = entities.get("degree_level") or "bachelor"
    if rate in (None, ""):
        if isinstance(referenced, dict) and referenced:
            diagnostics["runtime_result_set_rejected_reason"] = (
                "missing_rate_for_eligibility_recompute"
            )
        return None
    try:
        rate_value = float(rate)
    except (TypeError, ValueError):
        diagnostics["runtime_result_set_rejected_reason"] = (
            "invalid_rate_for_eligibility_recompute"
        )
        return None

    store = getattr(bot, "_uploaded", None)
    if store is None:
        diagnostics["runtime_result_set_rejected_reason"] = (
            "structured_eligibility_store_unavailable"
        )
        return None
    evaluator = getattr(store, "evaluate_admission_discovery", None)
    if callable(evaluator):
        result = evaluator(
            rate=rate_value,
            branch=str(branch) if branch else None,
            degree=str(degree) if degree else None,
            question=str(getattr(plan, "original_question", "") or ""),
            allowed_collections=allowed_collections,
        )
    else:
        catalog = getattr(store, "_admissions", None)
        facts = tuple(getattr(catalog, "facts", ()) or ())
        result = evaluate_eligible_programs(
            facts,
            rate=rate_value,
            branch=str(branch) if branch else None,
            degree=str(degree) if degree else None,
            question=str(getattr(plan, "original_question", "") or ""),
            allowed_collections=allowed_collections,
        )
    if not isinstance(result, EligibilityResultSet):
        # An unavailable or unauthorized catalogue is not an empty result.
        diagnostics["runtime_result_set_rejected_reason"] = (
            "structured_eligibility_evaluator_unavailable"
        )
        return None
    state = result.as_state()
    state["index_version"] = str(getattr(bot, "index_version", "") or "")
    state["access_scope_hash"] = _access_scope_fingerprint(
        allowed_collections
    )
    _set_plan_verified_result_set(plan, state)

    retrieval.record_trace({
        "scope": "complete_set_retrieval",
        "strategy": state["strategy"],
        "source": state["source"],
        "evaluator_version": state.get("evaluator_version"),
        "field": "programs",
        "rate": rate_value,
        "branch": branch,
        "degree_level": degree,
        "unique_count": state["unique_count"],
        "evaluated_program_count": state["evaluated_program_count"],
        "unevaluated_program_count": state["unevaluated_program_count"],
        "indeterminate_program_count": state["indeterminate_program_count"],
        "set_completeness_verified": state["completeness_verified"],
    })
    return _render_eligibility_result_set(state)


def _execute_bound_result_set_operation(
    bot: Any, plan: Any, allowed_collections: set[str] | None,
) -> dict[str, Any] | None:
    """Execute a bound collection operation without ordinary retrieval.

    Binding is language-independent at this point: Semantic already selected
    the operation and the slot contract supplied the candidate state.  This
    dispatcher validates/reuses or recomputes that state.  An unavailable
    structured executor produces a safe clarification envelope; Top-K is never
    allowed to impersonate the missing collection.
    """
    referenced = getattr(plan, "referenced_result_set", None)
    if not isinstance(referenced, dict) or not referenced:
        return None
    operation = str(referenced.get("operation") or "")
    if operation not in _STRUCTURED_RESULT_SET_OPERATIONS:
        return None
    diagnostics = _plan_result_set_diagnostics(plan)
    diagnostics["operation_on_result_set"] = operation
    evidence = _verified_active_result_set_chunk(
        bot, plan, allowed_collections
    )
    kind = str(referenced.get("kind") or "")
    if evidence is None and kind == "eligible_programs":
        evidence = _filtered_eligible_program_set(
            bot, plan, allowed_collections
        )
    elif evidence is None and kind == "program_catalog":
        # The catalog enumerator is another implementation of the same state
        # protocol. Keeping recomputation behind a kind dispatcher makes set
        # operations reusable without duplicating membership algorithms here.
        from app.semantic_set_contract import _complete_program_set
        evidence = _complete_program_set(bot, plan, allowed_collections)
        recomputed = getattr(plan, "verified_result_set", None)
        if evidence is not None and isinstance(recomputed, dict):
            recomputed = dict(recomputed)
            recomputed["index_version"] = str(
                getattr(bot, "index_version", "") or ""
            )
            recomputed["access_scope_hash"] = _access_scope_fingerprint(
                allowed_collections
            )
            _set_plan_verified_result_set(plan, recomputed)
    if evidence is not None:
        return {
            "satisfied": True,
            "evidence": evidence,
            "source": "structured_result_set_llm",
            "operation": operation,
            "clarification_required": False,
        }

    reason = str(
        diagnostics.get("runtime_result_set_rejected_reason")
        or "structured_result_set_unavailable"
    )
    diagnostics.update({
        "runtime_result_set_validated": False,
        "runtime_result_set_rejected_reason": reason,
        "result_set_reused": False,
        "result_set_recomputed": False,
    })
    if hasattr(plan, "requires_clarification"):
        plan.requires_clarification = True
    if hasattr(plan, "is_ambiguous"):
        plan.is_ambiguous = True
    return {
        "satisfied": True,
        "evidence": (
            "[حالة مجموعة مهيكلة غير متاحة|result_set]\n"
            "تعذر التحقق من المجموعة المهيكلة المشار إليها في هذا الدور. "
            "لا تستخدم نتائج Top-K أو المقاطع المسترجعة لتخمين عددها أو "
            "أعضائها أو اكتمالها؛ اطلب من المستخدم إعادة إنشاء المجموعة "
            "بقيوده الحالية."
        ),
        "source": "structured_result_set_clarification_llm",
        "operation": operation,
        "clarification_required": True,
        "reason": reason,
    }


def _parse_filtered_set(chunks: Any) -> dict[str, Any] | None:
    """Legacy text fallback for state produced before structured transport."""
    for chunk in chunks or []:
        text = str(chunk)
        if not text.startswith((_FILTERED_HEADER, _LEGACY_FILTERED_HEADER)):
            continue
        rate = None
        branch = ""
        degree = ""
        declared = None
        strategy = "legacy_rendered_eligibility_parse"
        evaluator_version = "legacy-rendered-state"
        completeness_verified = text.startswith(_LEGACY_FILTERED_HEADER)
        rows = []
        in_programs = False
        for raw in text.splitlines()[1:]:
            line = raw.strip()
            if line.startswith("المعدل:"):
                value = line.split(":", 1)[1].strip().rstrip("%").translate(_DIGIT_TRANS)
                try:
                    rate = float(value)
                except ValueError:
                    rate = None
            elif line.startswith("الفرع:"):
                branch = line.split(":", 1)[1].strip()
            elif line.startswith("المرحلة:"):
                degree = line.split(":", 1)[1].strip()
            elif line.startswith("استراتيجية المجموعة:"):
                strategy = line.split(":", 1)[1].strip() or strategy
            elif line.startswith("إصدار مقيّم الأهلية:"):
                evaluator_version = (
                    line.split(":", 1)[1].strip() or evaluator_version
                )
            elif line.startswith("اكتمال المجموعة:"):
                completeness_verified = "مكتملة ومتحقق منها" in line
            elif line.startswith("عدد البرامج الفريدة:"):
                try:
                    declared = int(line.split(":", 1)[1].strip().translate(_DIGIT_TRANS))
                except ValueError:
                    declared = None
            elif line == "البرامج:":
                in_programs = True
            elif in_programs and line.startswith("- "):
                rows.append(line[2:].strip())
            elif in_programs and line.startswith("المصادر المهيكلة:"):
                break
        if declared is None:
            declared = len(rows)
        if declared != len(rows):
            return None
        members = []
        for row in rows:
            parts = [part.strip() for part in row.split(" | ", 2)]
            if len(parts) < 2 or not parts[1]:
                return None
            members.append({
                "faculty": parts[0],
                "program": parts[1],
            })
        return {
            "kind": "eligible_programs",
            "field": "programs",
            "rate": rate,
            "branch": "" if branch == "غير محدد" else branch,
            "degree": "" if degree == "غير محدد" else degree,
            "count": declared,
            "rows": rows,
            "members": members,
            "completeness_verified": completeness_verified,
            "strategy": strategy,
            "source": "legacy_rendered_state_fallback",
            "evaluator_version": evaluator_version,
        }
    return None


def _parse_existing_complete_set(chunks: Any) -> dict[str, Any] | None:
    for chunk in chunks or []:
        text = str(chunk)
        if not text.startswith(_EXISTING_COMPLETE_HEADER):
            continue
        declared = None
        rows = []
        in_programs = False
        for raw in text.splitlines()[1:]:
            line = raw.strip()
            if line.startswith("عدد البرامج الفريدة:"):
                try:
                    declared = int(line.split(":", 1)[1].strip().translate(_DIGIT_TRANS))
                except ValueError:
                    declared = None
            elif line == "البرامج:":
                in_programs = True
            elif in_programs and line.startswith("- "):
                rows.append(line[2:].strip())
            elif in_programs and line.startswith("المصادر المهيكلة:"):
                break
        if declared is not None and declared == len(rows):
            return {
                "kind": "programs",
                "field": "programs",
                "count": declared,
                "rows": rows,
                "members": [{"program": value} for value in rows],
                "completeness_verified": True,
                "strategy": "structured_metadata_enumeration",
            }
    return None


def _structured_result_set(prepared: Any) -> dict[str, Any] | None:
    if not isinstance(prepared, dict):
        return None
    value = prepared.get("verified_result_set")
    if not isinstance(value, dict):
        return None
    kind = str(value.get("kind") or "")
    field = str(value.get("field") or "")
    if not kind or not field:
        return None
    if kind == "eligible_programs":
        if value.get("evaluator_version") != ELIGIBILITY_EVALUATOR_VERSION:
            return None
        if value.get("state_authority") != "canonical_structured_evaluator":
            return None
    elif value.get("state_authority") != "validated_structured_result_set":
        return None
    members = value.get("members")
    count = value.get("unique_count", value.get("count"))
    if not isinstance(members, list) or not isinstance(count, int):
        return None
    if count != len(members) or any(
        not _result_set_member_value(field, member)[0]
        for member in members
    ):
        return None
    filters = dict(value.get("filters") or {})
    return {
        **value,
        "count": count,
        "unique_count": count,
        "members": [
            dict(member) if isinstance(member, dict) else str(member)
            for member in members
        ],
        "rate": filters.get("rate"),
        "branch": filters.get("branch") or "",
        "degree": filters.get("degree_level") or "",
        "completeness_verified": bool(value.get("completeness_verified")),
        "source": value.get("source") or "validated_structured_result_set",
        "evaluator_version": value.get("evaluator_version"),
    }


def _verified_set(prepared: Any) -> dict[str, Any] | None:
    if not isinstance(prepared, dict):
        return None
    structured = _structured_result_set(prepared)
    if structured is not None:
        return structured
    # ``chunks`` is the bounded Answer-LLM envelope and may legitimately cut
    # the tail from a long exact set.  Completeness validation must inspect the
    # unbounded de-duplicated evidence first; falling back to prompt chunks is
    # only for callers that do not provide a separate validation collection.
    for chunks in (
        prepared.get("validation_chunks") or [],
        prepared.get("chunks") or [],
    ):
        exact = _parse_filtered_set(chunks) or _parse_existing_complete_set(
            chunks
        )
        if exact:
            exact.setdefault("source", "legacy_rendered_state_fallback")
            return exact
    return None


def _structured_answer_contract(prepared: Any) -> dict[str, Any] | None:
    """Build an authoritative mechanical answer over structured state only."""
    if not isinstance(prepared, dict):
        return None
    existing = prepared.get("structured_answer")
    if isinstance(existing, dict) and existing.get("authoritative") is True:
        return existing
    exact = _structured_result_set(prepared)
    if not exact:
        return None
    plan = _query_plan(prepared)
    referenced = plan.get("referenced_result_set")
    if not isinstance(referenced, dict) or not referenced:
        return None
    operation = str(referenced.get("operation") or "")
    if operation not in _STRUCTURED_RESULT_SET_OPERATIONS:
        return None
    members = [
        dict(member) if isinstance(member, dict) else str(member)
        for member in exact.get("members") or []
    ]
    field = str(exact.get("field") or "programs")
    values = []
    member_records = []
    for member in members:
        value, context = _result_set_member_value(field, member)
        if not value:
            return None
        values.append(value)
        member_records.append({"value": value, "context": context})
    if len(values) != exact.get("count"):
        return None
    diagnostics = plan.get("result_set_diagnostics")
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    fingerprint_payload = {
        "kind": exact.get("kind"),
        "field": field,
        "filters": dict(exact.get("filters") or {}),
        "members": member_records,
        "index_version": exact.get("index_version"),
        "access_scope_hash": exact.get("access_scope_hash"),
    }
    contract = {
        "version": "structured-result-answer-v1",
        "source": (
            "recomputed_result_set"
            if diagnostics.get("result_set_recomputed")
            else "active_result_set"
        ),
        "operation": operation,
        "expected_answer_type": (
            "number" if operation == "count"
            else "list" if operation == "list" else "boolean"
        ),
        "authoritative": True,
        "result_set_kind": exact.get("kind"),
        "field": field,
        "unique_count": int(exact["count"]),
        "completeness_verified": bool(exact.get("completeness_verified")),
        "collection_semantics": referenced.get("collection_semantics"),
        "source_turn": referenced.get("source_turn"),
        "filters": dict(exact.get("filters") or {}),
        "values": values,
        "member_records": member_records,
        "indeterminate_count": int(
            exact.get("indeterminate_program_count") or 0
        ),
        "unevaluated_count": int(
            exact.get("unevaluated_program_count") or 0
        ),
        "result_set_sha256": hashlib.sha256(
            json.dumps(
                fingerprint_payload, ensure_ascii=False, sort_keys=True
            ).encode("utf-8")
        ).hexdigest(),
    }
    if operation == "count":
        contract["value"] = int(exact["count"])
    prepared["structured_answer"] = contract
    return contract


def _structured_answer_trace(
    contract: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(contract, dict):
        return None
    operation = str(contract.get("operation") or "")
    result = {
        "version": contract.get("version"),
        "source": contract.get("source"),
        "operation": operation,
        "expected_answer_type": contract.get("expected_answer_type"),
        "authoritative": bool(contract.get("authoritative")),
        "result_set_kind": contract.get("result_set_kind"),
        "field": contract.get("field"),
        "unique_count": contract.get("unique_count"),
        "completeness_verified": bool(
            contract.get("completeness_verified")
        ),
        "collection_semantics": contract.get("collection_semantics"),
        "result_set_source_turn": contract.get("source_turn"),
        "result_set_sha256": contract.get("result_set_sha256"),
        "values_count": len(contract.get("values") or []),
    }
    if operation == "count":
        result["value"] = contract.get("value")
    return result


def _structured_answer_instruction(contract: dict[str, Any]) -> str:
    operation = str(contract.get("operation") or "")
    payload = {
        "operation": operation,
        "expected_answer_type": contract.get("expected_answer_type"),
        "authoritative": True,
        "unique_count": contract.get("unique_count"),
        "completeness_verified": contract.get("completeness_verified"),
        "collection_semantics": contract.get("collection_semantics"),
    }
    if operation == "count":
        payload["value"] = contract.get("value")
    elif operation == "list":
        payload["values"] = list(contract.get("member_records") or [])
    else:
        payload["indeterminate_count"] = contract.get("indeterminate_count", 0)
        payload["unevaluated_count"] = contract.get("unevaluated_count", 0)
    return (
        f"{_STRUCTURED_ANSWER_MARKER}\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        + "\nهذا العقد ناتج من حالة مجموعة مهيكلة متحققة، وهو السلطة الوحيدة "
        "على جواب العملية الحالية. صغ قيمه بالعربية مباشرة، ولا تعِد اكتشاف "
        "المجموعة من المقاطع أو من نص إجابة سابقة، ولا تغيّر العدد أو الأعضاء "
        "أو حالة الاكتمال."
    )


def _attach_structured_answer_contract(
    prepared: Any,
) -> dict[str, Any] | None:
    contract = _structured_answer_contract(prepared)
    if not contract or not isinstance(prepared, dict):
        return None
    instruction = _structured_answer_instruction(contract)
    system = str(prepared.get("system") or "")
    if _STRUCTURED_ANSWER_MARKER not in system:
        prepared["system"] = system + "\n\n" + instruction
    metadata = prepared.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        prepared["retrieval_metadata"] = metadata
    metadata["structured_answer"] = _structured_answer_trace(contract)
    return contract


_STRUCTURED_UNKNOWN_MARKERS = tuple(
    _norm(value) for value in (
        "غير محدد", "غير مذكور", "غير معروف", "لا أعرف",
        "لا يمكن تحديد العدد", "لا تتوفر معلومات عن العدد",
    )
)
_STRUCTURED_COMPLETE_MARKERS = tuple(
    _norm(value) for value in (
        "لا توجد", "لا يوجد", "ما في", "المجموعة مكتملة",
        "هذه كل", "هؤلاء كل", "جميع البرامج", "فقط هذه",
    )
)
_STRUCTURED_INCOMPLETE_MARKERS = tuple(
    _norm(value) for value in (
        "لا يمكن التحقق", "غير مكتملة", "غير مكتمل",
        "غير متحقق", "غير محسوم", "لا يمكن نفي",
    )
)


def _structured_answer_mismatches(
    answer: str, contract: dict[str, Any],
) -> list[str]:
    operation = str(contract.get("operation") or "")
    normalized = _norm(answer).casefold()
    reasons = []
    if operation == "count":
        value = int(contract.get("value") or 0)
        numbers = {
            int(item) for item in re.findall(
                r"(?<!\d)\d+(?!\d)", str(answer).translate(_DIGIT_TRANS)
            )
        }
        # Be contradiction-based when the model verbalizes a number in words:
        # an absent digit is not itself proof of a bad answer.  Any explicit
        # numeric claim must still equal the authoritative value, and the
        # unknown markers below remain a deterministic mismatch.
        if numbers and value not in numbers:
            reasons.append("authoritative_count_changed")
        if any(marker in normalized for marker in _STRUCTURED_UNKNOWN_MARKERS):
            reasons.append("authoritative_count_reported_unknown")
    elif operation == "list":
        normalized_values = [
            _norm(value).casefold()
            for value in (contract.get("values") or [])
        ]
        missing = [
            value for value, normalized_value in zip(
                contract.get("values") or [], normalized_values
            )
            if normalized_value not in normalized
        ]
        if missing:
            reasons.append("authoritative_members_missing_or_replaced")
        bullet_items = [
            _norm(line.lstrip()[2:]).casefold()
            for line in str(answer).splitlines()
            if line.lstrip().startswith(("- ", "• "))
        ]
        if any(
            item and not any(value in item for value in normalized_values)
            for item in bullet_items
        ):
            reasons.append("non_authoritative_list_members_added")
        if any(marker in normalized for marker in _STRUCTURED_UNKNOWN_MARKERS):
            reasons.append("authoritative_members_reported_unknown")
    elif operation == "exhaustiveness":
        complete = bool(contract.get("completeness_verified"))
        if complete:
            if any(
                marker in normalized for marker in _STRUCTURED_UNKNOWN_MARKERS
            ):
                reasons.append("verified_completeness_reported_unknown")
            if any(
                marker in normalized
                for marker in _STRUCTURED_INCOMPLETE_MARKERS
            ):
                reasons.append("verified_completeness_contradicted")
        elif any(
            marker in normalized for marker in _STRUCTURED_COMPLETE_MARKERS
        ):
            reasons.append("unverified_completeness_overstated")
    return list(dict.fromkeys(reasons))


def _deterministic_structured_answer(contract: dict[str, Any]) -> str:
    operation = str(contract.get("operation") or "")
    count = int(contract.get("unique_count") or 0)
    field = str(contract.get("field") or "")
    label = "البرامج" if field == "programs" else "العناصر"
    if operation == "count":
        qualifier = (
            "" if contract.get("completeness_verified") else " المؤكدة"
        )
        return f"عدد {label}{qualifier} في المجموعة الموثقة هو {count}."
    if operation == "list":
        records = list(contract.get("member_records") or [])
        if not records:
            return f"لا توجد {label} في المجموعة الموثقة."
        lines = [f"{label} في المجموعة الموثقة ({count}):"]
        for record in records:
            value = str(record.get("value") or "").strip()
            context = str(record.get("context") or "").strip()
            lines.append(
                f"- {value}" + (f" — {context}" if context else "")
            )
        return "\n".join(lines)
    if contract.get("completeness_verified"):
        return (
            f"لا توجد {label} مطابقة إضافية خارج المجموعة الموثقة؛ "
            f"المجموعة مكتملة وتضم {count}."
        )
    return (
        f"لا يمكن التحقق من وجود {label} مطابقة أخرى أو نفيها لأن "
        "اكتمال المجموعة غير متحقق. تحتوي الحالة على "
        f"{count} مؤكدة، و{int(contract.get('indeterminate_count') or 0)} "
        "غير محسومة، و"
        f"{int(contract.get('unevaluated_count') or 0)} بلا قاعدة كافية."
    )


def _enforce_structured_answer_integrity(
    answer: str, contract: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    if not isinstance(contract, dict) or not contract.get("authoritative"):
        return answer, {
            "checked": False,
            "matched": None,
            "mismatch_reasons": [],
            "handling": "not_applicable",
        }
    mismatches = _structured_answer_mismatches(answer, contract)
    if not mismatches:
        return answer, {
            "checked": True,
            "matched": True,
            "operation": contract.get("operation"),
            "mismatch_reasons": [],
            "handling": "accepted_llm_verbalization",
        }
    return _deterministic_structured_answer(contract), {
        "checked": True,
        "matched": False,
        "operation": contract.get("operation"),
        "mismatch_reasons": mismatches,
        "handling": "deterministic_structured_answer_fallback",
    }


def _access_scope_value(
    allowed_collections: set[str] | None,
    *,
    private_context: bool = False,
    conversation_chain: bool = False,
    session_id: str = "",
) -> str:
    value = (
        "*" if allowed_collections is None
        else "\x00".join(sorted(str(item) for item in allowed_collections))
    )
    if private_context:
        value += "\x00private-session:" + str(session_id)
    if conversation_chain:
        value += "\x00conversation-chain:" + str(session_id)
    return value


def _access_scope_fingerprint(allowed_collections: set[str] | None) -> str:
    return hashlib.sha256(
        _access_scope_value(allowed_collections).encode("utf-8")
    ).hexdigest()


def _enrich_prepared_active_result_set(
    prepared: Any,
    *,
    index_version: str,
    allowed_collections: set[str] | None,
) -> dict[str, Any] | None:
    """Persist validated structured state without parsing rendered Arabic."""
    # Only a protocol-valid structured transport may become discourse state.
    # Rendered prompt text remains a diagnostics-only legacy fallback.
    exact = _structured_result_set(prepared)
    if not isinstance(exact, dict):
        return None
    members = exact.get("members")
    if not isinstance(members, list) or len(members) != exact.get("count"):
        return None
    summary = prepared.get("planning_summary")
    if not isinstance(summary, dict):
        summary = {}
    active = summary.get("active_result_set")
    existing = dict(active) if isinstance(active, dict) else {}
    filters = dict(exact.get("filters") or {})
    completeness_verified = bool(exact.get("completeness_verified"))
    plan_metadata = _query_plan(prepared)
    referenced = plan_metadata.get("referenced_result_set")
    source_turn = (
        referenced.get("source_turn")
        if isinstance(referenced, dict) else None
    )
    active = {
        **existing,
        **exact,
        "filters": filters,
        "members": [
            dict(member) if isinstance(member, dict) else str(member)
            for member in members
        ],
        "unique_count": int(exact["count"]),
        "completeness_verified": completeness_verified,
        "strategy": exact.get("strategy"),
        "collection_semantics": exact.get("collection_semantics") or (
            (
                "filtered_complete_set"
                if completeness_verified else "filtered_partial_set"
            )
            if exact.get("kind") == "eligible_programs"
            else "complete_set" if completeness_verified else "partial_set"
        ),
        "source": exact.get("source") or "validated_structured_result_set",
        "index_version": str(index_version or ""),
        "access_scope_hash": _access_scope_fingerprint(allowed_collections),
    }
    active.pop("count", None)
    if source_turn:
        active["source_turn"] = source_turn
    for key in ("invalidated_by_current_constraints", "requires_recompute"):
        active.pop(key, None)
    summary["active_result_set"] = active
    prepared["planning_summary"] = summary
    return active


def _same_result_set_filters(
    stored: dict[str, Any], current: dict[str, Any]
) -> bool:
    for key, stored_value in stored.items():
        if stored_value in (None, ""):
            continue
        current_value = current.get(key)
        if current_value in (None, ""):
            return False
        if key == "rate":
            try:
                if float(stored_value) != float(current_value):
                    return False
            except (TypeError, ValueError):
                return False
        elif key == "degree_level":
            if not _degree_matches(str(stored_value), str(current_value)):
                return False
        elif normalize_arabic(str(stored_value)) != normalize_arabic(
            str(current_value)
        ):
            return False
    return True


def _verified_active_result_set_chunk(
    bot: Any,
    plan: Any,
    allowed_collections: set[str] | None,
) -> str | None:
    active = getattr(plan, "referenced_result_set", None)
    diagnostics = _plan_result_set_diagnostics(plan)

    def reject(reason: str, *dimensions: str) -> None:
        diagnostics.update({
            "runtime_result_set_validated": False,
            "runtime_result_set_rejected_reason": reason,
            "result_set_reused": False,
        })
        if dimensions:
            existing = list(
                diagnostics.get("result_set_invalidated_dimensions") or []
            )
            diagnostics["result_set_invalidated_dimensions"] = list(
                dict.fromkeys([*existing, *dimensions])
            )

    if not isinstance(active, dict):
        reject("missing_bound_result_set")
        return None
    if active.get("requires_recompute"):
        reject("constraint_recompute_required")
        return None
    kind = str(active.get("kind") or "")
    field = str(active.get("field") or "")
    if not kind or not field:
        reject("missing_result_set_identity")
        return None
    if kind == "eligible_programs":
        if active.get("evaluator_version") != ELIGIBILITY_EVALUATOR_VERSION:
            reject("noncanonical_eligibility_evaluator")
            return None
        expected_authority = "canonical_structured_evaluator"
    else:
        expected_authority = "validated_structured_result_set"
    if active.get("state_authority") != expected_authority:
        reject("noncanonical_result_set_authority")
        return None
    current_version = str(getattr(bot, "index_version", "") or "")
    if not current_version or active.get("index_version") != current_version:
        reject("index_version_changed", "index_version")
        return None
    if active.get("access_scope_hash") != _access_scope_fingerprint(
        allowed_collections
    ):
        reject("access_scope_changed", "access_scope")
        return None
    entities = getattr(plan, "entities", {}) or {}
    if not isinstance(entities, dict) or not _same_result_set_filters(
        dict(active.get("filters") or {}), entities
    ):
        reject("result_set_filter_mismatch", "filters")
        return None
    members = active.get("members")
    count = active.get("unique_count")
    if not isinstance(members, list) or not isinstance(count, int):
        reject("missing_result_set_members_or_count")
        return None
    if count != len(members):
        reject("result_set_count_member_mismatch")
        return None
    if not isinstance(active.get("completeness_verified"), bool):
        reject("missing_result_set_completeness")
        return None
    for member in members:
        if not _result_set_member_value(field, member)[0]:
            reject("invalid_result_set_member")
            return None
    filters = dict(active.get("filters") or {})
    rate = filters.get("rate")
    branch = filters.get("branch")
    degree = filters.get("degree_level")
    completeness_verified = bool(active.get("completeness_verified"))
    state = {
        **active,
        "filters": filters,
        "members": [
            dict(member) if isinstance(member, dict) else str(member)
            for member in members
        ],
        "unique_count": count,
        "count": count,
        "completeness_verified": completeness_verified,
        "strategy": (
            "shared_eligibility_evaluator_active_set_reuse"
            if kind == "eligible_programs"
            else f"{active.get('strategy') or kind}_active_set_reuse"
        ),
        "source": "validated_active_reference",
    }
    _set_plan_verified_result_set(plan, state)
    retrieval.record_trace({
        "scope": "complete_set_retrieval",
        "strategy": state["strategy"],
        "source": state["source"],
        "evaluator_version": state.get("evaluator_version"),
        "kind": kind,
        "field": field,
        "rate": rate,
        "branch": branch,
        "degree_level": degree,
        "unique_count": count,
        "set_completeness_verified": completeness_verified,
        "reused_verified_set": True,
    })
    return _render_validated_result_set(state)


def _object_claim_fields(plan: Any) -> set[str]:
    return {
        str(getattr(claim, "canonical_field", "") or "")
        for claim in (getattr(plan, "claims", []) or [])
        if str(getattr(claim, "canonical_field", "") or "")
    }


def _fact_fields(plan: dict[str, Any]) -> set[str]:
    fields = {
        str(item.get("canonical_field") or "")
        for item in (plan.get("claims") or [])
        if isinstance(item, dict)
    }
    factual = fields & _FACT_SENSITIVE_FIELDS
    expected = str(plan.get("expected_answer_type") or "")
    if fields & {"programs", "faculties"} and (
        expected in {"list", "number", "count", "eligibility_or_list"}
        or bool(plan.get("is_list_question"))
    ):
        factual.update(fields & {"programs", "faculties"})
    entities = plan.get("entities") or {}
    if isinstance(entities, dict) and entities.get("rate") not in (None, ""):
        if "programs" in fields:
            factual.add("programs")
    return factual


def _resolved_fact_fields(
    contract: dict[str, Any], requested: set[str]
) -> set[str]:
    resolved = {
        str(value) for value in (contract.get("resolved_fields") or [])
        if str(value) in requested
    }
    claim_coverage = contract.get("claim_coverage")
    if not isinstance(claim_coverage, dict):
        return resolved
    by_field: dict[str, list[bool]] = {}
    for value in claim_coverage.values():
        if not isinstance(value, dict):
            continue
        field = str(value.get("canonical_field") or "")
        if field in requested:
            by_field.setdefault(field, []).append(bool(value.get("resolved")))
    resolved.update(
        field for field, values in by_field.items()
        if values and all(values)
    )
    resolved.difference_update(
        field for field, values in by_field.items()
        if values and not all(values)
    )
    return resolved


def _evidence_advisory(prepared: Any) -> dict[str, Any]:
    """Summarize evidence without authorizing or blocking answer generation."""
    plan = _query_plan(prepared)
    contract = _evidence_contract(prepared)
    requested = _fact_fields(plan)
    exact = _verified_set(prepared)
    set_verified = bool(
        exact
        and exact.get("field") in {"programs", "faculties"}
        and exact.get("completeness_verified", True)
    )
    covered_by_set = (
        {str(exact.get("field"))} if set_verified else set()
    )
    resolved = _resolved_fact_fields(contract, requested) | (
        requested & covered_by_set
    )
    required_set_fields = requested & {"programs", "faculties"}
    resolved.difference_update(required_set_fields - covered_by_set)
    missing = requested - resolved
    contradictory = bool(
        contract.get("contradictions") or contract.get("unresolved_clauses")
    )
    coverage_complete = bool(requested) and not missing and not contradictory
    return {
        "evidence_gate_mode": "advisory",
        "answer_generation_allowed": True,
        "requested_fact_fields": sorted(requested),
        "resolved_fact_fields": sorted(resolved),
        "missing_fact_fields": sorted(missing),
        "coverage_complete": coverage_complete,
        "evidence_map_sufficient": bool(contract.get("sufficient", False)),
        "set_completeness_verified": set_verified,
        "contradictions_present": contradictory,
    }


def _attach_evidence_advisory(prepared: Any) -> dict[str, Any]:
    advisory = _evidence_advisory(prepared)
    if not isinstance(prepared, dict):
        return advisory
    metadata = prepared.get("retrieval_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        prepared["retrieval_metadata"] = metadata
    metadata["evidence_gate_mode"] = "advisory"
    metadata["answer_generation_allowed"] = True
    metadata["evidence_advisory"] = dict(advisory)
    return advisory


def _prepare_set_completeness(prepared: Any) -> dict[str, Any] | None:
    exact = _verified_set(prepared)
    if not exact:
        return None
    return {
        "required": True,
        "verified": bool(exact.get("completeness_verified", True)),
        "strategy": exact.get("strategy"),
        "unique_count": exact.get("count"),
        "kind": exact.get("kind"),
        "source": exact.get("source"),
        "evaluator_version": exact.get("evaluator_version"),
        "evaluated_program_count": exact.get("evaluated_program_count"),
        "unevaluated_program_count": exact.get(
            "unevaluated_program_count", 0
        ),
        "indeterminate_program_count": exact.get(
            "indeterminate_program_count", 0
        ),
    }


def _propagate_clarification(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    runtime = _runtime(semantic)
    if not (
        str(semantic.get("decision") or "") == "clarify"
        or bool(semantic.get("needs_clarification"))
    ):
        return
    slot_contract = semantic.get("semantic_slot_contract")
    proof = (
        slot_contract.get("clarification_resolution_proof")
        if isinstance(slot_contract, dict) else None
    )
    reference_resolution = runtime.get("reference_resolution")
    if not isinstance(proof, dict) and isinstance(reference_resolution, dict):
        proof = {
            "kind": reference_resolution.get("kind") or "resolved_reference",
            "source": "validated_active_reference",
        }
    if isinstance(proof, dict):
        runtime["clarification_not_propagated"] = {
            "reason": "explicit_resolution_proof",
            "proof": dict(proof),
        }
        return
    if hasattr(plan, "requires_clarification"):
        plan.requires_clarification = True
    if hasattr(plan, "is_ambiguous"):
        plan.is_ambiguous = True
    if hasattr(plan, "claims"):
        # A claim describes what could be retrieved; it is not proof that the
        # sense/reference ambiguity was resolved.  Only the proof branch above
        # may preserve claims after a semantic clarification decision.
        plan.claims = []
    entities = dict(getattr(plan, "entities", {}) or {})
    for key in ("faculty", "program", "department", "person_role"):
        entities.pop(key, None)
    plan.entities = entities
    if hasattr(plan, "semantic_metadata_filters"):
        filters = dict(getattr(plan, "semantic_metadata_filters", {}) or {})
        filters.pop("faculty", None)
        filters.pop("program", None)
        plan.semantic_metadata_filters = filters
    if frame is not None:
        if hasattr(frame, "reference"):
            frame.reference = None
        if hasattr(frame, "ambiguous"):
            frame.ambiguous = True
    runtime["clarification_propagated"] = True


def install_semantic_runtime_contract(chatbot_module: Any) -> None:
    """Install post-semantic runtime invariants exactly once."""
    if getattr(chatbot_module, "_semantic_runtime_contract_installed", False):
        return

    original_planner = getattr(chatbot_module, "run_semantic_planner", None)
    if callable(original_planner):
        @wraps(original_planner)
        def planner_wrapped(*args, **kwargs):
            result = original_planner(*args, **kwargs)
            if isinstance(result, dict):
                reconcile_runtime_semantics(
                    result,
                    question=str(kwargs.get("question") or ""),
                    recent_dialogue=kwargs.get("recent_dialogue") or [],
                    deterministic_plan=kwargs.get("deterministic_plan") or {},
                )
            return result
        chatbot_module.run_semantic_planner = planner_wrapped

    original_summary = getattr(chatbot_module, "semantic_planning_summary", None)
    if callable(original_summary):
        @wraps(original_summary)
        def summary_wrapped(semantic):
            summary = original_summary(semantic)
            if not isinstance(summary, dict) or not isinstance(semantic, dict):
                return summary
            runtime = semantic.get("semantic_runtime_contract")
            if isinstance(runtime, dict):
                active = runtime.get("active_concept")
                if isinstance(active, dict):
                    summary["active_concept"] = dict(active)
            return summary
        chatbot_module.semantic_planning_summary = summary_wrapped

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
                active = source.get("active_concept")
                if isinstance(active, dict):
                    merged["active_concept"] = dict(active)
                    break
            return merged
        chatbot_module.merge_planning_summary = merge_wrapped

    original_direct = getattr(chatbot_module, "direct_answer_decision", None)
    if callable(original_direct):
        @wraps(original_direct)
        def direct_wrapped(*args, **kwargs):
            semantic = kwargs.get("semantic")
            question = str(kwargs.get("question") or "")
            if (
                isinstance(semantic, dict)
                and (
                    str(semantic.get("decision") or "") == "clarify"
                    or bool(semantic.get("needs_clarification"))
                )
            ):
                kwargs = dict(kwargs)
                kwargs["enabled"] = False
                _runtime(semantic)[
                    "direct_route_blocked_by_clarification"
                ] = True
            if (
                isinstance(semantic, dict)
                and semantic.get("scope") == "outside_university"
                and semantic.get("context_mode") == "independent"
                and not question_claims_this_university(question)
                and kwargs.get("university_context")
            ):
                kwargs = dict(kwargs)
                kwargs["university_context"] = False
                _runtime(semantic)[
                    "ignored_history_university_context_for_direct_route"
                ] = True
            return original_direct(*args, **kwargs)
        chatbot_module.direct_answer_decision = direct_wrapped

    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is not None:
        if not hasattr(chatbot_class, "_resolve_bound_result_set_operation"):
            def resolve_bound_result_set_operation(
                self, plan, allowed_collections=None,
            ):
                return _execute_bound_result_set_operation(
                    self, plan, allowed_collections
                )
            chatbot_class._resolve_bound_result_set_operation = (
                resolve_bound_result_set_operation
            )

        original_apply = getattr(chatbot_class, "_apply_semantic_plan", None)
        if callable(original_apply):
            @wraps(original_apply)
            def apply_wrapped(plan, frame, semantic, *, min_confidence=0.82):
                applied = original_apply(
                    plan, frame, semantic, min_confidence=min_confidence
                )
                if isinstance(semantic, dict):
                    _propagate_clarification(plan, frame, semantic)
                    slot_contract = semantic.get("semantic_slot_contract")
                    referenced = (
                        slot_contract.get("referenced_result_set")
                        if isinstance(slot_contract, dict) else None
                    )
                    diagnostics = (
                        slot_contract.get("result_set_binding")
                        if isinstance(slot_contract, dict) else None
                    )
                    if hasattr(plan, "referenced_result_set"):
                        plan.referenced_result_set = (
                            dict(referenced)
                            if isinstance(referenced, dict) else {}
                        )
                    if hasattr(plan, "result_set_diagnostics"):
                        plan.result_set_diagnostics = (
                            dict(diagnostics)
                            if isinstance(diagnostics, dict) else {}
                        )
                return applied
            chatbot_class._apply_semantic_plan = staticmethod(apply_wrapped)

        original_prepare = getattr(chatbot_class, "_prepare_all_files", None)
        if callable(original_prepare):
            @wraps(original_prepare)
            def prepare_wrapped(
                self, question, session_id, *args, **kwargs
            ):
                prepared = original_prepare(
                    self, question, session_id, *args, **kwargs
                )
                if not isinstance(prepared, dict):
                    return prepared
                allowed_collections = kwargs.get("allowed_collections")
                active = _enrich_prepared_active_result_set(
                    prepared,
                    index_version=str(getattr(self, "index_version", "")),
                    allowed_collections=allowed_collections,
                )
                _attach_structured_answer_contract(prepared)
                if not active:
                    return prepared
                history = kwargs.get("client_history")
                if history is None:
                    history = self.get_history(session_id)
                previous_user = ""
                sessions_module = getattr(chatbot_module, "sessions_mod", None)
                for turn in reversed(history or []):
                    if not isinstance(turn, dict):
                        continue
                    if (
                        sessions_module is not None
                        and not sessions_module.is_fresh(turn)
                    ):
                        continue
                    previous_user = str(turn.get("user") or "").strip()
                    if previous_user:
                        break
                scope = _access_scope_value(
                    allowed_collections,
                    private_context=bool(kwargs.get("private_context")),
                    conversation_chain=kwargs.get("client_history") is not None,
                    session_id=str(session_id),
                )
                key_builder = getattr(chatbot_module, "turn_plan_key", None)
                remember = getattr(chatbot_module, "remember_turn_plan", None)
                config = getattr(chatbot_module, "config", None)
                if callable(key_builder) and callable(remember) and config:
                    remember(
                        key_builder(previous_user, str(question), scope),
                        dict(prepared.get("planning_summary") or {}),
                        now=time.time(),
                        ttl_seconds=config.MEMORY_FRESH_MINUTES * 60,
                    )
                return prepared
            chatbot_class._prepare_all_files = prepare_wrapped

        original_search = getattr(chatbot_class, "_search_claims_for_plan", None)
        if callable(original_search):
            @wraps(original_search)
            def search_wrapped(self, plan, top_k, allowed_collections=None):
                exact = _filtered_eligible_program_set(
                    self, plan, allowed_collections
                )
                if exact is not None:
                    if _object_claim_fields(plan) == {"programs"}:
                        return [exact]
                    values = original_search(
                        self, plan, top_k, allowed_collections
                    )
                    return list(dict.fromkeys([exact, *values]))
                return original_search(
                    self, plan, top_k, allowed_collections
                )
            chatbot_class._search_claims_for_plan = search_wrapped

        original_generate = getattr(
            chatbot_class, "_generate_validated_answer", None
        )
        if callable(original_generate):
            @wraps(original_generate)
            def generate_wrapped(
                self, prepared, question, session_id, *args, **kwargs
            ):
                _attach_evidence_advisory(prepared)
                contract = _attach_structured_answer_contract(prepared)
                answer, q_vec, metadata = original_generate(
                    self, prepared, question, session_id, *args, **kwargs
                )
                final_answer, integrity = _enforce_structured_answer_integrity(
                    answer, contract
                )
                if not isinstance(metadata, dict):
                    metadata = {}
                metadata["structured_answer_integrity"] = dict(integrity)
                if integrity.get("checked"):
                    metadata["answer_integrity_advisory_only"] = False
                    if not integrity.get("matched"):
                        reasons = list(integrity.get("mismatch_reasons") or [])
                        metadata["answer_check_issues"] = list(dict.fromkeys([
                            *list(metadata.get("answer_check_issues") or []),
                            *reasons,
                        ]))
                        metadata["final_answer_origin"] = (
                            "deterministic_structured_answer_fallback"
                        )
                        metadata["generation_outcome"] = (
                            "structured_answer_mismatch_fallback"
                        )
                        metadata["verification_outcome"] = (
                            "structured_answer_integrity_repaired"
                        )
                retrieval.record_trace({
                    "scope": "structured_answer_integrity",
                    **dict(integrity),
                    "result_set_sha256": (
                        contract.get("result_set_sha256")
                        if isinstance(contract, dict) else None
                    ),
                })
                return final_answer, q_vec, metadata
            chatbot_class._generate_validated_answer = generate_wrapped

        original_trace = getattr(chatbot_class, "_build_trace_summary", None)
        if callable(original_trace):
            @wraps(original_trace)
            def trace_wrapped(self, *args, **kwargs):
                summary = original_trace(self, *args, **kwargs)
                if not isinstance(summary, dict):
                    return summary
                prepared = kwargs.get("prepared")
                completeness = _prepare_set_completeness(prepared)
                if completeness:
                    summary["set_completeness"] = completeness
                advisory = _attach_evidence_advisory(prepared)
                summary["evidence_gate_mode"] = advisory[
                    "evidence_gate_mode"
                ]
                summary["answer_generation_allowed"] = advisory[
                    "answer_generation_allowed"
                ]
                summary["evidence_advisory"] = advisory
                metadata = (
                    (prepared or {}).get("retrieval_metadata", {})
                    if isinstance(prepared, dict) else {}
                )
                verified_result = metadata.get("verified_result_set")
                if isinstance(verified_result, dict):
                    summary["verified_result_set"] = dict(verified_result)
                structured_answer = metadata.get("structured_answer")
                if isinstance(structured_answer, dict):
                    summary["structured_answer"] = dict(structured_answer)
                validation = kwargs.get("validation_metadata")
                integrity = (
                    validation.get("structured_answer_integrity")
                    if isinstance(validation, dict) else None
                )
                if isinstance(integrity, dict):
                    summary["structured_answer_integrity"] = dict(integrity)
                plan_metadata = metadata.get("query_plan")
                diagnostics = (
                    plan_metadata.get("result_set_diagnostics")
                    if isinstance(plan_metadata, dict) else None
                )
                if isinstance(diagnostics, dict):
                    safe_diagnostics = {
                        key: diagnostics.get(key)
                        for key in (
                            "active_result_set_available",
                            "active_result_set_kind",
                            "semantic_result_set_reference",
                            "semantic_reference_confidence",
                            "reference_binding_attempted",
                            "reference_binding_applied",
                            "reference_binding_reason",
                            "reference_binding_rejected_reason",
                            "result_set_source_turn",
                            "result_set_reused",
                            "result_set_recomputed",
                            "result_set_invalidated_dimensions",
                            "operation_on_result_set",
                            "runtime_result_set_validated",
                            "runtime_result_set_source",
                            "runtime_result_set_rejected_reason",
                        )
                    }
                    summary["result_set_diagnostics"] = safe_diagnostics
                    summary.update(safe_diagnostics)
                semantic = metadata.get("semantic_planner")
                if isinstance(semantic, dict):
                    slot_contract = semantic.get("semantic_slot_contract")
                    if isinstance(slot_contract, dict):
                        role_resolution = slot_contract.get(
                            "entity_role_resolution"
                        )
                        if isinstance(role_resolution, dict):
                            summary["entity_role_resolution"] = {
                                "role": role_resolution.get("role"),
                                "source": role_resolution.get("source"),
                                "resolved": bool(
                                    role_resolution.get(
                                        "typed_official_name"
                                    )
                                ),
                            }
                    runtime = semantic.get("semantic_runtime_contract")
                    if isinstance(runtime, dict):
                        ambiguity = runtime.get("ambiguity_resolution")
                        if isinstance(ambiguity, dict) and ambiguity.get(
                            "reason"
                        ):
                            summary["semantic_ambiguity_reason"] = str(
                                ambiguity["reason"]
                            )
                        summary["semantic_runtime_contract"] = {
                            key: value for key, value in runtime.items()
                            if key in {
                                "version", "scope_stabilization",
                                "reference_resolution",
                                "ambiguity_resolution",
                                "clarification_propagated",
                                "clarification_not_propagated",
                                "direct_route_blocked_by_clarification",
                                "ignored_history_university_context_for_direct_route",
                            }
                        }
                return summary
            chatbot_class._build_trace_summary = trace_wrapped

    chatbot_module._semantic_runtime_contract_installed = True


__all__ = [
    "install_semantic_runtime_contract",
    "reconcile_runtime_semantics",
    "_eligible_fact_rows",
    "_filtered_eligible_program_set",
    "_parse_filtered_set",
    "_prepare_set_completeness",
    "_verified_set",
    "_structured_answer_contract",
    "_attach_structured_answer_contract",
    "_structured_answer_mismatches",
    "_deterministic_structured_answer",
    "_enforce_structured_answer_integrity",
    "_execute_bound_result_set_operation",
    "_enrich_prepared_active_result_set",
    "_access_scope_fingerprint",
    "_evidence_advisory",
    "_propagate_clarification",
]
