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


def _set_plan_verified_result_set(plan: Any, state: dict[str, Any]) -> None:
    if hasattr(plan, "verified_result_set") or hasattr(plan, "__dict__"):
        plan.verified_result_set = dict(state)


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
    reused = _verified_active_result_set_chunk(
        bot, plan, allowed_collections
    )
    if reused is not None:
        return reused
    rate = entities.get("rate")
    branch = entities.get("branch")
    degree = entities.get("degree_level") or "bachelor"
    if rate in (None, ""):
        return None
    try:
        rate_value = float(rate)
    except (TypeError, ValueError):
        return None

    store = getattr(bot, "_uploaded", None)
    if store is None:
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
        return None
    state = result.as_state()
    _set_plan_verified_result_set(plan, state)

    retrieval.record_trace({
        "scope": "complete_set_retrieval",
        "strategy": state["strategy"],
        "source": state["source"],
        "evaluator_version": state["evaluator_version"],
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
                "count": declared,
                "rows": rows,
                "strategy": "structured_metadata_enumeration",
            }
    return None


def _structured_result_set(prepared: Any) -> dict[str, Any] | None:
    if not isinstance(prepared, dict):
        return None
    value = prepared.get("verified_result_set")
    if not isinstance(value, dict) or value.get("kind") != "eligible_programs":
        return None
    members = value.get("members")
    count = value.get("unique_count", value.get("count"))
    if not isinstance(members, list) or not isinstance(count, int):
        return None
    if count != len(members) or any(
        not isinstance(member, dict) or not str(member.get("program") or "").strip()
        for member in members
    ):
        return None
    filters = dict(value.get("filters") or {})
    return {
        **value,
        "count": count,
        "unique_count": count,
        "members": [dict(member) for member in members],
        "rate": filters.get("rate"),
        "branch": filters.get("branch") or "",
        "degree": filters.get("degree_level") or "",
        "completeness_verified": bool(value.get("completeness_verified")),
        "source": value.get("source") or "shared_eligibility_evaluator",
        "evaluator_version": (
            value.get("evaluator_version") or ELIGIBILITY_EVALUATOR_VERSION
        ),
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
    """Persist structured eligibility state without parsing rendered Arabic."""
    exact = _verified_set(prepared)
    if not isinstance(exact, dict) or exact.get("kind") != "eligible_programs":
        return None
    members = exact.get("members")
    if not isinstance(members, list) or len(members) != exact.get("count"):
        return None
    summary = prepared.get("planning_summary")
    if not isinstance(summary, dict):
        summary = {}
    active = summary.get("active_result_set")
    active = dict(active) if isinstance(active, dict) else {}
    filters = dict(active.get("filters") or {})
    for key, value in {
        "rate": exact.get("rate"),
        "branch": exact.get("branch"),
        "degree_level": exact.get("degree"),
    }.items():
        if value not in (None, ""):
            filters[key] = value
        else:
            filters.pop(key, None)
    completeness_verified = bool(exact.get("completeness_verified"))
    active.update({
        "field": "programs",
        "kind": "eligible_programs",
        "filters": filters,
        "members": [dict(member) for member in members],
        "unique_count": int(exact["count"]),
        "completeness_verified": completeness_verified,
        "strategy": exact.get("strategy"),
        "collection_semantics": (
            "filtered_complete_set"
            if completeness_verified else "filtered_partial_set"
        ),
        "source": exact.get("source") or "shared_eligibility_evaluator",
        "evaluator_version": exact.get("evaluator_version"),
        "authorized_program_count": exact.get("authorized_program_count"),
        "evaluated_program_count": exact.get("evaluated_program_count"),
        "conclusive_program_count": exact.get("conclusive_program_count"),
        "unevaluated_program_count": exact.get(
            "unevaluated_program_count", 0
        ),
        "unevaluated_programs": list(
            exact.get("unevaluated_programs") or []
        ),
        "indeterminate_program_count": exact.get(
            "indeterminate_program_count", 0
        ),
        "indeterminate_programs": list(
            exact.get("indeterminate_programs") or []
        ),
        "index_version": str(index_version or ""),
        "access_scope_hash": _access_scope_fingerprint(allowed_collections),
    })
    for key in ("invalidated_by_current_constraints", "requires_recompute"):
        active.pop(key, None)
    summary["active_result_set"] = active
    prepared["planning_summary"] = summary
    return active


def _same_result_set_filters(
    stored: dict[str, Any], current: dict[str, Any]
) -> bool:
    stored_rate = stored.get("rate")
    current_rate = current.get("rate")
    if stored_rate not in (None, "") or current_rate not in (None, ""):
        try:
            if float(stored_rate) != float(current_rate):
                return False
        except (TypeError, ValueError):
            return False
    stored_branch = str(stored.get("branch") or "")
    current_branch = str(current.get("branch") or "")
    if normalize_arabic(stored_branch) != normalize_arabic(current_branch):
        return False
    stored_degree = str(stored.get("degree_level") or "")
    current_degree = str(current.get("degree_level") or "")
    if stored_degree or current_degree:
        if not stored_degree or not current_degree:
            return False
        if not _degree_matches(stored_degree, current_degree):
            return False
    return True


def _verified_active_result_set_chunk(
    bot: Any,
    plan: Any,
    allowed_collections: set[str] | None,
) -> str | None:
    active = getattr(plan, "referenced_result_set", None)
    if not isinstance(active, dict):
        return None
    if (
        active.get("kind") != "eligible_programs"
        or active.get("requires_recompute")
    ):
        return None
    current_version = str(getattr(bot, "index_version", "") or "")
    if not current_version or active.get("index_version") != current_version:
        return None
    if active.get("access_scope_hash") != _access_scope_fingerprint(
        allowed_collections
    ):
        return None
    entities = getattr(plan, "entities", {}) or {}
    if not isinstance(entities, dict) or not _same_result_set_filters(
        dict(active.get("filters") or {}), entities
    ):
        return None
    members = active.get("members")
    count = active.get("unique_count")
    if not isinstance(members, list) or not isinstance(count, int):
        return None
    if count != len(members):
        return None
    for member in members:
        if not isinstance(member, dict):
            return None
        program = str(member.get("program") or "").strip()
        if not program:
            return None
    filters = dict(active.get("filters") or {})
    rate = filters.get("rate")
    branch = filters.get("branch")
    degree = filters.get("degree_level")
    completeness_verified = bool(active.get("completeness_verified"))
    state = {
        **active,
        "field": "programs",
        "kind": "eligible_programs",
        "filters": filters,
        "members": [dict(member) for member in members],
        "unique_count": count,
        "count": count,
        "completeness_verified": completeness_verified,
        "strategy": "shared_eligibility_evaluator_active_set_reuse",
        "source": "validated_active_reference",
        "evaluator_version": (
            active.get("evaluator_version") or ELIGIBILITY_EVALUATOR_VERSION
        ),
    }
    _set_plan_verified_result_set(plan, state)
    retrieval.record_trace({
        "scope": "complete_set_retrieval",
        "strategy": state["strategy"],
        "source": state["source"],
        "evaluator_version": state["evaluator_version"],
        "field": "programs",
        "rate": rate,
        "branch": branch,
        "degree_level": degree,
        "unique_count": count,
        "set_completeness_verified": completeness_verified,
        "reused_verified_set": True,
    })
    return _render_eligibility_result_set(state)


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
        and exact.get("kind") in {"programs", "eligible_programs"}
        and exact.get("completeness_verified", True)
    )
    covered_by_set = {"programs"} if set_verified else set()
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
                    if hasattr(plan, "referenced_result_set"):
                        plan.referenced_result_set = (
                            dict(referenced)
                            if isinstance(referenced, dict) else {}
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
                return original_generate(
                    self, prepared, question, session_id, *args, **kwargs
                )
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
    "_enrich_prepared_active_result_set",
    "_access_scope_fingerprint",
    "_evidence_advisory",
    "_propagate_clarification",
]
