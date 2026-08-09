"""Runtime evidence, result-set, clarification, and routing contracts.

This module runs after semantic reconciliation. It does not reinterpret the
user's language and it introduces no additional LLM calls. Its job is to make
the already-selected semantic decision executable:

* filtered programme eligibility uses the complete structured AdmissionCatalog;
* generic concept follow-ups (for example «وغيرها؟» after IUG advantages)
  preserve a concept reference without inventing an academic entity;
* an unresolved semantic clarification is a hard planning state;
* high-risk exact factual queries never fall through to free-form generation
  when their evidence is incomplete; and
* a high-confidence independent outside-university turn is not forced back into
  IUG RAG merely because older dialogue was about the university.
"""

from __future__ import annotations

from functools import wraps
import re
from typing import Any

from app import retrieval, sessions as sessions_mod
from app.semantic_rag import question_claims_this_university
from app.text_norm import normalize_arabic, tokenize


_FILTERED_HEADER = "[مجموعة قبول مهيكلة كاملة|eligible_programs]"
_EXISTING_COMPLETE_HEADER = "[مجموعة مهيكلة كاملة|programs]"
_HARD_EVIDENCE_FIELDS = {
    "admission_cutoff", "branch", "requirements", "documents", "fee",
    "procedures", "date", "link", "contact",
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
_BRANCH_ALIASES = {
    "علمي": "علمي",
    "صناعي": "صناعي",
    "ادبي": "أدبي",
    "أدبي": "أدبي",
    "شرعي": "شرعي",
    "تجاري": "تجاري",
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
    semantic["scope"] = "university"
    if old_mode == "direct":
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

    semantic["scope"] = "university"
    semantic["answer_mode"] = "rag"
    semantic["context_mode"] = "followup"
    semantic["operation"] = "list"
    semantic["decision"] = "planned"
    semantic["needs_clarification"] = False
    semantic["domains"] = ["general"]
    semantic["requested_fields"] = ["general"]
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
        "source": "history_active_concept",
    }
    runtime["active_concept"] = {
        **active,
        "source": "history_active_concept",
    }


def reconcile_runtime_semantics(
    semantic: dict[str, Any], *, question: str, recent_dialogue: Any = None
) -> dict[str, Any]:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return semantic
    _stabilize_scope(semantic, question)
    _apply_general_reference(
        semantic, question=question, recent_dialogue=recent_dialogue or []
    )
    _runtime(semantic)["version"] = "semantic-runtime-contract-v1"
    return semantic


def _degree_matches(requested: str | None, actual: str) -> bool:
    if not requested:
        return True
    requested = str(requested).strip().lower()
    actual_norm = _norm(actual).lower()
    aliases = _DEGREE_ALIASES.get(requested, {requested})
    return any(_norm(alias).lower() in actual_norm for alias in aliases)


def _branch_matches(requested: str | None, branches: Any) -> bool:
    if not requested:
        return True
    wanted = _norm(_BRANCH_ALIASES.get(str(requested), str(requested)))
    values = tuple(branches or ())
    return bool(values) and any(_norm(value) == wanted for value in values)


def _year_key(value: str) -> tuple[int, int]:
    years = re.findall(r"20\d{2}", str(value or ""))
    if not years:
        return (0, 0)
    parsed = [int(year) for year in years[:2]]
    return (parsed[0], parsed[-1])


def _eligible_fact_rows(
    facts: Any,
    *,
    rate: float,
    branch: str | None,
    degree: str | None,
    allowed_collections: set[str] | None,
) -> list[dict[str, Any]]:
    candidates = []
    for fact in facts or ():
        if allowed_collections is not None and fact.source not in allowed_collections:
            continue
        if not _degree_matches(degree, fact.degree):
            continue
        if _norm(fact.program) in {"عام", "general"}:
            continue
        candidates.append(fact)

    grouped: dict[tuple[str, str, str], list[Any]] = {}
    for fact in candidates:
        key = (_norm(fact.faculty), _norm(fact.program), _norm(fact.degree))
        grouped.setdefault(key, []).append(fact)

    rows: list[dict[str, Any]] = []
    for _key, variants in grouped.items():
        explicit_years = [fact for fact in variants if _year_key(fact.effective_year) != (0, 0)]
        selected = variants
        if explicit_years:
            latest = max(_year_key(fact.effective_year) for fact in explicit_years)
            selected = [
                fact for fact in explicit_years
                if _year_key(fact.effective_year) == latest
            ]
        # Branch policy belongs to the selected effective version. Filtering
        # first would resurrect an older row merely because that historical
        # version allowed the requested branch.
        selected = [
            fact for fact in selected
            if _branch_matches(branch, fact.branches)
        ]
        if not selected:
            continue
        threshold = max(float(fact.min_percentage) for fact in selected)
        if float(rate) < threshold:
            continue
        representative = sorted(
            selected,
            key=lambda fact: (
                -float(fact.min_percentage),
                str(fact.source),
                str(fact.path),
            ),
        )[0]
        branches = sorted({
            branch_value
            for fact in selected
            for branch_value in (fact.branches or ())
        })
        sources = sorted({str(fact.source) for fact in selected})
        rows.append({
            "faculty": str(representative.faculty),
            "program": str(representative.program),
            "degree": str(representative.degree),
            "branches": branches,
            "min_percentage": threshold,
            "effective_year": str(representative.effective_year or ""),
            "sources": sources,
        })
    rows.sort(key=lambda row: (
        _norm(row["faculty"]), float(row["min_percentage"]), _norm(row["program"])
    ))
    return rows


def _filtered_eligible_program_set(
    bot: Any, plan: Any, allowed_collections: set[str] | None
) -> str | None:
    claims = [
        claim for claim in (getattr(plan, "claims", []) or [])
        if str(getattr(claim, "canonical_field", "") or "") == "programs"
    ]
    if not claims:
        return None
    entities = getattr(plan, "entities", {}) or {}
    if not isinstance(entities, dict):
        return None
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
    catalog = getattr(store, "_admissions", None)
    if catalog is None:
        return None
    facts = tuple(getattr(catalog, "facts", ()) or ())
    if not facts:
        # An unavailable/unbuilt catalogue is not a verified empty result set.
        return None
    authorized_facts = tuple(
        fact for fact in facts
        if allowed_collections is None
        or str(getattr(fact, "source", "")) in allowed_collections
    )
    if not authorized_facts:
        # Likewise, RBAC may leave this principal with no enumerable source.
        # Do not turn that absence of evidence into a categorical zero result.
        return None
    rows = _eligible_fact_rows(
        authorized_facts,
        rate=rate_value,
        branch=str(branch) if branch else None,
        degree=str(degree) if degree else None,
        allowed_collections=None,
    )

    lines = [
        _FILTERED_HEADER,
        f"المعدل: {rate_value:g}%",
        f"الفرع: {branch or 'غير محدد'}",
        f"المرحلة: {degree or 'غير محدد'}",
        f"عدد البرامج الفريدة: {len(rows)}",
        "البرامج:",
    ]
    for row in rows:
        branches = "، ".join(row["branches"]) if row["branches"] else "غير محدد"
        year = f" | السنة: {row['effective_year']}" if row["effective_year"] else ""
        lines.append(
            f"- {row['faculty']} | {row['program']} | "
            f"الحد الأدنى: {row['min_percentage']:g}% | الفروع: {branches}{year}"
        )
    sources = sorted({
        source for row in rows for source in row.get("sources", [])
    })
    if sources:
        lines.append("المصادر المهيكلة: " + "، ".join(sources))

    retrieval.record_trace({
        "scope": "complete_set_retrieval",
        "strategy": "structured_admission_filtered_enumeration",
        "field": "programs",
        "rate": rate_value,
        "branch": branch,
        "degree_level": degree,
        "unique_count": len(rows),
        "set_completeness_verified": True,
    })
    return "\n".join(lines)


def _parse_filtered_set(chunks: Any) -> dict[str, Any] | None:
    for chunk in chunks or []:
        text = str(chunk)
        if not text.startswith(_FILTERED_HEADER):
            continue
        rate = None
        branch = ""
        degree = ""
        declared = None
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
        return {
            "kind": "eligible_programs",
            "rate": rate,
            "branch": branch,
            "degree": degree,
            "count": declared,
            "rows": rows,
            "strategy": "structured_admission_filtered_enumeration",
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


def _verified_set(prepared: Any) -> dict[str, Any] | None:
    if not isinstance(prepared, dict):
        return None
    chunks = prepared.get("chunks") or prepared.get("validation_chunks") or []
    return _parse_filtered_set(chunks) or _parse_existing_complete_set(chunks)


def _is_result_set_followup(question: str) -> bool:
    text = _norm(question)
    return any(_norm(marker) in text for marker in (
        "غيرهم", "غيرها", "غيره", "فقط هذه", "فقط هدول", "بس هدول",
        "بس هذول", "في غيرهم", "فيه غيرهم",
    ))


def _filtered_set_answer(exact: dict[str, Any], question: str) -> str:
    count = int(exact["count"])
    if _is_result_set_followup(question):
        if count == 0:
            return (
                "بحسب بيانات القبول المهيكلة لا توجد تخصصات مطابقة لهذه "
                "الشروط ضمن البيانات المتاحة."
            )
        return (
            f"نعم، هذه هي المجموعة الكاملة المطابقة لنفس الشروط في بيانات "
            f"القبول المهيكلة، وعددها **{count}** تخصصًا؛ لا توجد تخصصات "
            "إضافية مطابقة خارج هذه المجموعة."
        )
    text = _norm(question)
    if "كم" in text or "عدد" in text:
        return f"عدد التخصصات المطابقة لهذه الشروط هو **{count}** تخصصًا."
    if count == 0:
        return (
            "لا توجد تخصصات مطابقة للمعدل والفرع والمرحلة المحددة في "
            "بيانات القبول المهيكلة المتاحة."
        )
    lines = [
        f"التخصصات المطابقة لشروطك في بيانات القبول المهيكلة ({count} تخصصًا):",
        "",
    ]
    for row in exact["rows"]:
        parts = [part.strip() for part in row.split("|")]
        if len(parts) >= 2:
            lines.append(f"- {parts[0]} — {parts[1]}")
        else:
            lines.append(f"- {row}")
    return "\n".join(lines)


def _coverage_complete(prepared: Any) -> bool:
    contract = _evidence_contract(prepared)
    plan = _query_plan(prepared)
    hard_fields = _hard_fields(plan)
    if not hard_fields:
        return False
    exact = _verified_set(prepared)
    covered_by_set = (
        {"programs"}
        if exact and exact.get("kind") in {"programs", "eligible_programs"}
        else set()
    )
    required_set_fields = hard_fields & {"programs", "faculties"}
    if required_set_fields - covered_by_set:
        # A Top-K evidence map may cover every returned chunk, but it cannot
        # prove that a requested list/count is exhaustive.
        return False
    remaining = hard_fields - covered_by_set
    if not remaining:
        return bool(hard_fields & covered_by_set)
    if contract.get("contradictions") or contract.get("unresolved_clauses"):
        return False

    claim_coverage = contract.get("claim_coverage")
    if isinstance(claim_coverage, dict) and claim_coverage:
        by_field: dict[str, list[bool]] = {}
        for value in claim_coverage.values():
            if not isinstance(value, dict):
                continue
            field = str(value.get("canonical_field") or "")
            if field in remaining:
                by_field.setdefault(field, []).append(bool(value.get("resolved")))
        if any(not all(values) for values in by_field.values()):
            return False
        if remaining <= set(by_field):
            return all(all(by_field[field]) for field in remaining)
    resolved = {
        str(value) for value in (contract.get("resolved_fields") or [])
    }
    if remaining <= resolved:
        return True
    return bool(contract.get(
        "coverage_complete", contract.get("sufficient", False)
    ))


def _object_claim_fields(plan: Any) -> set[str]:
    return {
        str(getattr(claim, "canonical_field", "") or "")
        for claim in (getattr(plan, "claims", []) or [])
        if str(getattr(claim, "canonical_field", "") or "")
    }


def _programs_only_plan(plan: dict[str, Any]) -> bool:
    fields = {
        str(claim.get("canonical_field") or "")
        for claim in (plan.get("claims") or [])
        if isinstance(claim, dict) and str(claim.get("canonical_field") or "")
    }
    return fields == {"programs"}


def _hard_fields(plan: dict[str, Any]) -> set[str]:
    fields = {
        str(item.get("canonical_field") or "")
        for item in (plan.get("claims") or [])
        if isinstance(item, dict)
    }
    hard = fields & _HARD_EVIDENCE_FIELDS
    expected = str(plan.get("expected_answer_type") or "")
    if fields & {"programs", "faculties"} and (
        expected in {"list", "number", "count", "eligibility_or_list"}
        or bool(plan.get("is_list_question"))
    ):
        hard.update(fields & {"programs", "faculties"})
    entities = plan.get("entities") or {}
    if isinstance(entities, dict) and entities.get("rate") not in (None, ""):
        if "programs" in fields:
            hard.add("programs")
    return hard


def _needs_hard_evidence_gate(prepared: Any) -> bool:
    plan = _query_plan(prepared)
    if not plan or not _hard_fields(plan):
        return False
    return not _coverage_complete(prepared)


def _insufficient_answer(plan: dict[str, Any]) -> str:
    fields = _hard_fields(plan)
    labels = {
        "programs": "التخصصات أو أهلية القبول",
        "faculties": "قائمة الكليات",
        "admission_cutoff": "مفتاح القبول",
        "branch": "فرع الثانوية المطلوب",
        "requirements": "الشروط",
        "documents": "الوثائق المطلوبة",
        "fee": "الرسوم",
        "procedures": "الإجراء",
        "date": "الموعد",
        "link": "الرابط",
        "contact": "بيانات التواصل",
    }
    target = " و".join(labels[field] for field in sorted(fields) if field in labels)
    return (
        f"لا توجد أدلة جامعية كافية ومطابقة لتأكيد {target or 'هذه المعلومة'} "
        "بدقة، لذلك لن أخمّن الإجابة."
    )


def _validation_metadata(
    *,
    prepared: Any,
    turn_status: str,
    origin: str,
    generation_outcome: str,
    integrity: list[str] | None = None,
) -> dict[str, Any]:
    metadata = (
        dict(prepared.get("retrieval_metadata") or {})
        if isinstance(prepared, dict) else {}
    )
    planner_calls = int(metadata.get("semantic_planner_call_count", 0))
    findings = list(integrity or [])
    return {
        "answer_check_retry": False,
        "answer_check_issues": list(findings),
        "answer_check_post_retry_issues": [],
        "answer_check_safety_fallback": False,
        "answer_integrity_findings": list(findings),
        "answer_integrity_advisory_only": False,
        "final_answer_origin": origin,
        "llm_generation_count": 0,
        "llm_call_count": planner_calls,
        "semantic_planner_call_count": planner_calls,
        "semantic_verifier_call_count": 0,
        "turn_status": turn_status,
        "generation_outcome": generation_outcome,
        "semantic_verifier": {
            "called": False, "decision": None, "status": "not_needed",
        },
        "verification_outcome": generation_outcome,
        "advisory_only": False,
    }


def _prepare_set_completeness(prepared: Any) -> dict[str, Any] | None:
    exact = _verified_set(prepared)
    if not exact:
        return None
    return {
        "required": True,
        "verified": True,
        "strategy": exact.get("strategy"),
        "unique_count": exact.get("count"),
        "kind": exact.get("kind"),
    }


def _propagate_clarification(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    runtime = _runtime(semantic)
    if runtime.get("reference_resolution"):
        return
    if not (
        str(semantic.get("decision") or "") == "clarify"
        or bool(semantic.get("needs_clarification"))
    ):
        return
    if hasattr(plan, "requires_clarification"):
        plan.requires_clarification = True
    if hasattr(plan, "is_ambiguous"):
        plan.is_ambiguous = True
    if hasattr(plan, "claims"):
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
                return applied
            chatbot_class._apply_semantic_plan = staticmethod(apply_wrapped)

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
                plan = _query_plan(prepared)
                exact = _parse_filtered_set(
                    (prepared or {}).get("chunks", [])
                    if isinstance(prepared, dict) else []
                )
                if exact and _programs_only_plan(plan):
                    return (
                        _filtered_set_answer(exact, question),
                        None,
                        _validation_metadata(
                            prepared=prepared,
                            turn_status=sessions_mod.TurnStatus.GROUNDED,
                            origin="deterministic_filtered_complete_set",
                            generation_outcome="deterministic_filtered_complete_set",
                        ),
                    )
                if plan.get("requires_clarification"):
                    return (
                        "ممكن توضح المقصود أكثر حتى أحدد المعلومة المطلوبة بدقة؟",
                        None,
                        _validation_metadata(
                            prepared=prepared,
                            turn_status=sessions_mod.TurnStatus.NEEDS_CLARIFICATION,
                            origin="deterministic_clarification",
                            generation_outcome="clarification_required",
                        ),
                    )
                if _needs_hard_evidence_gate(prepared):
                    return (
                        _insufficient_answer(plan),
                        None,
                        _validation_metadata(
                            prepared=prepared,
                            turn_status=sessions_mod.TurnStatus.INSUFFICIENT_EVIDENCE,
                            origin="deterministic_evidence_gate",
                            generation_outcome="insufficient_evidence_gate",
                            integrity=["required_evidence_incomplete"],
                        ),
                    )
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
                metadata = (
                    (prepared or {}).get("retrieval_metadata", {})
                    if isinstance(prepared, dict) else {}
                )
                semantic = metadata.get("semantic_planner")
                if isinstance(semantic, dict):
                    runtime = semantic.get("semantic_runtime_contract")
                    if isinstance(runtime, dict):
                        summary["semantic_runtime_contract"] = {
                            key: value for key, value in runtime.items()
                            if key in {
                                "version", "scope_stabilization",
                                "reference_resolution",
                                "clarification_propagated",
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
    "_needs_hard_evidence_gate",
    "_propagate_clarification",
]
