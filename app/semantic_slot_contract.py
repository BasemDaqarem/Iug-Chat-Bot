"""Unified slot-level semantic reconciliation.

This layer is installed after the entity and set contracts. It does not make
another LLM call. It owns four invariants that must hold immediately before the
live QueryPlan is used:

* facts explicitly present in the current user turn are never erased as stale
  history;
* academic history anchors must resolve through the corpus vocabulary;
* a high-confidence semantic reading owns language interpretation
  (operation/fields/domains/claims) over weak lexical deterministic guesses;
* list-like follow-ups may reference a filtered result set even when that set has
  no single faculty/program entity.

The deterministic planner remains authoritative for literal values it can read
from the current text (rate, school branch, degree markers). History may fill a
slot only through an explicit dependency or a persisted active_result_set.
"""

from __future__ import annotations

import copy
from functools import wraps
import json
import re
from typing import Any

from app import config, name_vocabulary, query_rewrite, retrieval
from app.admissions import ELIGIBILITY_EVALUATOR_VERSION
from app.conversation_frame import (
    CANONICAL_DOMAINS,
    ClaimRequirement,
    _unique_program_in_user_text,
    _transfer_scope,
    explicit_requested_fields,
)
from app.semantic_rag import inherited_outside_scope
from app.text_norm import normalize_arabic, tokenize


_REFERENCE_WORDS = {
    normalize_arabic(value)
    for value in {
        "هذا", "هذه", "هذي", "هادي", "هاي", "ذلك", "تلك", "هؤلاء",
        "هذول", "هدول", "هو", "هي", "هم", "هن", "فيه", "فيها", "فيهم",
        "منه", "منها", "منهم", "عنده", "عندها", "عندهم", "نفسه", "نفسها",
        "نفسهم", "جوابك", "عددهم", "عددها", "المذكور", "المذكورة",
        "السابق", "السابقة", "غيرهم", "غيرها", "غيره", "غيرهن", "اخرى",
        "أخرى",
    }
}
_ADMISSION_FIELDS = {
    "admission_cutoff", "branch", "requirements", "documents",
}
_ALLOWED_FIELDS = {
    "institution_type", "fee", "admission_cutoff", "branch", "requirements",
    "link", "contact", "date", "documents", "faculties", "programs", "source",
    "people", "scholarships", "scholarship_rate", "scholarship_retention",
    "procedures", "account_access", "general",
}
_ALLOWED_OPERATIONS = {
    "lookup", "explain", "list", "count", "compare", "eligibility",
    "exhaustiveness", "conversation", "procedure", "clarify",
}
_ALLOWED_SCOPES = {"university", "outside_university", "ambiguous"}
_ALLOWED_ANSWER_MODES = {"rag", "direct", "clarify"}
_ALLOWED_CONTEXT_MODES = {
    "independent", "followup", "correction", "assistant_reference",
    "ambiguous",
}
_ACADEMIC_ENTITY_ROLES = ("faculty", "program", "department", "person_role")
_ALLOWED_OVERRIDE_SOURCES = {
    "current_explicit", "corpus_validation", "validated_active_reference",
    "rbac_security", "structured_exact_set",
    # القراءة الحتمية بلا سلطة على أي بُعد؛ هذا البُعد وحده استثناء:
    # قرار «استوضح» بثقة دون العتبة كان يُلغي الدور كله بلا مراجعة.
    "deterministic_clarification_floor",
}
_LEGACY_OVERRIDE_SOURCES = {
    "legacy_deterministic_guess", "keyword_parser", "stale_history",
    "old_standalone_query", "old_query_plan_default",
}
_PROGRAM_WORD_RE = re.compile(r"(?:^|\s)(?:تخصص|برنامج)(?:\s|$)")
_PROGRAMS_WORD_RE = re.compile(r"(?:^|\s)(?:تخصصات|برامج)(?:\s|$)")
_FACULTY_WORD_RE = re.compile(r"(?:^|\s)(?:كلية|كليه)(?:\s|$)")
_PROGRAM_DEFINITION_RE = re.compile(
    r"(?:^|\s)(?:شو|ما|ايش)\s+(?:هو\s+)?(?:تخصص|برنامج)(?:\s|$)"
)
_NUMBER_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%?")
_DEGREE_REFERENCE_RE = re.compile(
    r"(?:نفس\s+(?:المرحلة|المرحله|الدرجة|الدرجه)|"
    r"(?:المرحلة|المرحله|الدرجة|الدرجه)\s+نفسها)",
    re.IGNORECASE,
)
_RATE_REFERENCE_RE = re.compile(
    r"(?:نفس\s+(?:المعدل|المعدّل|النسبة|النسبه)|"
    r"(?:المعدل|المعدّل|النسبة|النسبه)\s+نفسه)",
    re.IGNORECASE,
)
_CONSTRAINT_CHANGE_REFERENCE_RE = re.compile(
    r"(?:^|\s)(?:طيب\s+)?و?لو\s+(?:معدلي|نسبتي|فرعي)(?:\s|$)",
    re.IGNORECASE,
)
_RESULT_SET_COUNT_TOKENS = {"كم", "عدد", "عددهم", "عددها"}
_RESULT_SET_EXHAUSTIVENESS_TOKENS = {
    "غيرهم", "غيرها", "غيره", "غيرهن",
}
# «وين باقي التخصصات؟» بعد قائمة مبتورة هو أوضح إحالة ممكنة إلى مجموعة
# النتائج، ولم يكن يُرصد إطلاقاً — فتحوّل السؤال إلى طلب استيضاح.
# هذه الألفاظ إحالةٌ بذاتها: «الباقي» لا معنى له بلا مجموعةٍ سابقة.
_RESULT_SET_CONTINUATION_TOKENS = {
    "باقي", "الباقي", "الباقيه", "الباقيات", "الباقين",
    "بقيه", "بقية", "البقيه", "البقية", "المتبقي", "المتبقيه",
    "كمل", "كملي", "كمّل", "اكمل", "تابع",
}
_RESULT_SET_DEMONSTRATIVE_TOKENS = {"هذول", "هدول", "هؤلاء"}
_RESULT_SET_EXCLUSIVITY_TOKENS = {"بس", "فقط"}
_RESULT_SET_OPERATIONS = {"count", "list", "exhaustiveness"}
_RESULT_SET_REFERENCE_CONTEXTS = {
    "followup", "correction", "assistant_reference",
}
_BRANCH_ALIASES = (
    ("علمي", "علمي"),
    ("صناعي", "صناعي"),
    ("ادبي", "أدبي"),
    ("أدبي", "أدبي"),
    ("شرعي", "شرعي"),
)
_DEGREE_MARKERS = (
    ("دكتوراه", "phd"),
    ("phd", "phd"),
    ("ماجستير", "masters"),
    ("دراسات عليا", "masters"),
    ("master", "masters"),
    ("بكالوريوس", "bachelor"),
    ("بكلوريوس", "bachelor"),
    ("bachelor", "bachelor"),
    ("دبلوم", "diploma"),
)
_DOMAIN_BY_FIELD = {
    "programs": "programs",
    "faculties": "faculties",
    "admission_cutoff": "admissions",
    "branch": "admissions",
    "requirements": "admissions",
    "documents": "documents",
    "fee": "fees",
    "procedures": "procedures",
    "date": "deadlines",
    "link": "contacts",
    "contact": "contacts",
    "people": "people",
    "scholarships": "scholarships",
    "scholarship_rate": "scholarships",
    "scholarship_retention": "scholarships",
    "general": "general",
    "institution_type": "general",
    "source": "general",
}
# حارس بقاء الحقول الصريحة (أولوية الدور الحالي): قرارُ النموذج المغلق يملك
# معنى اللغة، لكنه لا يجوز أن يمحو طلباً مكتوباً حرفياً في نص الدور الحالي.
# التفعيل يشترط دليلين معاً — مؤشراً سطحياً في نص السؤال نفسه وادعاءً حتمياً
# حلّله المحلل من هذا الدور — فلا يُسترجع شيء من التاريخ ولا يُخمَّن لغوياً.
_EXPLICIT_CURRENT_TURN_FIELD_MARKERS = {
    "fee": ("رسوم", "سعر", "تكلف", "ادفع"),
    "admission_cutoff": ("معدل", "نسبه القبول", "ادنى"),
    "requirements": ("شرط", "شروط", "متطلبات"),
    "documents": ("وثائق", "اوراق", "مستندات"),
}


def _bounded(value: Any, limit: int = 1200) -> str:
    return str(value or "").strip()[:limit]


def _norm(value: Any) -> str:
    return normalize_arabic(str(value or "")).strip()


def _extract_json(text: Any) -> dict[str, Any]:
    value = str(text or "").strip()
    if value.startswith("```"):
        first_newline = value.find("\n")
        if first_newline >= 0:
            value = value[first_newline + 1:]
        if value.rstrip().endswith("```"):
            value = value.rstrip()[:-3].rstrip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(value):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(value[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _requested_fields(
    semantic: dict[str, Any], *, include_general: bool = False,
) -> set[str]:
    fields = {
        str(value)
        for value in (semantic.get("requested_fields") or [])
        if str(value) in _ALLOWED_FIELDS
    }
    fields.update(
        str(item.get("canonical_field"))
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "") in _ALLOWED_FIELDS
    )
    if not include_general:
        fields.discard("general")
    return fields


def _semantic_entities(semantic: dict[str, Any]) -> dict[str, Any]:
    entities = semantic.get("entities")
    return dict(entities) if isinstance(entities, dict) else {}


def _current_subject(question: str, *, role: str | None = None) -> str | None:
    vocabulary = name_vocabulary.installed()
    if role in {"faculty", "program"}:
        official = vocabulary.official_name_in_as(question, role)
        return str(official).strip() if official else None
    canonical = vocabulary.longest_name_in(question)
    return str(canonical).strip() if canonical else None


def _role_hint(question: str) -> tuple[str | None, str]:
    text = _norm(question)
    has_faculty = bool(_FACULTY_WORD_RE.search(text))
    has_program = bool(_PROGRAM_WORD_RE.search(text))
    has_programs = bool(_PROGRAMS_WORD_RE.search(text))
    if has_faculty and has_programs:
        return "faculty", "current_plural_programs_in_faculty"
    if has_program and not has_faculty:
        return "program", "current_program_word"
    if has_faculty and not has_program:
        return "faculty", "current_faculty_word"
    if has_program and has_faculty:
        return None, "conflicting_category_words"
    return None, "no_category_cue"


def _has_reference_expression(question: str) -> bool:
    try:
        if query_rewrite.needs_history_context(question):
            return True
    except Exception:
        pass
    tokens = {_norm(token) for token in tokenize(question)}
    return bool(tokens & _REFERENCE_WORDS) or query_rewrite.has_reference_tokens(
        question
    )


_RATE_UNIT_MARKERS = ("ساع", "فصل", "مساق", "مواد", "ماده", "مقرر", "شهر")
_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|٪|في\s+المئة)")


def _explicit_rate(question: str) -> float | None:
    """النسبة المذكورة صراحةً في دور المستخدم الحالي.

    الثابت: الرقم لا يصبح «معدلاً» لمجرد أن كلمة معدل وردت في مكانٍ ما من
    السؤال (ثبت حياً 2026-08-22: «أنهيت 34 ساعة بمعدل تراكمي 85%» قُرئت
    rate=34 لأن 34 أول رقم ضمن [0,100]). الترتيب:
      1) رقم مُلاصق لعلامة نسبة (%/٪/في المئة) — أقوى قرينة.
      2) رقم يجاور لفظ معدل/نسب/تراكمي في نافذته القريبة.
      3) ويُستبعد أي رقم اتصلت به وحدة عدّ (ساعات/فصول/مساقات…).
    وإلا None — تاركاً القراءة للطبقة الدلالية بدل تخمين حتمي خاطئ.
    """
    text = _norm(question)
    if "%" not in str(question) and "معدل" not in text and "نسب" not in text:
        return None
    for match in _PERCENT_RE.finditer(text):
        value = float(match.group(1))
        if 0 <= value <= 100:
            return value
    for match in _NUMBER_RE.finditer(text):
        value = float(match.group(1))
        if not 0 <= value <= 100:
            continue
        # وحدة العدّ تُفحص في ما بعد الرقم مباشرةً حصراً: «34 ساعة» وحدةٌ
        # ملاصقة، بينما «مواد ومعدلي 80» وحدتها بعيدة عن 80 ولا تنفيه.
        after = text[match.end():match.end() + 8]
        if any(marker in after for marker in _RATE_UNIT_MARKERS):
            continue
        before = text[max(0, match.start() - 24):match.start()]
        if "معدل" in before or "نسب" in before or "تراكمي" in before:
            return value
    return None


def _explicit_branch(question: str) -> str | None:
    tokens = set(tokenize(_norm(question)))
    # Arabic conjunctions, prepositions and the definite article commonly
    # attach to a value in follow-ups (e.g. «للأدبي»).  Compare branch aliases
    # against safely de-cliticized token forms so the current constraint wins
    # regardless of that surface grammar.
    lexical_tokens = set(tokens)
    pending = list(tokens)
    while pending:
        token = pending.pop()
        for prefix in ("و", "ف", "ب", "ك", "ل", "ال"):
            if not token.startswith(prefix):
                continue
            remainder = token[len(prefix):]
            if len(remainder) < 3 or remainder in lexical_tokens:
                continue
            lexical_tokens.add(remainder)
            pending.append(remainder)
    for marker, canonical in _BRANCH_ALIASES:
        if _norm(marker) in lexical_tokens:
            return canonical
    return None


def _explicit_degree(question: str) -> str | None:
    text = _norm(question).lower()
    for marker, degree in _DEGREE_MARKERS:
        if _norm(marker).lower() in text:
            return degree
    return None


def _current_explicit_slots(question: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    rate = _explicit_rate(question)
    branch = _explicit_branch(question)
    degree = _explicit_degree(question)
    transfer_scope = _transfer_scope(question)
    if rate is not None:
        result["rate"] = rate
    if branch:
        result["branch"] = branch
    if degree:
        result["degree_level"] = degree
    if transfer_scope:
        result["transfer_scope"] = transfer_scope
    return result


def _same_academic_entity(left: Any, right: Any) -> bool:
    if _norm(left) == _norm(right):
        return True
    vocabulary = name_vocabulary.installed()
    left_canonical = vocabulary.resolve(left)
    right_canonical = vocabulary.resolve(right)
    return bool(
        left_canonical and right_canonical
        and left_canonical == right_canonical
    )


def _validated_entity_match(
    value: Any, validated_entities: dict[str, Any],
) -> str | None:
    """Match a model entity to a corpus-validated entity without guessing."""
    for role in _ACADEMIC_ENTITY_ROLES:
        candidate = _bounded(validated_entities.get(role), 240)
        if candidate and _same_academic_entity(candidate, value):
            return candidate
    program = name_vocabulary.installed().unique_program_in_scope(
        value,
        faculty=validated_entities.get("faculty"),
        degree=validated_entities.get("degree_level"),
    )
    candidate = _bounded(validated_entities.get("program"), 240)
    if program and candidate and _same_academic_entity(program, candidate):
        return candidate
    return None


def _semantic_threshold() -> float:
    try:
        return float(config.SEMANTIC_PLANNER_MIN_CONFIDENCE)
    except (AttributeError, TypeError, ValueError):
        return 0.82


def _record_semantic_override(
    semantic: dict[str, Any], *, field: str, before: Any, after: Any,
    source: str, reason: str, applied: bool,
) -> dict[str, Any]:
    """Record every post-model meaning change, including rejected attempts."""
    allowed = source in _ALLOWED_OVERRIDE_SOURCES
    if source in _LEGACY_OVERRIDE_SOURCES:
        allowed = False
    item = {
        "field": field,
        "from": before,
        "to": after,
        "source": source,
        "reason": reason,
        "allowed": allowed,
        "applied": bool(applied and allowed),
    }
    overrides = semantic.setdefault("semantic_overrides", [])
    if isinstance(overrides, list) and item not in overrides:
        overrides.append(item)
    return item


def _enforce_study_plan_link_semantics(
    semantic: dict[str, Any], *, question: str,
    deterministic_plan: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Keep an academic plan resource as a link claim, not an entity field.

    The semantic model may mention ``programs`` or ``documents`` merely
    because the sentence contains «برنامج/خطة».  Once the current wording is
    a validated academic-plan link request, those nouns describe the link's
    entity/resource and cannot replace ``link``.  Explicit additional requests
    (for example actual documents or a programme list) remain independent.
    """
    entities = _semantic_entities(semantic)
    semantic_program = _bounded(entities.get("program"), 240) or None
    deterministic = (
        dict(deterministic_plan)
        if isinstance(deterministic_plan, dict) else {}
    )
    deterministic_entities = (
        dict(deterministic.get("entities") or {})
        if isinstance(deterministic.get("entities"), dict) else {}
    )
    deterministic_program = _bounded(
        deterministic_entities.get("program"), 240,
    ) or next((
        _bounded(item.get("entity"), 240)
        for item in (deterministic.get("claims") or [])
        if isinstance(item, dict)
        and item.get("canonical_field") == "link"
        and item.get("resource_type") == "study_plan"
        and item.get("entity_kind") == "program"
        and item.get("entity")
    ), None)
    if deterministic_program:
        deterministic_program = name_vocabulary.installed().official_name_as(
            deterministic_program, "program",
        )
    resource_reference = bool(
        query_rewrite.is_study_plan_reference(question)
        and (semantic_program or deterministic_program)
    )
    if not (
        query_rewrite.is_academic_study_plan_request(question)
        or resource_reference
    ):
        return None
    normalized_question = _norm(question)
    # Once the current wording itself proves an academic-plan resource, link
    # is the requested field.  ``programs``/``documents`` returned by the
    # model describe nouns in the sentence, not a competing user request.
    # This invariant is intentionally name-agnostic and also covers course
    # plans where no programme entity can be resolved.

    explicit_program_list = any(
        marker in normalized_question
        for marker in ("برامج", "تخصصات", "مسارات", "اقسام")
    )
    explicit_documents = any(
        marker in normalized_question
        for marker in ("وثايق", "اوراق", "مستندات")
    )
    # Additional claims survive only when their field is stated in the current
    # turn.  This prevents a semantic rewrite of «رابط خطتها؟» from carrying
    # the prior turn's rate/fee/requirements back into the new QueryPlan.
    # Singular «برنامج/تخصص» identifies the plan owner; only a plural marker is
    # an actual request for a programme list.
    current_fields = explicit_requested_fields(question)
    if not explicit_program_list:
        current_fields = [field for field in current_fields if field != "programs"]
    if not explicit_documents:
        current_fields = [field for field in current_fields if field != "documents"]
    fields = ["link", *(field for field in current_fields if field != "link")]
    fields = list(dict.fromkeys(fields))

    program = query_rewrite.resolve_study_plan_program(
        question,
        degree_level=str(entities.get("degree_level") or "bachelor"),
    )
    if program:
        entities["program"] = program

    existing_claims = [
        dict(item) for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
    ]
    link_template = next((
        item for item in existing_claims
        if item.get("canonical_field") == "link"
    ), {})
    existing_program = next((
        _bounded(item.get("entity"), 240)
        for item in existing_claims
        if item.get("entity")
    ), None)
    try:
        confidence = max(
            float(semantic.get("confidence") or 0.0),
            float(link_template.get("confidence") or 0.0),
        )
    except (TypeError, ValueError):
        confidence = 1.0
    bound_program = (
        program
        or deterministic_program
        or semantic_program
        or _bounded(link_template.get("entity"), 240)
        or existing_program
    )
    if bound_program:
        canonical = name_vocabulary.installed().official_name_as(
            bound_program, "program"
        )
        if canonical:
            bound_program = canonical
            entities["program"] = canonical
    entity_kind = query_rewrite.study_plan_entity_kind(
        question, program=bound_program,
    )
    resource_query = (
        f"رابط خطة {bound_program}"
        if bound_program else query_rewrite.canonicalize_study_plan_request(
            question
        )
    )
    link_claim = {
        "surface_text": _bounded(
            link_template.get("surface_text") or question, 500,
        ),
        "canonical_field": "link",
        "entity": bound_program,
        "resource_type": "study_plan",
        "entity_kind": entity_kind,
        "answer_type": "exact_link",
        "confidence": max(confidence, _semantic_threshold()),
        "refined_query": _bounded(
            resource_query,
            800,
        ),
    }
    retained_claims = [
        item for item in existing_claims
        if item.get("canonical_field") in fields
        and item.get("canonical_field") != "link"
    ]
    domains = list(dict.fromkeys(
        _DOMAIN_BY_FIELD[field]
        for field in fields
        if field in _DOMAIN_BY_FIELD
    ))
    operation = str(semantic.get("operation") or "lookup")
    if len(fields) == 1 and operation in {"list", "count", "exhaustiveness"}:
        operation = "lookup"

    changes = {
        "requested_fields": fields,
        "claims": [link_claim, *retained_claims],
        "entities": entities,
        "domains": domains or ["contacts"],
        "operation": operation,
        "expected_answer_type": (
            "exact_link" if fields == ["link"] else "multipart"
        ),
        "standalone_query": resource_query,
    }
    if resource_reference:
        changes["context_mode"] = "followup"
    changed: list[str] = []
    for field, value in changes.items():
        before = semantic.get(field)
        if before == value:
            continue
        reference_bound = bool(
            deterministic_program
            and query_rewrite.is_study_plan_reference(question)
        )
        _record_semantic_override(
            semantic,
            field=field,
            before=before,
            after=value,
            source=(
                "validated_active_reference"
                if reference_bound else "corpus_validation"
            ),
            reason=(
                "validated_recent_program_plan_reference"
                if reference_bound
                else "validated_academic_plan_resource_intent"
            ),
            applied=True,
        )
        semantic[field] = value
        changed.append(field)

    decision = semantic.get("effective_semantic_decision")
    if isinstance(decision, dict):
        decision.update({
            "operation": operation,
            "requested_fields": list(fields),
            "domains": list(changes["domains"]),
            "entity_roles": [
                role for role in _ACADEMIC_ENTITY_ROLES if entities.get(role)
            ],
            "expected_answer_type": changes["expected_answer_type"],
            "context_mode": str(
                semantic.get("context_mode") or "independent"
            ),
        })
    return {
        "applied": bool(changed),
        "changed_fields": changed,
        "program": bound_program,
        "resource_type": "study_plan",
        "entity_kind": entity_kind,
        "reference_source": (
            "validated_deterministic_plan"
            if deterministic_program else None
        ),
    }


def _semantic_subject_is_grounded(semantic: dict[str, Any]) -> bool:
    contract = semantic.get("semantic_contract")
    return bool(
        isinstance(contract, dict)
        and (
            contract.get("action") in {
                "current", "current_canonical", "history", "model",
            }
            or contract.get("model_grounding_source") in {"current", "history"}
        )
    )


def _validated_model_academic_entities(
    parsed: dict[str, Any], effective: dict[str, Any], *, question: str,
) -> dict[str, Any]:
    """Merge raw roles into the normalized, contract-validated entity state.

    The normalized result is primary.  A rejected raw role may remove neither
    a different validated role nor scalar entities such as branch/rate.
    """
    effective_entities = _semantic_entities(effective)
    raw_entities = (
        dict(parsed.get("entities") or {})
        if isinstance(parsed.get("entities"), dict) else {}
    )
    result = dict(effective_entities)
    raw_roles = {
        role: _bounded(raw_entities.get(role), 240)
        for role in _ACADEMIC_ENTITY_ROLES
        if _bounded(raw_entities.get(role), 240)
    }
    vocabulary = name_vocabulary.installed()
    grounded_effective = _semantic_subject_is_grounded(effective)
    for role in ("faculty", "program"):
        effective_value = _bounded(effective_entities.get(role), 240)
        if not effective_value:
            continue
        canonical = vocabulary.official_name_as(effective_value, role)
        if canonical:
            result[role] = canonical
        elif not grounded_effective:
            result.pop(role, None)

    for role, raw_value in raw_roles.items():
        canonical = None
        effective_value = _bounded(effective_entities.get(role), 240)
        if role in {"faculty", "program"}:
            current = vocabulary.official_name_in_as(question, role)
            corpus = vocabulary.official_name_as(raw_value, role)
            if current and _same_academic_entity(current, raw_value):
                canonical = current
            elif corpus:
                canonical = corpus
            elif role == "program":
                canonical = vocabulary.unique_program_in_scope(
                    raw_value,
                    faculty=result.get("faculty"),
                    degree=result.get("degree_level"),
                )
        if (
            not canonical and effective_value and grounded_effective
            and _same_academic_entity(effective_value, raw_value)
        ):
            canonical = effective_value
        if canonical:
            result[role] = canonical
            if _norm(canonical) != _norm(raw_value):
                _record_semantic_override(
                    effective,
                    field=f"entities.{role}",
                    before=raw_value,
                    after=canonical,
                    source="corpus_validation",
                    reason="typed_academic_entity_canonicalization",
                    applied=True,
                )
    return result


def _valid_model_claims(
    parsed: dict[str, Any], effective: dict[str, Any], *,
    validated_entities: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    effective_claims = [
        item for item in (effective.get("claims") or [])
        if isinstance(item, dict)
    ]
    safe_entity_values = [
        str(value).strip()
        for key, value in (
            validated_entities or _semantic_entities(effective)
        ).items()
        if key in {"faculty", "program", "department", "person_role"}
        and str(value or "").strip()
    ]
    safe_entity_values.extend(
        str(item.get("entity")).strip()
        for item in effective_claims if item.get("entity")
    )
    safe_entity_values.extend(
        str(value).strip()
        for value in (effective.get("comparison_entities") or [])
        if str(value or "").strip()
    )
    result = []
    unused_effective = set(range(len(effective_claims)))
    for item in parsed.get("claims") or []:
        if not isinstance(item, dict):
            continue
        field = str(item.get("canonical_field") or "")
        if field not in _ALLOWED_FIELDS:
            continue
        try:
            confidence = float(item.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < _semantic_threshold():
            continue
        raw_entity = _bounded(item.get("entity"), 240) or None
        candidates = [
            (index, claim) for index, claim in enumerate(effective_claims)
            if index in unused_effective
            and str(claim.get("canonical_field") or "") == field
        ]
        matched_pair = next((
            (index, claim) for index, claim in candidates
            if raw_entity and claim.get("entity")
            and _same_academic_entity(claim.get("entity"), raw_entity)
        ), None)
        if matched_pair is None and candidates:
            matched_pair = candidates[0]
        if matched_pair is not None:
            unused_effective.discard(matched_pair[0])
            matched = matched_pair[1]
        else:
            matched = None
        safe_entity = None
        if raw_entity:
            safe_entity = _validated_entity_match(
                raw_entity, validated_entities
            ) or next((
                value for value in safe_entity_values
                if _same_academic_entity(value, raw_entity)
            ), None)
        elif isinstance(matched, dict):
            safe_entity = _bounded(matched.get("entity"), 240) or None
        raw_refined_query = _bounded(item.get("refined_query"), 800)
        raw_standalone_query = _bounded(parsed.get("standalone_query"), 800)
        if raw_entity and not safe_entity:
            raw_entity_norm = _norm(raw_entity)
            if raw_entity_norm in _norm(raw_refined_query):
                raw_refined_query = ""
            if raw_entity_norm in _norm(raw_standalone_query):
                raw_standalone_query = ""
        safe_query = (
            raw_refined_query
            or raw_standalone_query
            or (
                _bounded(matched.get("refined_query"), 800)
                if isinstance(matched, dict) else ""
            )
            or _bounded(item.get("surface_text"), 500)
            or None
        )
        result.append({
            "surface_text": _bounded(item.get("surface_text"), 500),
            "canonical_field": field,
            "entity": safe_entity,
            "answer_type": _bounded(item.get("answer_type"), 80) or "text",
            "refined_query": safe_query,
            "confidence": confidence,
        })
    return result


def _valid_effective_claims(
    effective: dict[str, Any], *, validated_entities: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate claims already normalized by the parser/contracts."""
    safe_entity_values = [
        str(value).strip()
        for key, value in validated_entities.items()
        if key in _ACADEMIC_ENTITY_ROLES and str(value or "").strip()
    ]
    safe_entity_values.extend(
        str(value).strip()
        for value in (effective.get("comparison_entities") or [])
        if str(value or "").strip()
    )
    result = []
    for item in effective.get("claims") or []:
        if not isinstance(item, dict):
            continue
        field = str(item.get("canonical_field") or "")
        if field not in _ALLOWED_FIELDS:
            continue
        semantic_entity = _bounded(item.get("entity"), 240) or None
        safe_entity = None
        if semantic_entity:
            safe_entity = _validated_entity_match(
                semantic_entity, validated_entities
            ) or next((
                value for value in safe_entity_values
                if _same_academic_entity(value, semantic_entity)
            ), None)
        try:
            confidence = float(
                item.get("confidence")
                if item.get("confidence") is not None
                else effective.get("confidence") or 0.0
            )
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < _semantic_threshold():
            continue
        refined_query = (
            _bounded(item.get("refined_query"), 800)
            or _bounded(effective.get("standalone_query"), 800)
            or _bounded(item.get("surface_text"), 500)
            or None
        )
        result.append({
            "surface_text": _bounded(item.get("surface_text"), 500),
            "canonical_field": field,
            "entity": safe_entity,
            "answer_type": _bounded(item.get("answer_type"), 80) or "text",
            "refined_query": refined_query,
            "confidence": confidence,
        })
    return result


def _raw_academic_roles_are_resolved(
    raw_model: dict[str, Any], validated_entities: dict[str, Any],
) -> bool:
    raw_entities = (
        dict(raw_model.get("entities") or {})
        if isinstance(raw_model.get("entities"), dict) else {}
    )
    return all(
        not raw_entities.get(role)
        or _validated_entity_match(raw_entities.get(role), validated_entities)
        for role in _ACADEMIC_ENTITY_ROLES
    )


def _expected_answer_semantics(
    operation: str, fields: list[str], claims: list[dict[str, Any]],
) -> str:
    distinct_fields = list(dict.fromkeys(fields))
    if operation == "compare":
        return "multipart" if len(distinct_fields) > 1 else "comparison"
    if operation == "procedure":
        return "ordered_steps"
    if operation == "count":
        return "number"
    if operation == "list":
        return "list"
    if operation == "eligibility":
        return "eligibility_or_list" if "programs" in distinct_fields else "eligibility"
    if operation == "exhaustiveness":
        return "boolean"
    if len(distinct_fields) > 1:
        return "multipart"
    if len(claims) == 1 and claims[0].get("answer_type"):
        return _bounded(claims[0]["answer_type"], 80)
    if operation == "explain":
        return "explanation"
    return "text"


def _closed_reading_reason(
    parsed: dict[str, Any], *, fields: list[str], domains: list[str],
    claims: list[dict[str, Any]], entities: dict[str, Any],
) -> str | None:
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < _semantic_threshold():
        return "below_semantic_threshold"
    if parsed.get("decision") != "planned" or parsed.get("needs_clarification"):
        return "not_a_resolved_planned_reading"
    if parsed.get("scope") not in _ALLOWED_SCOPES - {"ambiguous"}:
        return "invalid_or_ambiguous_scope"
    if parsed.get("answer_mode") not in _ALLOWED_ANSWER_MODES - {"clarify"}:
        return "invalid_or_clarifying_answer_mode"
    if parsed.get("context_mode") not in _ALLOWED_CONTEXT_MODES - {"ambiguous"}:
        return "invalid_or_ambiguous_context"
    operation = str(parsed.get("operation") or "")
    if operation not in _ALLOWED_OPERATIONS - {"clarify"}:
        return "invalid_operation"
    if (
        not fields
        or not domains
        or not claims
        or not _bounded(parsed.get("standalone_query"), 1200)
    ):
        return "partial_or_invalid_decision_components"
    if parsed.get("unresolved_clauses"):
        return "unresolved_clauses_in_resolved_reading"
    if not set(fields).issubset({item["canonical_field"] for item in claims}):
        return "requested_fields_claim_mismatch"
    if operation == "compare":
        compared = [
            _bounded(value, 240)
            for value in (parsed.get("comparison_entities") or [])
            if _bounded(value, 240)
        ]
        if len(compared) < 2 or len(claims) < 2:
            return "incomplete_comparison_matrix"
    if (
        operation in {"list", "count"}
        and set(fields) == {"programs"}
        and entities.get("program")
        and not entities.get("faculty")
    ):
        return "operation_entity_schema_conflict"
    return None


def _restore_explicit_current_turn_fields(
    *, question: str, fields: list[str], domains: list[str],
    claims: list[dict[str, Any]], deterministic_claims: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[dict[str, Any]], list[str]]:
    """Keep literal current-turn requests that a closed semantic decision dropped.

    The provider decision owns language meaning (assist mode), but current-turn
    priority forbids erasing a field the user's own wording states explicitly.
    Restoration therefore requires BOTH proofs — surface markers inside the
    current question text AND a deterministic claim parsed from this same turn
    — so history alone can never trigger it and nothing is ever invented here.
    Restored fields stay a strict addition: operation, standalone query, and
    entities of the accepted semantic decision remain untouched.
    """
    if not question or not deterministic_claims:
        return fields, domains, claims, []
    norm_question = _norm(question)
    if not norm_question:
        return fields, domains, claims, []
    deterministic_by_field: dict[str, dict[str, Any]] = {}
    for item in deterministic_claims:
        field_name = str(item.get("canonical_field") or "")
        if (
            field_name in _EXPLICIT_CURRENT_TURN_FIELD_MARKERS
            and field_name not in deterministic_by_field
        ):
            deterministic_by_field[field_name] = item
    merged_fields = list(fields)
    merged_domains = list(domains)
    merged_claims = list(claims)
    claim_fields = {
        str(item.get("canonical_field") or "") for item in merged_claims
    }
    restored: list[str] = []
    for field_name, markers in _EXPLICIT_CURRENT_TURN_FIELD_MARKERS.items():
        if field_name in set(merged_fields):
            continue
        deterministic_claim = deterministic_by_field.get(field_name)
        if deterministic_claim is None:
            continue
        if not any(
            _norm(marker) in norm_question for marker in markers
        ):
            continue
        merged_fields.append(field_name)
        domain = _DOMAIN_BY_FIELD.get(field_name)
        if domain and domain not in merged_domains:
            merged_domains.append(domain)
        if field_name not in claim_fields:
            merged_claims.append(dict(deterministic_claim))
            claim_fields.add(field_name)
        restored.append(field_name)
    return merged_fields, merged_domains, merged_claims, restored


def _deterministic_explicit_claims(
    deterministic_plan: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Claims the deterministic parser produced for THIS turn, verbatim.

    By the time slot reconciliation runs, ``semantic`` may already carry the
    planner's own claims, so the QueryPlan metadata is the only trustworthy
    source for “what the current-turn wording explicitly asked”.
    """
    plan = deterministic_plan if isinstance(deterministic_plan, dict) else {}
    pool: list[dict[str, Any]] = []
    for item in plan.get("claims") or []:
        if not isinstance(item, dict):
            continue
        field_name = str(item.get("canonical_field") or "")
        if field_name in _EXPLICIT_CURRENT_TURN_FIELD_MARKERS:
            pool.append(dict(item))
    return pool


def _dedupe_provider_claims(
    claims: Any,
) -> list[dict[str, Any]]:
    """Drop exact-duplicate provider claims (same field/entity/content).

    Provider variance occasionally emits the same claim twice; a duplicated
    matrix then satisfied the compare-coherence count and poisoned closure.
    """
    seen: set[tuple[str, str, str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in claims or []:
        if not isinstance(item, dict):
            continue
        key = (
            str(item.get("canonical_field") or ""),
            _norm(item.get("entity")),
            str(item.get("answer_type") or ""),
            _norm(item.get("refined_query"))[:120],
            _norm(item.get("surface_text"))[:120],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _sanitize_degenerate_provider_reading(
    raw_model: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Neutralize provider-variance readings that cannot mean what they say.

    A ``compare`` decision whose deduplicated claims share one field AND one
    entity has no comparison material at all — it once passed coherence purely
    because a duplicated claim counted twice, then drove retrieval/evidence
    into a hybrid state.  Per §33 architecture must absorb provider variance:
    such a reading is degraded to ``lookup``/``explain`` and its phantom
    comparison targets are dropped.  Genuine comparisons (two distinct
    entities or two distinct fields) pass untouched.
    """
    sanitized = dict(raw_model)
    sanitized["claims"] = _dedupe_provider_claims(raw_model.get("claims"))
    if str(raw_model.get("operation")) != "compare":
        return sanitized, False
    claims = sanitized["claims"]
    distinct_fields = {
        str(item.get("canonical_field") or "") for item in claims
    }
    distinct_entities = {
        _norm(item.get("entity"))
        for item in claims
        if item.get("entity")
    }
    if len(distinct_fields) >= 2 or len(distinct_entities) >= 2:
        return sanitized, False
    fallback = "lookup" if distinct_fields - {"general"} else "explain"
    sanitized["operation"] = fallback
    sanitized["comparison_entities"] = []
    return sanitized, True


def _apply_field_authority(
    semantic: dict[str, Any], *, raw_model: dict[str, Any], question: str = "",
    deterministic_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not raw_model:
        return {"source": "effective", "applied": False}
    try:
        confidence = float(raw_model.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    decision = str(raw_model.get("decision") or "")
    if (
        confidence < _semantic_threshold()
        or decision != "planned"
        or raw_model.get("needs_clarification")
    ):
        return {
            "source": "effective", "applied": False,
            "model_confidence": confidence,
        }

    validated_entities = _validated_model_academic_entities(
        raw_model, semantic, question=question,
    )
    # حارس تباين المزوّد (§33): قراءةٌ منحلة (مقارنة بلا مادّة/ادعاءات
    # مكررة) تُطبَّع هنا قبل أن تراها أي مسار، مع provenance واحد واضح.
    raw_model, degenerate_sanitized = _sanitize_degenerate_provider_reading(
        raw_model
    )
    if degenerate_sanitized:
        _record_semantic_override(
            semantic,
            field="operation",
            before="compare",
            after=str(raw_model.get("operation")),
            source="corpus_validation",
            reason=(
                "degenerate_provider_compare_reading_sanitized:"
                " duplicated/single-material claims"
            ),
            applied=True,
        )
    raw_fields = [
        str(value)
        for value in (raw_model.get("requested_fields") or [])
        if str(value) in _ALLOWED_FIELDS
    ]
    raw_claims = _valid_model_claims(
        raw_model, semantic, validated_entities=validated_entities,
    )
    raw_operation = str(raw_model.get("operation") or "")
    raw_domains = [
        str(value) for value in (raw_model.get("domains") or [])
        if str(value) in CANONICAL_DOMAINS
    ]
    normalized_fields = [
        str(value)
        for value in (semantic.get("requested_fields") or [])
        if str(value) in _ALLOWED_FIELDS
    ]
    normalized_domains = [
        str(value) for value in (semantic.get("domains") or [])
        if str(value) in CANONICAL_DOMAINS
    ]
    effective_claims = _valid_effective_claims(
        semantic, validated_entities=validated_entities,
    )
    # مصدر «الطلب الصريح لهذا الدور»: ادعاءات الخطة الحتمية أولاً لأن قاموس
    # semantic قد يكون حمل بالفعل قيم النموذج عند الوصول إلى هنا.
    explicit_deterministic_claims = (
        _deterministic_explicit_claims(deterministic_plan) or effective_claims
    )
    raw_claim_fields = {
        str(item.get("canonical_field") or "") for item in raw_claims
    }
    normalized_claims = (
        raw_claims
        if raw_claims and set(normalized_fields).issubset(raw_claim_fields)
        else effective_claims
    )
    normalized_operation = str(semantic.get("operation") or "")
    raw_context = str(raw_model.get("context_mode") or "")
    raw_query = _bounded(raw_model.get("standalone_query"), 1200)
    use_grounded_raw_language = bool(
        _semantic_subject_is_grounded(semantic)
        and _raw_academic_roles_are_resolved(raw_model, validated_entities)
    )
    normalized_context = str(semantic.get("context_mode") or "")
    normalized_query = _bounded(semantic.get("standalone_query"), 1200)
    if use_grounded_raw_language:
        if raw_context in _ALLOWED_CONTEXT_MODES - {"ambiguous"}:
            normalized_context = raw_context
        if raw_query:
            normalized_query = raw_query

    normalized_candidate = {
        "decision": str(semantic.get("decision") or decision),
        "scope": str(semantic.get("scope") or raw_model.get("scope") or ""),
        "answer_mode": str(
            semantic.get("answer_mode") or raw_model.get("answer_mode") or ""
        ),
        "confidence": semantic.get("confidence", confidence),
        "context_mode": normalized_context,
        "operation": normalized_operation,
        "standalone_query": normalized_query,
        "needs_clarification": bool(semantic.get("needs_clarification")),
        "unresolved_clauses": list(semantic.get("unresolved_clauses") or []),
        "comparison_entities": list(
            semantic.get("comparison_entities") or []
        ),
    }
    normalized_reason = _closed_reading_reason(
        normalized_candidate,
        fields=normalized_fields,
        domains=normalized_domains,
        claims=normalized_claims,
        entities=validated_entities,
    )
    raw_entity_values = [
        _bounded(value, 240)
        for role, value in (
            raw_model.get("entities") or {}
        ).items()
        if role in _ACADEMIC_ENTITY_ROLES
        and _bounded(value, 240)
        and not (
            validated_entities.get(role)
            and _same_academic_entity(value, validated_entities.get(role))
        )
    ] if isinstance(raw_model.get("entities"), dict) else []
    normalized_entity_dependency_failed = any(
        _norm(value) in _norm(normalized_query)
        or any(
            _norm(value) in _norm(claim.get("refined_query"))
            for claim in normalized_claims
        )
        for value in raw_entity_values
    )
    if normalized_entity_dependency_failed:
        normalized_reason = "unresolvable_academic_entity"

    raw_candidate_query = raw_query
    if not _raw_academic_roles_are_resolved(
        raw_model, validated_entities,
    ):
        raw_entities = (
            dict(raw_model.get("entities") or {})
            if isinstance(raw_model.get("entities"), dict) else {}
        )
        if any(
            _norm(raw_entities.get(role)) in _norm(raw_candidate_query)
            for role in _ACADEMIC_ENTITY_ROLES
            if raw_entities.get(role)
            and not (
                validated_entities.get(role)
                and _same_academic_entity(
                    raw_entities.get(role), validated_entities.get(role)
                )
            )
        ):
            raw_candidate_query = normalized_query or question
    raw_candidate = {
        "decision": decision,
        "scope": str(raw_model.get("scope") or ""),
        "answer_mode": str(raw_model.get("answer_mode") or ""),
        "confidence": confidence,
        "context_mode": raw_context,
        "operation": raw_operation,
        "standalone_query": raw_candidate_query,
        "needs_clarification": bool(raw_model.get("needs_clarification")),
        "unresolved_clauses": list(raw_model.get("unresolved_clauses") or []),
        "comparison_entities": list(
            semantic.get("comparison_entities")
            or raw_model.get("comparison_entities")
            or []
        ),
    }
    raw_reason = _closed_reading_reason(
        raw_candidate,
        fields=raw_fields,
        domains=raw_domains,
        claims=raw_claims,
        entities=validated_entities,
    )
    if normalized_entity_dependency_failed:
        raw_reason = "unresolvable_academic_entity"
    raw_decision_explicitly_complete = bool(
        raw_reason is None and "unresolved_clauses" in raw_model
    )
    closure_restored_fields: list[str] = []
    if raw_decision_explicitly_complete:
        # The provider decision owns language meaning when it is complete and
        # coherent.  Entities and queries have already passed corpus/current-
        # turn validation above, so choosing it as one unit is safer than a
        # hybrid of raw fields and a downstream deterministic interpretation.
        candidate = raw_candidate
        (
            candidate_fields,
            candidate_domains,
            candidate_claims,
            closure_restored_fields,
        ) = _restore_explicit_current_turn_fields(
            question=question,
            fields=raw_fields,
            domains=raw_domains,
            claims=raw_claims,
            deterministic_claims=explicit_deterministic_claims,
        )
        authority_basis = "validated_raw_semantic_decision"
    elif normalized_reason is None:
        # A normalized result is the compatibility path for provider output
        # that omitted a defaultable component or needed safe canonicalization.
        candidate = normalized_candidate
        (
            candidate_fields,
            candidate_domains,
            candidate_claims,
            closure_restored_fields,
        ) = _restore_explicit_current_turn_fields(
            question=question,
            fields=normalized_fields,
            domains=normalized_domains,
            claims=normalized_claims,
            deterministic_claims=explicit_deterministic_claims,
        )
        authority_basis = "normalized_validated_semantic_result"
    else:
        candidate = None
        candidate_fields = []
        candidate_domains = []
        candidate_claims = []
        authority_basis = None

    if candidate is not None:
        before = {
            key: semantic.get(key)
            for key in (
                "scope", "answer_mode", "context_mode", "operation",
                "requested_fields", "domains", "standalone_query",
            )
        }
        model_values = {
            "scope": str(candidate.get("scope")),
            "answer_mode": str(candidate.get("answer_mode")),
            "context_mode": str(candidate.get("context_mode")),
            "operation": str(candidate.get("operation")),
            "requested_fields": list(dict.fromkeys(candidate_fields)),
            "domains": list(dict.fromkeys(candidate_domains)),
            "standalone_query": _bounded(
                candidate.get("standalone_query"), 1200,
            ),
        }
        source_by_field = {
            "scope": "stale_history",
            "answer_mode": "old_query_plan_default",
            "context_mode": "legacy_deterministic_guess",
            "operation": "keyword_parser",
            "requested_fields": "keyword_parser",
            "domains": "keyword_parser",
            "standalone_query": "old_standalone_query",
        }
        for field, semantic_value in model_values.items():
            if before.get(field) != semantic_value:
                _record_semantic_override(
                    semantic,
                    field=field,
                    before=semantic_value,
                    after=before.get(field),
                    source=source_by_field[field],
                    reason="rejected_legacy_attempt_against_closed_semantic_decision",
                    applied=False,
                )
        semantic.update(model_values)
        semantic["claims"] = candidate_claims
        for field_name in closure_restored_fields:
            _record_semantic_override(
                semantic,
                field=f"requested_fields.{field_name}",
                before=None,
                after=field_name,
                source="current_explicit",
                reason="explicit_current_turn_field_survives_semantic_closure",
                applied=True,
            )
        semantic["entities"] = validated_entities
        semantic["comparison_entities"] = [
            _bounded(value, 240)
            for value in (candidate.get("comparison_entities") or [])[:6]
            if _bounded(value, 240)
        ]
        semantic["needs_clarification"] = False
        semantic["unresolved_clauses"] = []
        semantic["clarification_question"] = None
        expected = _expected_answer_semantics(
            model_values["operation"],
            model_values["requested_fields"],
            candidate_claims,
        )
        semantic["expected_answer_type"] = expected
        filters = dict(semantic.get("metadata_filters") or {})
        raw_entities = (
            dict(raw_model.get("entities") or {})
            if isinstance(raw_model.get("entities"), dict) else {}
        )
        if (
            any(raw_entities.get(role) for role in _ACADEMIC_ENTITY_ROLES)
            or any(
                validated_entities.get(role)
                for role in _ACADEMIC_ENTITY_ROLES
            )
        ):
            for role in _ACADEMIC_ENTITY_ROLES:
                filters.pop(role, None)
            for role in _ACADEMIC_ENTITY_ROLES:
                if validated_entities.get(role):
                    filters[role] = validated_entities[role]
        semantic["metadata_filters"] = filters
        semantic["effective_semantic_decision"] = {
            "version": "effective-semantic-decision-v1",
            "closed": True,
            "source": "semantic_model",
            "authority_basis": authority_basis,
            "scope": semantic["scope"],
            "answer_mode": semantic["answer_mode"],
            "context_mode": semantic["context_mode"],
            "operation": semantic["operation"],
            "requested_fields": list(semantic["requested_fields"]),
            "domains": list(semantic["domains"]),
            "entity_roles": [
                role for role in _ACADEMIC_ENTITY_ROLES
                if validated_entities.get(role)
            ],
            "expected_answer_type": expected,
            "needs_clarification": False,
        }
        return {
            "source": "semantic_model",
            "applied": any(before.get(key) != value for key, value in model_values.items()),
            "closure_applied": True,
            "closure_reason": authority_basis,
            "model_confidence": confidence,
            "effective_semantic_decision": dict(
                semantic["effective_semantic_decision"]
            ),
        }

    before_fields = list(semantic.get("requested_fields") or [])
    before_operation = str(semantic.get("operation") or "")
    salvage_fields = raw_fields or normalized_fields
    salvage_claims = raw_claims or normalized_claims
    (
        salvage_fields,
        salvage_domains,
        salvage_claims,
        salvage_restored_fields,
    ) = _restore_explicit_current_turn_fields(
        question=question,
        fields=salvage_fields,
        domains=raw_domains or normalized_domains,
        claims=salvage_claims,
        deterministic_claims=explicit_deterministic_claims,
    )
    for field_name in salvage_restored_fields:
        _record_semantic_override(
            semantic,
            field=f"requested_fields.{field_name}",
            before=None,
            after=field_name,
            source="current_explicit",
            reason="explicit_current_turn_field_survives_semantic_authority",
            applied=True,
        )
    salvage_operation = (
        raw_operation
        if raw_operation in _ALLOWED_OPERATIONS
        else normalized_operation
    )
    if salvage_fields:
        semantic["requested_fields"] = list(dict.fromkeys(salvage_fields))
    if salvage_claims:
        semantic["claims"] = salvage_claims
    if salvage_operation in _ALLOWED_OPERATIONS:
        semantic["operation"] = salvage_operation
    if salvage_domains:
        semantic["domains"] = list(dict.fromkeys(salvage_domains))
    semantic["entities"] = validated_entities
    semantic.pop("effective_semantic_decision", None)
    changed = (
        before_fields != list(semantic.get("requested_fields") or [])
        or (
            salvage_operation in _ALLOWED_OPERATIONS
            and before_operation != salvage_operation
        )
    )
    return {
        "source": "semantic_model",
        "applied": changed,
        "model_confidence": confidence,
        "closure_applied": False,
        "closure_reason": normalized_reason,
        "raw_fallback_reason": raw_reason,
        "previous_fields": before_fields,
        "effective_fields": list(semantic.get("requested_fields") or []),
        "previous_operation": before_operation,
        "effective_operation": str(semantic.get("operation") or ""),
    }


def _history_subject_is_model_grounded(semantic: dict[str, Any]) -> bool:
    contract = semantic.get("semantic_contract")
    return bool(
        isinstance(contract, dict)
        and (
            contract.get("action") == "history"
            or (
                contract.get("action") == "model"
                and contract.get("model_grounding_source") == "history"
            )
        )
    )


def _canonical_history_academic_value(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    vocabulary = name_vocabulary.installed()
    exact = vocabulary.resolve(text)
    if exact:
        return vocabulary.official_name(text) or exact
    contained = vocabulary.longest_name_in(text)
    if not contained:
        return None
    spellings = vocabulary.spellings_of(contained)
    return spellings[0] if spellings else contained


def _academic_history_anchor_is_valid(semantic: dict[str, Any]) -> bool:
    if not _history_subject_is_model_grounded(semantic):
        return True
    entities = _semantic_entities(semantic)
    values = [
        str(entities.get(key) or "").strip()
        for key in ("faculty", "program")
        if str(entities.get(key) or "").strip()
    ]
    values.extend(
        str(item.get("entity") or "").strip()
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict) and str(item.get("entity") or "").strip()
    )
    if not values:
        return True
    return all(_canonical_history_academic_value(value) for value in values)


def _strip_invalid_history_academic_anchor(semantic: dict[str, Any]) -> bool:
    if not _history_subject_is_model_grounded(semantic):
        return False
    entities = _semantic_entities(semantic)
    rejected = []
    accepted = []
    for key in ("faculty", "program"):
        value = str(entities.get(key) or "").strip()
        if not value:
            continue
        canonical = _canonical_history_academic_value(value)
        if canonical:
            entities[key] = canonical
            accepted.append(canonical)
        else:
            rejected.append(value)
            entities.pop(key, None)
    semantic["entities"] = entities
    for item in semantic.get("claims") or []:
        if isinstance(item, dict) and item.get("entity"):
            value = str(item["entity"])
            canonical = _canonical_history_academic_value(value)
            if canonical:
                item["entity"] = canonical
                accepted.append(canonical)
            else:
                rejected.append(value)
                item["entity"] = None
    filters = dict(semantic.get("metadata_filters") or {})
    for key in ("faculty", "program"):
        value = str(filters.get(key) or "").strip()
        if not value:
            continue
        canonical = _canonical_history_academic_value(value)
        if canonical:
            filters[key] = canonical
            accepted.append(canonical)
        else:
            rejected.append(value)
            filters.pop(key, None)
    semantic["metadata_filters"] = filters
    contract = semantic.get("semantic_contract")
    if isinstance(contract, dict) and not accepted:
        contract["action"] = "none"
        contract["model_subject_valid"] = False
        contract["subject_kind"] = None
    if rejected:
        semantic.setdefault("semantic_slot_contract", {})[
            "rejected_history_academic_anchor"
        ] = list(dict.fromkeys(rejected))
    return bool(rejected)


def _is_result_set_reference(question: str) -> bool:
    text = _norm(question)
    if (
        _RATE_REFERENCE_RE.search(text)
        or _DEGREE_REFERENCE_RE.search(text)
        or _CONSTRAINT_CHANGE_REFERENCE_RE.search(text)
        or query_rewrite.asks_if_prior_admission_options_are_exhaustive(
            question
        )
    ):
        return True
    tokens = set(tokenize(text))
    # ألفاظ المتابعة إحالةٌ قائمة بذاتها ولا تحتاج ضميراً صريحاً: «وين
    # باقي التخصصات؟» لا يحمل ضميراً لكنه لا يُفهم إلا بمجموعةٍ سابقة.
    if tokens & _RESULT_SET_CONTINUATION_TOKENS:
        return True
    return bool(
        tokens & (
            _RESULT_SET_COUNT_TOKENS
            | _RESULT_SET_EXHAUSTIVENESS_TOKENS
            | _RESULT_SET_DEMONSTRATIVE_TOKENS
        )
        and query_rewrite.has_reference_tokens(question)
    )


def _is_coverage_continuation(question: str) -> bool:
    """«وين الباقي؟» — طلبُ توسيعِ تغطيةِ المجموعة نفسها لا سؤالٌ جديد."""
    return bool(
        set(tokenize(_norm(question))) & _RESULT_SET_CONTINUATION_TOKENS
    )


def _active_result_set_from_summary(summary: Any) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        return None
    active = summary.get("active_result_set")
    if isinstance(active, dict) and str(active.get("field") or "") in {
        "programs", "faculties",
    }:
        return dict(active)
    legacy = summary.get("active_set")
    if isinstance(legacy, dict) and str(legacy.get("field") or "") in {
        "programs", "faculties",
    }:
        return {
            "field": legacy.get("field"),
            "entity": legacy.get("entity"),
            "entity_kind": legacy.get("entity_kind"),
            "filters": {
                key: value
                for key, value in {
                    "degree_level": legacy.get("degree_level"),
                }.items()
                if value not in (None, "")
            },
            "collection_semantics": legacy.get("collection_semantics") or "complete_set",
            "source": "legacy_active_set",
        }
    return None


def _active_result_set_validation(active: Any) -> tuple[bool, str | None]:
    """Validate structured collection state without interpreting language.

    Eligibility membership is authoritative only when it carries the canonical
    evaluator version.  Future collection kinds may join this protocol by
    emitting ``state_authority=validated_structured_result_set``; they still
    have to satisfy the common member/count/completeness invariants.
    """
    if not isinstance(active, dict):
        return False, "missing_structured_result_set"
    field = str(active.get("field") or "").strip()
    kind = str(active.get("kind") or "").strip()
    members = active.get("members")
    count = active.get("unique_count")
    completeness = active.get("completeness_verified")
    if not field or not kind:
        return False, "missing_result_set_identity"
    if not isinstance(members, list):
        return False, "missing_result_set_members"
    if not isinstance(count, int) or count != len(members):
        return False, "result_set_count_member_mismatch"
    if not isinstance(completeness, bool):
        return False, "missing_result_set_completeness"
    if kind == "eligible_programs":
        if field != "programs":
            return False, "eligible_result_set_field_mismatch"
        if active.get("evaluator_version") != ELIGIBILITY_EVALUATOR_VERSION:
            return False, "noncanonical_eligibility_evaluator"
        if active.get("state_authority") != "canonical_structured_evaluator":
            return False, "noncanonical_result_set_authority"
        if any(
            not isinstance(member, dict)
            or not str(member.get("program") or "").strip()
            for member in members
        ):
            return False, "invalid_eligibility_member"
        return True, None
    if active.get("state_authority") != "validated_structured_result_set":
        return False, "unsupported_result_set_authority"
    if any(not isinstance(member, (dict, str)) for member in members):
        return False, "invalid_result_set_member"
    return True, None


def _validated_active_result_set(active: Any) -> bool:
    return _active_result_set_validation(active)[0]


def _summary_continues_result_set(summary: Any) -> bool:
    """Use prior structured Semantic state as the discourse barrier.

    This deliberately does not inspect the wording of the prior user turn.  A
    follow-up whose own state says it operates on a collection may bridge an
    older active set even if a previous buggy turn failed to copy the payload.
    An independent or unrelated structured turn remains a hard barrier.
    """
    if not isinstance(summary, dict) or not summary:
        return False
    context_mode = str(summary.get("context_mode") or "")
    operation = str(summary.get("operation") or "")
    reference_target = str(summary.get("reference_target") or "")
    fields = {
        str(value) for value in (summary.get("requested_fields") or [])
        if str(value)
    }
    fields.update(
        str(item.get("canonical_field") or "")
        for item in (summary.get("claims") or [])
        if isinstance(item, dict) and str(item.get("canonical_field") or "")
    )
    return bool(
        context_mode in _RESULT_SET_REFERENCE_CONTEXTS
        and fields & {"programs", "faculties"}
        and (
            reference_target == "result_set"
            or operation in _RESULT_SET_OPERATIONS
        )
    )


def _latest_active_result_set(recent_dialogue: Any) -> dict[str, Any] | None:
    """أحدث مجموعة نتائج نشطة في الحوار القريب.

    كان الحاجز `break`: أول دور لا «يتابع» المجموعة يقطع المشي للخلف
    نهائياً، فسؤال متابعة واحد عام («كم عددهم؟» بحقول فارغة) يبتر السلسلة
    للأبد ويعود `no_active_result_set`. الحاجز الآن يتخطّى عدداً محدوداً
    من الأدوار المتخللة بدل قطع المشي، ويوسم النتيجة بأنها محمولة عبر
    فاصل حواري كي يبقى القرار مرئياً لمن يقرؤه.
    """
    interposed = 0
    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        summary = item.get("planning_summary") or {}
        active = _active_result_set_from_summary(summary)
        if active:
            active.setdefault("source_turn", "previous_user_turn")
            if interposed:
                active["carried_across_turns"] = interposed
            return active
        if not _summary_continues_result_set(summary):
            interposed += 1
            if interposed > config.RESULT_SET_MAX_INTERPOSED_TURNS:
                break
    return None


def _semantic_reference_confidence(semantic: dict[str, Any]) -> float:
    claim_scores = []
    for item in semantic.get("claims") or []:
        if not isinstance(item, dict):
            continue
        try:
            claim_scores.append(float(item.get("confidence") or 0.0))
        except (TypeError, ValueError):
            continue
    raw_confidence = (
        semantic.get("reference_confidence")
        if semantic.get("reference_target") == "result_set"
        else None
    )
    if raw_confidence in (None, ""):
        raw_confidence = semantic.get("confidence")
    if raw_confidence in (None, ""):
        raw_confidence = min(claim_scores) if claim_scores else 0.0
    try:
        overall = float(raw_confidence)
    except (TypeError, ValueError):
        overall = 0.0
    dimensions = semantic.get("confidence_by_dimension")
    if isinstance(dimensions, dict):
        scores = [overall]
        for key in ("context", "request"):
            try:
                scores.append(float(dimensions.get(key, overall)))
            except (TypeError, ValueError):
                scores.append(0.0)
        overall = min(scores)
    return max(0.0, min(1.0, overall))


def _semantic_result_set_reference(
    semantic: dict[str, Any], active: dict[str, Any] | None,
) -> tuple[bool, float]:
    confidence = _semantic_reference_confidence(semantic)
    operation = str(semantic.get("operation") or "")
    context_mode = str(semantic.get("context_mode") or "")
    fields = _requested_fields(semantic, include_general=True)
    active_field = str((active or {}).get("field") or "")
    field_matches = bool(
        active_field and active_field in fields
        or fields & {"programs", "faculties"}
    )
    explicit_target = semantic.get("reference_target") == "result_set"
    coherent_reference = bool(
        operation in _RESULT_SET_OPERATIONS
        and context_mode in _RESULT_SET_REFERENCE_CONTEXTS
        and field_matches
    )
    return bool(
        coherent_reference
        and confidence >= _semantic_threshold()
        and (explicit_target or context_mode in _RESULT_SET_REFERENCE_CONTEXTS)
    ), confidence


def _result_set_operation(
    question: str,
    fallback: str = "list",
    *,
    validated_active_set: bool = False,
) -> str:
    """Resolve a set operation without turning tokens into a semantic parser.

    A coherent high-confidence Semantic operation never reaches this helper.
    These bounded token shapes are a high-precision fallback only when no
    coherent Semantic collection reference was available; validated state
    proves the referent before the fallback may run.
    """
    tokens = set(tokenize(_norm(question)))
    if validated_active_set:
        if tokens & _RESULT_SET_COUNT_TOKENS:
            return "count"
        if (
            tokens & _RESULT_SET_EXHAUSTIVENESS_TOKENS
            or (
                tokens & _RESULT_SET_EXCLUSIVITY_TOKENS
                and tokens & _RESULT_SET_DEMONSTRATIVE_TOKENS
            )
            or query_rewrite.asks_if_prior_admission_options_are_exhaustive(
                question
            )
        ):
            return "exhaustiveness"
    if fallback in {"count", "exhaustiveness"}:
        return fallback
    return "list"


def _result_set_query(active: dict[str, Any], operation: str) -> str:
    field = str(active.get("field") or "programs")
    entity = str(active.get("entity") or "").strip()
    filters = dict(active.get("filters") or {})
    rate = filters.get("rate")
    branch = str(filters.get("branch") or "").strip()
    degree = str(filters.get("degree_level") or "").strip()
    if field == "programs" and (rate is not None or branch):
        if operation == "exhaustiveness":
            pieces = ["هل توجد تخصصات أخرى غير المجموعة الكاملة المناسبة"]
        else:
            pieces = [
                "عدد التخصصات" if operation == "count" else "التخصصات",
                "المناسبة",
            ]
        if rate is not None:
            pieces.append(f"لمعدل {float(rate):g}%")
        if branch:
            pieces.append(f"للفرع {branch}")
        if degree:
            pieces.append(f"في مرحلة {degree}")
        return " ".join(pieces)
    if field == "programs" and entity:
        if operation == "exhaustiveness":
            return f"هل توجد تخصصات أخرى غير المجموعة الكاملة في {entity}"
        return f"عدد تخصصات {entity}" if operation == "count" else f"تخصصات {entity}"
    return entity or field


def _apply_referenced_result_set(
    semantic: dict[str, Any], *, question: str, recent_dialogue: Any,
    explicit_slots: dict[str, Any],
) -> dict[str, Any] | None:
    active = _latest_active_result_set(recent_dialogue)
    semantic_reference, reference_confidence = (
        _semantic_result_set_reference(semantic, active)
    )
    lexical_reference = _is_result_set_reference(question)
    validation_ok, validation_reason = _active_result_set_validation(active)
    diagnostics = {
        # «متاحة» كانت تعني «قاموس» فقط، فتناقض سببَ الرفض المطبوع بجانبها.
        # صارت تعني «قابلة للاستعمال كمرجع»: لها هوية (حقل + نوع).
        "active_result_set_available": bool(
            isinstance(active, dict)
            and str(active.get("field") or "").strip()
            and str(active.get("kind") or "").strip()
        ),
        "active_result_set_present": isinstance(active, dict),
        "active_result_set_state_authority": (
            str(active.get("state_authority") or "") or None
            if isinstance(active, dict) else None
        ),
        "active_result_set_validation_ok": validation_ok,
        "active_result_set_validation_reason": validation_reason,
        "active_result_set_kind": (
            str(active.get("kind") or "") or None
            if isinstance(active, dict) else None
        ),
        "semantic_result_set_reference": semantic_reference,
        "semantic_reference_confidence": reference_confidence,
        "lexical_reference_signal": lexical_reference,
        "reference_binding_attempted": bool(
            isinstance(active, dict) and (semantic_reference or lexical_reference)
        ),
        "reference_binding_applied": False,
        "reference_binding_reason": None,
        "reference_binding_rejected_reason": None,
        "result_set_source_turn": (
            active.get("source_turn") if isinstance(active, dict) else None
        ),
        "result_set_reused": False,
        "result_set_recomputed": False,
        "result_set_invalidated_dimensions": [],
        "operation_on_result_set": None,
    }

    def reject(reason: str) -> None:
        diagnostics["reference_binding_rejected_reason"] = reason
        semantic["_result_set_binding_diagnostics"] = diagnostics

    def clarify_invalid_reference(reason: str) -> None:
        reject(reason)
        semantic["needs_clarification"] = True
        semantic["decision"] = "clarify"

    if not active:
        if semantic_reference or lexical_reference:
            diagnostics["reference_binding_attempted"] = True
            clarify_invalid_reference("no_active_result_set")
        else:
            semantic["_result_set_binding_diagnostics"] = diagnostics
        return None
    semantic_operation = str(semantic.get("operation") or "")
    # توسيعُ تغطيةِ قائمةٍ لا يحتاج أعضاءها المُحقَّقين: يحتاج هويتَها
    # وقيودَها كي يُعاد الاسترجاع أوسع. اشتراطُ الأعضاء هنا كان يحوّل
    # «وين باقي التخصصات؟» — وهو إخبارٌ بأن الاسترجاع كان ناقصاً — إلى
    # طلبِ استيضاح. العدُّ وحده يبقى مشروطاً بالأعضاء لأن الرقم منها.
    continuation = _is_coverage_continuation(question)
    identity_only = bool(
        isinstance(active, dict)
        and str(active.get("field") or "").strip()
        and str(active.get("kind") or "").strip()
    )
    coverage_binding = bool(
        continuation
        and identity_only
        and not validation_ok
        and validation_reason in {
            "missing_result_set_members",
            "result_set_count_member_mismatch",
            "missing_result_set_completeness",
        }
        and semantic_operation != "count"
    )
    if not validation_ok and not coverage_binding:
        clarify_invalid_reference(
            validation_reason or "invalid_active_result_set"
        )
        return None
    if not semantic_reference and not lexical_reference:
        reject("no_semantic_or_lexical_result_set_reference")
        return None
    semantic_contract = semantic.get("semantic_contract")
    current_subject = bool(
        isinstance(semantic_contract, dict)
        and (
            semantic_contract.get("action") == "current_canonical"
            or semantic_contract.get("model_grounding_source") == "current"
        )
    )
    if current_subject:
        semantic_entities = _semantic_entities(semantic)
        active_entity = str(active.get("entity") or "").strip()
        active_kind = str(active.get("entity_kind") or "").strip()
        for role in ("faculty", "program"):
            value = str(semantic_entities.get(role) or "").strip()
            if not value:
                continue
            if not (
                active_entity and active_kind == role
                and _same_academic_entity(active_entity, value)
            ):
                diagnostics["result_set_invalidated_dimensions"] = [role]
                reject("explicit_current_subject_replacement")
                return None
    operation = (
        semantic_operation
        if semantic_reference
        else _result_set_operation(
            question,
            semantic_operation or "list",
            validated_active_set=True,
        )
    )
    current_fields = _requested_fields(semantic, include_general=True)
    specific_fields = current_fields - {"general"}
    normalized_question = _norm(question)
    question_tokens = set(tokenize(normalized_question))
    constraint_result_set_reference = bool(
        _CONSTRAINT_CHANGE_REFERENCE_RE.search(normalized_question)
        or _RATE_REFERENCE_RE.search(normalized_question)
        or _DEGREE_REFERENCE_RE.search(normalized_question)
    )
    cutoff_markers = (
        "مفتاح", "مفاتيح", "تنسيق", "قبول", "نسبة", "نسب",
        "معدل", "معدلات", "حد ادنى", "الحد الادنى", "حدود قبول",
    )
    explicit_cutoff_request = bool(
        any(
            (
                _norm(marker) in normalized_question
                if " " in marker
                else _norm(marker) in question_tokens
            )
            for marker in cutoff_markers
        )
        and not constraint_result_set_reference
    )
    contextual_cutoff_noise = bool(
        specific_fields
        and specific_fields <= {
            "programs", "faculties", "admission_cutoff",
        }
        and not explicit_cutoff_request
    )
    if (
        specific_fields
        and not specific_fields <= {"programs", "faculties"}
        and not contextual_cutoff_noise
    ):
        reject("incompatible_current_requested_fields")
        return None
    field = str(active.get("field") or "")
    if field not in {"programs", "faculties"}:
        reject("unsupported_result_set_field")
        return None
    filters = dict(active.get("filters") or {})
    changed_constraints = []
    explicit_filter_updates = {
        key: value for key, value in explicit_slots.items()
        if key in {"rate", "branch", "degree_level", "transfer_scope"}
        and value not in (None, "")
    }
    for key, value in explicit_filter_updates.items():
        before = filters.get(key)
        if before not in (None, "") and before != value:
            changed_constraints.append(key)
        elif before in (None, ""):
            changed_constraints.append(key)
    filters.update(explicit_filter_updates)
    active = {**active, "filters": filters}
    if changed_constraints:
        for key in (
            "members", "unique_count", "completeness_verified", "strategy",
            "index_version", "access_scope_hash",
            "authorized_program_count", "evaluated_program_count",
            "conclusive_program_count", "unevaluated_program_count",
            "unevaluated_programs", "indeterminate_program_count",
            "indeterminate_programs", "provenance",
        ):
            active.pop(key, None)
        active["requires_recompute"] = True
        active["invalidated_by_current_constraints"] = list(dict.fromkeys(
            changed_constraints
        ))
    entity = str(active.get("entity") or "").strip() or None
    entity_kind = str(active.get("entity_kind") or "").strip() or None
    override_reason = (
        "semantic_reference_to_validated_result_set"
        if semantic_reference
        else "explicit_reference_to_active_result_set"
    )
    state_projection = {
        "context_mode": "followup",
        "operation": operation,
        "expected_answer_type": (
            "boolean" if operation == "exhaustiveness"
            else "number" if operation == "count" else "list"
        ),
        "requested_fields": [field],
        "domains": [_DOMAIN_BY_FIELD.get(field, field)],
    }
    for key, value in state_projection.items():
        old_value = semantic.get(key)
        if old_value != value:
            _record_semantic_override(
                semantic,
                field=key,
                before=old_value,
                after=value,
                source="validated_active_reference",
                reason=override_reason,
                applied=True,
            )
        semantic[key] = value
    semantic["needs_clarification"] = False
    semantic["decision"] = "planned"
    entities = _semantic_entities(semantic)
    for key in ("faculty", "program"):
        entities.pop(key, None)
    if entity and entity_kind in {"faculty", "program"}:
        entities[entity_kind] = entity
    for key in ("rate", "branch", "degree_level", "transfer_scope"):
        if filters.get(key) not in (None, ""):
            entities[key] = filters[key]
    semantic["entities"] = entities
    query = _result_set_query(active, operation)
    semantic["claims"] = [{
        "surface_text": question,
        "canonical_field": field,
        "entity": entity,
        "answer_type": (
            "boolean" if operation == "exhaustiveness"
            else "count" if operation == "count" else "list"
        ),
        "refined_query": query,
        "confidence": 1.0,
    }]
    semantic["standalone_query"] = query
    if coverage_binding:
        # لا أعضاء مُحقَّقين هنا؛ الربط هوية وقيود كي يُعاد الاسترجاع
        # أوسع على المجموعة نفسها. الوسم يمنع أي طبقة من ادّعاء اكتمالها.
        active["requires_recompute"] = True
        active["coverage_continuation"] = True
        active.pop("completeness_verified", None)
    diagnostics.update({
        "reference_binding_applied": True,
        "coverage_continuation": bool(coverage_binding),
        "reference_binding_reason": (
            "coverage_continuation_over_active_result_set"
            if coverage_binding
            else "high_confidence_semantic_result_set_reference"
            if semantic_reference
            else "high_precision_lexical_result_set_fallback"
        ),
        "reference_binding_rejected_reason": None,
        "result_set_invalidated_dimensions": list(dict.fromkeys(
            changed_constraints
        )),
        "operation_on_result_set": operation,
    })
    semantic["_result_set_binding_diagnostics"] = diagnostics
    return {
        **active,
        "source": "history_active_result_set",
        "operation": operation,
    }


def _annotate_active_result_set(
    semantic: dict[str, Any], *, explicit_slots: dict[str, Any],
    subject: str | None, role: str | None,
) -> dict[str, Any] | None:
    fields = _requested_fields(semantic, include_general=True)
    operation = str(semantic.get("operation") or "")
    if "programs" not in fields and "faculties" not in fields:
        return None
    field = "programs" if "programs" in fields else "faculties"
    if operation not in {"list", "count", "eligibility", "lookup"}:
        return None
    entities = _semantic_entities(semantic)
    filters = {}
    for key in ("rate", "branch", "degree_level"):
        value = explicit_slots.get(key)
        if value in (None, ""):
            value = entities.get(key)
        if value not in (None, ""):
            filters[key] = value
    if field == "programs" and "degree_level" not in filters and operation in {
        "list", "count", "eligibility",
    }:
        filters["degree_level"] = "bachelor"
        entities["degree_level"] = "bachelor"
        semantic["entities"] = entities
    entity = subject
    entity_kind = role
    if not entity:
        for key in ("faculty", "program"):
            if entities.get(key):
                entity = str(entities[key])
                entity_kind = key
                break
    if field == "programs" and operation == "lookup" and entity_kind == "program":
        return None
    collection_semantics = (
        "filtered_complete_set"
        if any(filters.get(key) not in (None, "") for key in ("rate", "branch"))
        else "complete_set" if entity else "open_set"
    )
    # كان الوصف يخرج بلا `kind` إطلاقاً، بينما التحقق يشترط `field`
    # **و**`kind` — فينتج التناقض المرصود حياً: `available: true` مع
    # `missing_result_set_identity`. الهوية تُصرَّح هنا، وتُصرَّح معها
    # سلطتُها: هذه حالة أعلنها المخطط ولم يتحقق منها عدّاد بنيوي بعد.
    return {
        "field": field,
        "kind": _result_set_kind(field, entity_kind),
        "state_authority": "planner_declared",
        "entity": entity,
        "entity_kind": entity_kind,
        "filters": filters,
        "members": None,
        "unique_count": None,
        "completeness_verified": False,
        "collection_semantics": collection_semantics,
        "source": "current_turn",
    }


def _result_set_kind(field: str, entity_kind: str | None) -> str:
    """اسم نوع المجموعة — مفتاح إعادة الحساب في عقد وقت التشغيل."""
    if field == "faculties":
        return "faculty_catalog"
    if field == "programs":
        return (
            "eligible_programs"
            if entity_kind == "rate" else "program_catalog"
        )
    return f"{field}_catalog"


def _history_dependencies(
    semantic: dict[str, Any], *, question: str, explicit_subject: str | None,
    referenced_result_set: dict[str, Any] | None,
) -> dict[str, bool]:
    fields = _requested_fields(semantic)
    operation = str(semantic.get("operation") or "lookup")
    reference = _has_reference_expression(question)
    semantic_followup = str(semantic.get("context_mode") or "") in {
        "followup", "correction", "assistant_reference",
    }
    degree_reference = bool(_DEGREE_REFERENCE_RE.search(_norm(question)))
    rate_reference = bool(_RATE_REFERENCE_RE.search(_norm(question)))
    if referenced_result_set:
        filters = dict(referenced_result_set.get("filters") or {})
        return {
            "entity": bool(referenced_result_set.get("entity")),
            "rate": filters.get("rate") not in (None, ""),
            "branch": filters.get("branch") not in (None, ""),
            "degree_level": filters.get("degree_level") not in (None, ""),
            "referenced_set": True,
        }
    return {
        "entity": not explicit_subject and reference,
        "rate": operation == "eligibility"
        and _explicit_rate(question) is None and semantic_followup
        and (rate_reference or (reference and not explicit_subject)),
        "branch": bool(fields & _ADMISSION_FIELDS)
        and _explicit_branch(question) is None and semantic_followup
        and reference and not explicit_subject,
        "degree_level": _explicit_degree(question) is None and semantic_followup
        and (degree_reference or (reference and not explicit_subject))
        and bool(fields & {"programs", "fee", "admission_cutoff"}),
        "referenced_set": False,
    }


def _safe_current_query(
    question: str, *, subject: str, role: str | None,
    semantic: dict[str, Any],
) -> str:
    fields = _requested_fields(semantic)
    operation = str(semantic.get("operation") or "lookup")
    entities = _semantic_entities(semantic)
    degree = str(entities.get("degree_level") or "").strip()
    degree_text = {
        "bachelor": " للبكالوريوس",
        "masters": " للماجستير",
        "phd": " للدكتوراه",
    }.get(degree, "")
    if fields == {"programs"}:
        if role == "program" and operation == "lookup":
            return f"معلومات عن برنامج {subject}"
        if role == "faculty" and operation == "count":
            return f"عدد تخصصات {subject}{degree_text}"
        if role == "faculty" and operation == "list":
            return f"تخصصات {subject}{degree_text}"
    return _bounded(f"{question} — {subject}", 1200)


def _set_subject_role(
    semantic: dict[str, Any], *, subject: str, role: str | None,
) -> None:
    entities = _semantic_entities(semantic)
    if role in {"faculty", "program"}:
        for key in ("faculty", "program"):
            entities.pop(key, None)
        entities[role] = subject
        semantic["entities"] = entities
        filters = dict(semantic.get("metadata_filters") or {})
        filters.pop("faculty", None)
        filters.pop("program", None)
        filters[role] = subject
        semantic["metadata_filters"] = filters
    else:
        for key in ("faculty", "program"):
            if entities.get(key):
                entities[key] = subject
                semantic["entities"] = entities
                break
    for claim in semantic.get("claims") or []:
        if isinstance(claim, dict) and claim.get("entity"):
            claim["entity"] = subject


def _restore_explicit_deterministic_program(
    semantic: dict[str, Any], *, question: str,
    deterministic_plan: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Keep one current-turn corpus programme when Semantic omits its entity.

    The semantic model owns language interpretation, but an ``assist`` result
    must not erase a programme that the deterministic parser read literally
    from the same user turn and the corpus vocabulary resolves uniquely.  The
    guard is deliberately narrow: one programme, one matching requested field,
    no comparison, and no competing semantic academic subject.
    """
    if not isinstance(deterministic_plan, dict):
        return None
    if str(semantic.get("operation") or "") == "compare":
        return None
    semantic_entities = _semantic_entities(semantic)
    if any(semantic_entities.get(role) for role in _ACADEMIC_ENTITY_ROLES):
        return None

    semantic_fields = _requested_fields(semantic, include_general=True)
    current_norm = _norm(question)
    deterministic_claims = [
        item
        for item in (deterministic_plan.get("claims") or [])
        if isinstance(item, dict)
        and str(item.get("canonical_field") or "") in semantic_fields
        and str(item.get("entity") or "").strip()
        and _norm(item.get("entity")) in current_norm
    ]
    grounded_entities = list(dict.fromkeys(
        str(item["entity"]).strip() for item in deterministic_claims
    ))
    if len(grounded_entities) != 1:
        return None

    deterministic_entities = dict(deterministic_plan.get("entities") or {})
    degree = (
        _explicit_degree(question)
        or deterministic_entities.get("degree_level")
        or "bachelor"
    )
    program = _unique_program_in_user_text(
        question, degree_level=str(degree),
    )
    if not program:
        fragment_surfaces = [grounded_entities[0]]
        grounded_tokens = _norm(grounded_entities[0]).split()
        if len(grounded_tokens) == 1 and not grounded_tokens[0].startswith("ال"):
            fragment_surfaces.append("ال" + grounded_tokens[0])
        program = next((
            resolved
            for surface in fragment_surfaces
            if (
                resolved := name_vocabulary.installed()
                .unique_program_fragment_in_scope(
                    surface,
                    faculty=deterministic_entities.get("faculty"),
                    degree=str(degree),
                )
            )
        ), None)
    if not program:
        return None

    before_operation = str(semantic.get("operation") or "lookup")
    semantic_entities["program"] = program
    semantic["entities"] = semantic_entities
    for claim in semantic.get("claims") or []:
        if not isinstance(claim, dict) or claim.get("entity"):
            continue
        if str(claim.get("canonical_field") or "") in semantic_fields:
            claim["entity"] = program

    filters = dict(semantic.get("metadata_filters") or {})
    filters.pop("faculty", None)
    filters["program"] = program
    semantic["metadata_filters"] = filters

    eligibility = bool(
        deterministic_plan.get("expected_answer_type")
        == "eligibility_or_list"
        and "admission_cutoff" in semantic_fields
        and _explicit_rate(question) is not None
    )
    if eligibility:
        semantic["operation"] = "eligibility"
        semantic["expected_answer_type"] = "eligibility_or_list"

    decision = semantic.get("effective_semantic_decision")
    if isinstance(decision, dict):
        roles = list(decision.get("entity_roles") or [])
        if "program" not in roles:
            roles.append("program")
        decision["entity_roles"] = roles
        if eligibility:
            decision["operation"] = "eligibility"
            decision["expected_answer_type"] = "eligibility_or_list"

    _record_semantic_override(
        semantic,
        field="entities.program",
        before=None,
        after=program,
        source="corpus_validation",
        reason="current_turn_deterministic_program_uniquely_resolved",
        applied=True,
    )
    if eligibility and before_operation != "eligibility":
        _record_semantic_override(
            semantic,
            field="operation",
            before=before_operation,
            after="eligibility",
            source="current_explicit",
            reason="explicit_rate_and_named_program_eligibility",
            applied=True,
        )
    return {
        "program": program,
        "source_entity": grounded_entities[0],
        "eligibility_operation_restored": eligibility,
    }


def reconcile_semantic_slots(
    semantic: dict[str, Any], *, question: str,
    raw_model: dict[str, Any] | None = None, recent_dialogue: Any = None,
    deterministic_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return semantic
    field_authority = _apply_field_authority(
        semantic, raw_model=raw_model or {}, question=question,
        deterministic_plan=deterministic_plan,
    )
    study_plan_link_contract = _enforce_study_plan_link_semantics(
        semantic,
        question=question,
        deterministic_plan=deterministic_plan,
    )
    closure_applied = bool(field_authority.get("closure_applied"))
    _strip_invalid_history_academic_anchor(semantic)
    explicit_slots = _current_explicit_slots(question)
    entities = _semantic_entities(semantic)
    before_explicit_slots = {
        key: entities.get(key)
        for key in ("rate", "branch", "degree_level", "transfer_scope")
    }
    entities.update(explicit_slots)
    semantic["entities"] = entities
    for slot, value in explicit_slots.items():
        if before_explicit_slots.get(slot) != value:
            _record_semantic_override(
                semantic,
                field=f"entities.{slot}",
                before=before_explicit_slots.get(slot),
                after=value,
                source="current_explicit",
                reason="literal_value_in_current_user_turn",
                applied=True,
            )
    deterministic_program_recovery = _restore_explicit_deterministic_program(
        semantic,
        question=question,
        deterministic_plan=deterministic_plan,
    )
    previous_user_turns = [
        str(item.get("text") or "").strip()
        for item in (recent_dialogue or [])
        if isinstance(item, dict)
        and item.get("role") == "user"
        and str(item.get("text") or "").strip()
    ]
    inherited_scope = inherited_outside_scope(
        question=question,
        previous_user_turns=previous_user_turns,
        context_mode=str(semantic.get("context_mode") or "independent"),
    )
    if inherited_scope and semantic.get("scope") != inherited_scope:
        old_scope = semantic.get("scope")
        _record_semantic_override(
            semantic,
            field="scope",
            before=old_scope,
            after=inherited_scope,
            source="validated_active_reference",
            reason="corpus_validated_foreign_institution_continuation",
            applied=True,
        )
        semantic["scope"] = inherited_scope
        decision = semantic.get("effective_semantic_decision")
        if isinstance(decision, dict):
            decision["scope"] = inherited_scope
    referenced_result_set = _apply_referenced_result_set(
        semantic, question=question, recent_dialogue=recent_dialogue or [],
        explicit_slots=explicit_slots,
    )
    result_set_binding = semantic.pop(
        "_result_set_binding_diagnostics", {}
    )
    semantic_entities = _semantic_entities(semantic)
    semantic_roles = [
        key for key in ("faculty", "program")
        if semantic_entities.get(key)
    ]
    validated_plan_program = (
        str(study_plan_link_contract.get("program") or "").strip()
        if isinstance(study_plan_link_contract, dict) else ""
    )
    recovered_program = (
        str(deterministic_program_recovery.get("program") or "").strip()
        if isinstance(deterministic_program_recovery, dict) else ""
    )
    if recovered_program:
        # The recovery above is already constrained to one programme named in
        # the current turn and uniquely resolved through the installed corpus
        # vocabulary.  Re-running the looser role/subject heuristics here used
        # to discard that validated identity (notably «طب» -> «الطب البشري»)
        # before QueryPlan projection.
        role = "program"
        role_source = "corpus_validated_deterministic_program"
        observed_subject = recovered_program
    elif validated_plan_program:
        role = "program"
        role_source = "corpus_study_plan_resource"
        observed_subject = validated_plan_program
    elif closure_applied and len(semantic_roles) == 1:
        role = semantic_roles[0]
        role_source = "semantic_model"
        observed_subject = _current_subject(question, role=role)
    else:
        role, role_source = _role_hint(question)
        observed_subject = _current_subject(question, role=role)
    comparison_mode = str(semantic.get("operation") or "") == "compare"
    subject = None if comparison_mode else (
        semantic_entities.get(role) if closure_applied and role else observed_subject
    )
    operation_correction = None
    if (
        not closure_applied
        and subject
        and role == "program"
        and _requested_fields(semantic) == {"programs"}
        and str(semantic.get("operation") or "") in {"list", "count"}
        and _PROGRAM_DEFINITION_RE.search(_norm(question))
    ):
        operation_correction = {
            "from": str(semantic.get("operation") or ""),
            "to": "lookup",
            "source": "current_singular_program_wording",
        }
        semantic["operation"] = "lookup"
    if subject:
        _set_subject_role(semantic, subject=subject, role=role)
    dependencies = _history_dependencies(
        semantic,
        question=question,
        explicit_subject=observed_subject,
        referenced_result_set=referenced_result_set,
    )
    self_contained = not any(dependencies.values())
    if observed_subject and self_contained and not closure_applied:
        semantic["context_mode"] = "independent"
        if subject:
            semantic["standalone_query"] = _safe_current_query(
                question, subject=subject, role=role, semantic=semantic,
            )
            for claim in semantic.get("claims") or []:
                if isinstance(claim, dict):
                    claim["refined_query"] = semantic["standalone_query"]
        elif comparison_mode:
            semantic["standalone_query"] = _bounded(question, 1200)
    active_result_set = referenced_result_set or _annotate_active_result_set(
        semantic, explicit_slots=explicit_slots, subject=subject, role=role,
    )
    slot_sources = {key: "current_explicit" for key in explicit_slots}
    if referenced_result_set:
        for key, value in dict(referenced_result_set.get("filters") or {}).items():
            if key in {"rate", "branch", "degree_level"} and value not in (None, ""):
                slot_sources.setdefault(key, "referenced_result_set")
    scalar_provenance: dict[str, dict[str, Any]] = {}
    referenced_filters = (
        dict(referenced_result_set.get("filters") or {})
        if isinstance(referenced_result_set, dict) else {}
    )
    active_filters = (
        dict(active_result_set.get("filters") or {})
        if isinstance(active_result_set, dict) else {}
    )
    effective_entities = _semantic_entities(semantic)
    for slot in ("rate", "branch", "degree_level", "transfer_scope"):
        if slot in explicit_slots:
            source = "current_explicit"
            source_turn = "current"
            value = explicit_slots[slot]
        elif referenced_filters.get(slot) not in (None, ""):
            source = "active_result_set"
            source_turn = str(
                (referenced_result_set or {}).get("source_turn")
                or "previous_user_turn"
            )
            value = referenced_filters[slot]
        elif dependencies.get(slot, False) and effective_entities.get(slot) not in (None, ""):
            source = "validated_semantic_history_dependency"
            source_turn = "previous_user_turn"
            value = effective_entities.get(slot)
        elif active_filters.get(slot) not in (None, ""):
            source = "structured_exact_set"
            source_turn = "current"
            value = active_filters[slot]
        else:
            source = "none"
            source_turn = None
            value = None
        scalar_provenance[slot] = {
            "value": value,
            "source": source,
            "source_turn": source_turn,
        }
    existing_contract = semantic.get("semantic_slot_contract")
    contract = dict(existing_contract) if isinstance(existing_contract, dict) else {}
    contract.update({
        "version": "semantic-slot-contract-v2",
        "explicit_current_subject": bool(observed_subject),
        "observed_current_subject": observed_subject,
        "subject": subject,
        "role_hint": role,
        "role_source": role_source,
        "entity_role_resolution": (
            {
                "role": role,
                "source": role_source,
                "typed_official_name": subject,
            }
            if subject and role in {"faculty", "program"}
            else None
        ),
        "current_explicit_slots": explicit_slots,
        "slot_sources": slot_sources,
        "scalar_provenance": scalar_provenance,
        "history_dependency": dependencies,
        "self_contained": self_contained,
        "field_authority": field_authority,
        "operation_correction": operation_correction,
        "deterministic_program_recovery": deterministic_program_recovery,
        "result_set_binding": dict(result_set_binding),
        **dict(result_set_binding),
    })
    if study_plan_link_contract is not None:
        contract["study_plan_link"] = study_plan_link_contract
    clarification_requested = bool(
        semantic.get("needs_clarification")
        or semantic.get("decision") == "clarify"
    )
    unresolved = bool(semantic.get("unresolved_clauses"))
    if clarification_requested and not unresolved and semantic.get("claims"):
        if observed_subject and subject:
            contract["clarification_resolution_proof"] = {
                "kind": "resolved_current_entity",
                "source": "corpus_validation",
            }
        elif referenced_result_set:
            contract["clarification_resolution_proof"] = {
                "kind": "resolved_active_result_set",
                "source": "validated_active_reference",
            }
        elif explicit_slots:
            contract["clarification_resolution_proof"] = {
                "kind": "resolved_slot_dependency",
                "source": "current_explicit",
            }
    if active_result_set:
        contract["active_result_set"] = active_result_set
    if referenced_result_set:
        contract["referenced_result_set"] = referenced_result_set
    semantic["semantic_slot_contract"] = contract
    set_contract = semantic.get("semantic_set_contract")
    if (
        isinstance(set_contract, dict)
        and not (_requested_fields(semantic, include_general=True) & {"programs", "faculties"})
    ):
        set_contract.pop("active_set", None)
    return semantic


def _semantic_role(semantic: dict[str, Any]) -> tuple[str | None, str | None]:
    contract = semantic.get("semantic_slot_contract")
    if isinstance(contract, dict):
        subject = str(contract.get("subject") or "").strip() or None
        role = str(contract.get("role_hint") or "").strip() or None
        return role, subject
    return None, None


def _dependencies(semantic: dict[str, Any]) -> dict[str, bool]:
    contract = semantic.get("semantic_slot_contract")
    if not isinstance(contract, dict):
        return {}
    value = contract.get("history_dependency")
    return dict(value) if isinstance(value, dict) else {}


def _slot_contract(semantic: dict[str, Any]) -> dict[str, Any]:
    value = semantic.get("semantic_slot_contract")
    return dict(value) if isinstance(value, dict) else {}


def _project_semantic_claims(plan: Any, semantic: dict[str, Any]) -> None:
    contract = _slot_contract(semantic)
    authority = contract.get("field_authority")
    if not isinstance(authority, dict) or authority.get("source") != "semantic_model":
        return
    semantic_claims = [
        item for item in (semantic.get("claims") or []) if isinstance(item, dict)
    ]
    if not semantic_claims:
        return
    entities = dict(getattr(plan, "entities", {}) or {})
    scope = {
        "degree_level": entities.get("degree_level"),
        "branch": entities.get("branch"),
        "rate": entities.get("rate"),
        "transfer_scope": entities.get("transfer_scope"),
    }
    projected = []
    for index, item in enumerate(semantic_claims, 1):
        field = str(item.get("canonical_field") or "")
        if field not in _ALLOWED_FIELDS:
            continue
        try:
            confidence = float(item.get("confidence") or 0.9)
        except (TypeError, ValueError):
            confidence = 0.9
        projected.append(ClaimRequirement(
            claim_id=f"claim_{index}",
            surface_text=_bounded(
                item.get("surface_text") or getattr(plan, "original_question", ""), 500,
            ),
            canonical_field=field,
            entity=_bounded(item.get("entity"), 240) or None,
            scope=dict(scope),
            answer_type=_bounded(item.get("answer_type"), 80) or "text",
            time_state="indexed",
            retrieval_query=_bounded(
                item.get("refined_query") or semantic.get("standalone_query")
                or getattr(plan, "original_question", ""), 600,
            ),
            resolution_source="semantic_slot_contract",
            confidence=confidence,
            resource_type=_bounded(item.get("resource_type"), 80) or None,
            entity_kind=_bounded(item.get("entity_kind"), 80) or None,
        ))
    if not projected:
        return
    plan.claims = projected
    fields = list(dict.fromkeys(
        str(value) for value in (semantic.get("requested_fields") or [])
        if str(value) in _ALLOWED_FIELDS
    ))
    domains = [
        str(value) for value in (semantic.get("domains") or []) if str(value)
    ]
    if not domains:
        domains = list(dict.fromkeys(
            _DOMAIN_BY_FIELD[field] for field in fields if field in _DOMAIN_BY_FIELD
        ))
    if domains:
        plan.domains = domains
    plan.intent = plan.domains[0] if len(plan.domains) == 1 else "compound"
    plan.is_compound = len(fields) > 1 or len(projected) > 1
    if len(projected) == 1:
        plan.expected_answer_type = projected[0].answer_type


def _clear_stale_plan_slots(plan: Any, frame: Any, semantic: dict[str, Any]) -> None:
    legacy_expected_answer_type = getattr(plan, "expected_answer_type", None)
    role, subject = _semantic_role(semantic)
    dependencies = _dependencies(semantic)
    contract = _slot_contract(semantic)
    authority = contract.get("field_authority")
    closure_applied = bool(
        isinstance(authority, dict) and authority.get("closure_applied")
    )
    explicit_slots = dict(contract.get("current_explicit_slots") or {})
    slot_sources = dict(contract.get("slot_sources") or {})
    referenced = contract.get("referenced_result_set")
    current_entities = _semantic_entities(semantic)
    fields = _requested_fields(semantic)
    operation = str(semantic.get("operation") or "lookup")
    entities = dict(getattr(plan, "entities", {}) or {})
    semantic_contract = semantic.get("semantic_contract")
    rejected_history = (
        isinstance(semantic_contract, dict) and semantic_contract.get("action") == "none"
    )
    if subject and role in {"faculty", "program"}:
        entities.pop("faculty", None)
        entities.pop("program", None)
        entities[role] = subject
    elif not subject and rejected_history and not closure_applied:
        entities.pop("faculty", None)
        entities.pop("program", None)
    referenced_filters = (
        dict(referenced.get("filters") or {}) if isinstance(referenced, dict) else {}
    )
    scalar_slots = (
        ("rate", "rate"),
        ("branch", "branch"),
        ("degree_level", "degree_level"),
        ("transfer_scope", "transfer_scope"),
    )
    for slot, dependency_key in scalar_slots:
        if slot in explicit_slots:
            entities[slot] = explicit_slots[slot]
        elif slot_sources.get(slot) == "referenced_result_set":
            entities[slot] = referenced_filters.get(slot)
        elif dependencies.get(dependency_key, False):
            if entities.get(slot) in (None, "") and current_entities.get(slot) not in (None, ""):
                entities[slot] = current_entities.get(slot)
        else:
            entities[slot] = None
    if not (fields & _ADMISSION_FIELDS) and operation != "eligibility":
        entities["rate_type"] = None
    if fields == {"programs"}:
        entities["topic"] = "تخصصات"
    elif fields == {"fee"}:
        entities["topic"] = "رسوم"
    elif fields & _ADMISSION_FIELDS:
        entities["topic"] = "قبول"
    plan.entities = entities
    if frame is not None:
        for slot in ("rate", "branch", "degree_level", "transfer_scope"):
            if hasattr(frame, slot):
                setattr(frame, slot, entities.get(slot))
        if subject:
            if hasattr(frame, "reference"):
                frame.reference = subject
            if hasattr(frame, "active_topic"):
                frame.active_topic = subject
    _project_semantic_claims(plan, semantic)
    for claim in getattr(plan, "claims", []) or []:
        scope = dict(getattr(claim, "scope", {}) or {})
        for slot, dependency_key in scalar_slots:
            if slot in explicit_slots:
                scope[slot] = explicit_slots[slot]
            elif slot_sources.get(slot) == "referenced_result_set":
                scope[slot] = referenced_filters.get(slot)
            elif dependencies.get(dependency_key, False):
                if scope.get(slot) in (None, "") and entities.get(slot) not in (None, ""):
                    scope[slot] = entities.get(slot)
            else:
                scope[slot] = None
        claim.scope = scope
        if subject:
            claim.entity = subject
        elif rejected_history and claim.entity and not closure_applied:
            claim.entity = None
    if subject and role in {"faculty", "program"}:
        filters = dict(getattr(plan, "semantic_metadata_filters", {}) or {})
        filters.pop("faculty", None)
        filters.pop("program", None)
        filters[role] = subject
        plan.semantic_metadata_filters = filters
    elif rejected_history and not closure_applied:
        filters = dict(getattr(plan, "semantic_metadata_filters", {}) or {})
        filters.pop("faculty", None)
        filters.pop("program", None)
        plan.semantic_metadata_filters = filters
    if isinstance(referenced, dict):
        safe_query = _result_set_query(
            referenced, str(referenced.get("operation") or operation)
        )
        plan.standalone_query = safe_query
        for claim in getattr(plan, "claims", []) or []:
            claim.retrieval_query = safe_query[:600]
        plan.context_mode = "followup"
        plan.is_followup = True
        if frame is not None:
            frame.context_mode = "followup"
            frame.followup = True
    elif closure_applied:
        semantic_query = _bounded(
            semantic.get("standalone_query")
            or getattr(plan, "original_question", ""),
            1200,
        )
        semantic_context = str(semantic.get("context_mode") or "independent")
        if getattr(plan, "standalone_query", None) != semantic_query:
            _record_semantic_override(
                semantic,
                field="standalone_query",
                before=semantic_query,
                after=getattr(plan, "standalone_query", None),
                source="old_standalone_query",
                reason="blocked_query_plan_reinterpretation",
                applied=False,
            )
        if getattr(plan, "context_mode", None) != semantic_context:
            _record_semantic_override(
                semantic,
                field="context_mode",
                before=semantic_context,
                after=getattr(plan, "context_mode", None),
                source="legacy_deterministic_guess",
                reason="blocked_query_plan_context_reinterpretation",
                applied=False,
            )
        plan.standalone_query = semantic_query
        plan.context_mode = semantic_context
        plan.is_followup = semantic_context in {
            "followup", "correction", "assistant_reference",
        }
        plan.is_ambiguous = False
        plan.requires_clarification = False
        plan.unresolved_clauses = list(semantic.get("unresolved_clauses") or [])
        if frame is not None:
            frame.context_mode = semantic_context
            frame.followup = plan.is_followup
            frame.ambiguous = False
            frame.requested_fields = list(dict.fromkeys(
                str(value) for value in (semantic.get("requested_fields") or [])
                if str(value) in _ALLOWED_FIELDS
            ))
            frame.domains = list(dict.fromkeys(
                str(value) for value in (semantic.get("domains") or [])
                if str(value) in CANONICAL_DOMAINS
            ))
            frame.intent = (
                frame.domains[0] if len(frame.domains) == 1 else "compound"
            )
    elif subject and contract.get("self_contained"):
        safe_query = _safe_current_query(
            str(getattr(plan, "original_question", "") or ""),
            subject=subject, role=role, semantic=semantic,
        )
        plan.standalone_query = safe_query
        for claim in getattr(plan, "claims", []) or []:
            claim.retrieval_query = safe_query[:600]
        plan.context_mode = "independent"
        plan.is_followup = False
        if frame is not None:
            frame.context_mode = "independent"
            frame.followup = False
    if operation == "count":
        plan.is_list_question = False
        plan.expected_answer_type = "number"
    elif operation == "list":
        plan.is_list_question = True
        plan.expected_answer_type = "list"
    else:
        semantic_claims = [
            item for item in (semantic.get("claims") or []) if isinstance(item, dict)
        ]
        if len(semantic_claims) == 1 and semantic_claims[0].get("answer_type"):
            plan.expected_answer_type = str(semantic_claims[0]["answer_type"])
    if closure_applied:
        semantic_expected = str(
            semantic.get("expected_answer_type")
            or _expected_answer_semantics(
                operation,
                list(semantic.get("requested_fields") or []),
                [
                    item for item in (semantic.get("claims") or [])
                    if isinstance(item, dict)
                ],
            )
        )
        if legacy_expected_answer_type != semantic_expected:
            _record_semantic_override(
                semantic,
                field="expected_answer_type",
                before=semantic_expected,
                after=legacy_expected_answer_type,
                source="old_query_plan_default",
                reason="blocked_query_plan_answer_semantics_reinterpretation",
                applied=False,
            )
        plan.expected_answer_type = semantic_expected
        plan.is_list_question = operation == "list"
        fields = list(dict.fromkeys(
            str(value) for value in (semantic.get("requested_fields") or [])
            if str(value) in _ALLOWED_FIELDS
        ))
        plan.is_compound = len(fields) > 1 or len(getattr(plan, "claims", []) or []) > 1


def _capture_completion(completion: Any, raw_holder: dict[str, str]):
    if not callable(completion):
        return completion
    @wraps(completion)
    def wrapped(*args, **kwargs):
        raw = completion(*args, **kwargs)
        raw_holder["raw"] = str(raw or "")
        return raw
    return wrapped


def install_semantic_slot_contract(chatbot_module: Any) -> None:
    if getattr(chatbot_module, "_semantic_slot_contract_installed", False):
        return
    from app.semantic_pipeline import register_semantic_component

    register_semantic_component(chatbot_module, "slot")
    chatbot_module._semantic_slot_contract_installed = True


_FALLBACK_BOUNDARY_KEYS = (
    "members",
    "unique_count",
    "count",
    "completeness_verified",
    "strategy",
    "index_version",
    "access_scope_hash",
    "authorized_program_count",
    "evaluated_program_count",
    "conclusive_program_count",
    "unevaluated_program_count",
    "unevaluated_programs",
    "indeterminate_program_count",
    "indeterminate_programs",
    "provenance",
    "invalidated_by_current_constraints",
    "requires_recompute",
)


def bind_fallback_result_set(
    plan: Any, *, question: str, recent_dialogue: Any,
) -> bool:
    """اربط مجموعة الأهلية النشطة حتماً حين يُخلف المخططُ القراءةَ الدلالية.

    البوابة الحتمية الضيقة قبل مُنفّذ عمليات المجموعة: تشترط أنماطَ الإحالة
    عالية الدقة نفسها التي يباركها عقد السلوتس (تغيّر قيدٍ: «ولو فرعي/معدلي»،
    أو «نفس المعدل») مع قيدٍ صريح واحد على الأقل في الدور الحالي. إن وُجدت
    مجموعة أهلية نشطة **متحقق منها** تربطها وتفرض إعادة الحساب. وفي سجل
    الزائر النصي فقط، تستعيد عملية القائمة لا أعضاءها حين يثبت آخر سؤال
    مستخدمٍ نيةَ قائمة الأهلية بذاته. كلا الفرعين يعيدان الحساب الكانوني؛
    لا تمتد حياة المرجع ولا يُوثق نص جواب المساعد كحقيقة.
    """
    if plan is None:
        return False
    referenced = getattr(plan, "referenced_result_set", None)
    if isinstance(referenced, dict) and referenced:
        # قراءةٌ مطبَّقة سابقاً (عقد سلوتس أو ربطٌ مبكر): لا تجوز محوها.
        return False
    text = _norm(question)
    if not (
        _RATE_REFERENCE_RE.search(text)
        or _CONSTRAINT_CHANGE_REFERENCE_RE.search(text)
    ):
        return False
    explicit_slots = {
        key: value
        for key, value in _current_explicit_slots(question).items()
        if key in {"rate", "branch"} and value not in (None, "")
    }
    if not explicit_slots:
        return False
    active = _latest_active_result_set(recent_dialogue)
    if not active:
        # Guest/browser history intentionally carries text only, never trusted
        # server planning state.  A high-precision constraint-change follow-up
        # can still recompute safely when the immediately preceding user turn
        # explicitly asked for a complete admission-programme list: no members
        # are reused, only the operation is recovered from that literal turn.
        latest_user_text = ""
        for turn in reversed(list(recent_dialogue or [])):
            if not isinstance(turn, dict) or turn.get("role") != "user":
                continue
            latest_user_text = str(turn.get("text") or "").strip()
            if latest_user_text:
                break
        normalized_prior = normalize_arabic(latest_user_text)
        prior_was_eligibility_list = bool(
            latest_user_text
            and any(noun in normalized_prior for noun in ("تخصصات", "برامج"))
            and query_rewrite.has_admission_intent(latest_user_text)
            and query_rewrite.wants_complete_list(latest_user_text)
        )
        if not prior_was_eligibility_list:
            return False

        entities = dict(getattr(plan, "entities", {}) or {})
        for key, value in explicit_slots.items():
            entities[key] = value
        for key in ("faculty", "program", "department"):
            entities.pop(key, None)
        entities.setdefault("degree_level", "bachelor")
        entities["topic"] = "تخصصات"
        plan.entities = entities
        domains = list(getattr(plan, "domains", []) or [])
        if "programs" not in {str(value) for value in domains}:
            domains.append("programs")
        plan.domains = domains
        claim_fields = {
            str(getattr(claim, "canonical_field", "") or "")
            for claim in (getattr(plan, "claims", []) or [])
        }
        if "programs" not in claim_fields:
            plan.claims = list(getattr(plan, "claims", []) or [])
            plan.claims.append(ClaimRequirement(
                claim_id=f"claim_{len(plan.claims) + 1}",
                surface_text=question,
                canonical_field="programs",
                entity=None,
                scope={},
                answer_type="list",
                time_state="indexed",
                retrieval_query=question,
                resolution_source="deterministic_dialogue_intent_fallback",
                confidence=1.0,
                entity_kind=None,
            ))
        plan.is_list_question = True
        plan.expected_answer_type = "list"
        diagnostics = getattr(plan, "result_set_diagnostics", None)
        diagnostics = dict(diagnostics) if isinstance(diagnostics, dict) else {}
        diagnostics.update({
            "reference_binding_applied": False,
            "reference_binding_reason": (
                "deterministic_dialogue_intent_fallback"
            ),
            "reference_binding_rejected_reason": None,
            "requires_recompute": True,
            "operation_on_result_set": "list",
            "result_set_invalidated_dimensions": sorted(explicit_slots),
        })
        plan.result_set_diagnostics = diagnostics
        retrieval.record_trace({
            "scope": "fallback_result_set_binding",
            "reason": "deterministic_dialogue_intent_fallback",
            "changed_constraints": sorted(explicit_slots),
            "operation": "list",
            "source_turn": "previous_user_text",
        })
        return True
    validation_ok, validation_reason = _active_result_set_validation(active)
    if (
        not validation_ok
        or str(active.get("kind") or "") != "eligible_programs"
        or str(active.get("field") or "") != "programs"
    ):
        retrieval.record_trace({
            "scope": "fallback_result_set_binding_skipped",
            "reason": validation_reason or "unsupported_active_kind",
            "active_result_set_present": True,
        })
        return False

    filters = dict(active.get("filters") or {})
    changed_constraints = []
    for key, value in explicit_slots.items():
        before = filters.get(key)
        try:
            changed = (
                before in (None, "")
                or float(before) != float(value)
                if key == "rate"
                else before in (None, "")
                or normalize_arabic(str(before)) != normalize_arabic(str(value))
            )
        except (TypeError, ValueError):
            changed = True
        if changed:
            changed_constraints.append(key)
        filters[key] = value

    fallback = {
        key: copy.deepcopy(value)
        for key, value in active.items()
        if key not in _FALLBACK_BOUNDARY_KEYS
    }
    fallback.update({
        "filters": filters,
        "requires_recompute": True,
        "invalidated_by_current_constraints": list(
            dict.fromkeys(changed_constraints)
        ),
        "source_turn": active.get("source_turn") or "previous_user_turn",
    })
    fallback.pop("carried_across_turns", None)
    fallback["source"] = "deterministic_constraint_fallback"
    fallback["operation"] = _result_set_operation(
        question, "list", validated_active_set=True,
    )
    plan.referenced_result_set = fallback

    entities = dict(getattr(plan, "entities", {}) or {})
    for key, value in filters.items():
        if key in {"rate", "branch", "degree_level"} and value not in (None, ""):
            entities[key] = value
    plan.entities = entities
    if "programs" not in {str(v) for v in (plan.domains or [])}:
        plan.domains = [*list(plan.domains or []), "programs"]
    claim_fields = {
        str(getattr(claim, "canonical_field", "") or "")
        for claim in (getattr(plan, "claims", []) or [])
    }
    if "programs" not in claim_fields:
        plan.claims = list(getattr(plan, "claims", []) or [])
        plan.claims.append(ClaimRequirement(
            claim_id=f"claim_{len(plan.claims) + 1}",
            surface_text=question,
            canonical_field="programs",
            entity=None,
            scope={},
            answer_type=(
                "count" if fallback["operation"] == "count" else "list"
            ),
            time_state="indexed",
            retrieval_query=_result_set_query(active, fallback["operation"]),
            resolution_source="deterministic_constraint_fallback",
            confidence=1.0,
            entity_kind=None,
        ))
    diagnostics = getattr(plan, "result_set_diagnostics", None)
    diagnostics = dict(diagnostics) if isinstance(diagnostics, dict) else {}
    diagnostics.update({
        "reference_binding_applied": True,
        "reference_binding_reason": "deterministic_constraint_fallback",
        "reference_binding_rejected_reason": None,
        "requires_recompute": True,
        "operation_on_result_set": fallback["operation"],
        "result_set_invalidated_dimensions": list(
            dict.fromkeys(changed_constraints)
        ),
    })
    plan.result_set_diagnostics = diagnostics
    retrieval.record_trace({
        "scope": "fallback_result_set_binding",
        "changed_constraints": list(dict.fromkeys(changed_constraints)),
        "operation": fallback["operation"],
        "source_turn": fallback["source_turn"],
    })
    return True


__all__ = [
    "install_semantic_slot_contract",
    "reconcile_semantic_slots",
    "bind_fallback_result_set",
    "_clear_stale_plan_slots",
    "_role_hint",
    "_active_result_set_from_summary",
    "_is_result_set_reference",
]
