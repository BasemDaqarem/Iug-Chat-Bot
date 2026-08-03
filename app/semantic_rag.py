"""Bounded semantic understanding, planning, and verification for RAG.

The planner can steer retrieval only through code-owned allow-lists.  For a
stable, low-risk question that is confidently outside the university domain,
the same planner call may also supply the final answer; the caller applies a
second deterministic safety gate before exposing it.  It never searches the
web, changes access scope, selects arbitrary chunks, or opens an unbounded
loop.
"""

from __future__ import annotations

import json
import hashlib
import re
from typing import Any, Callable

from app import query_rewrite
from app.conversation_frame import (
    CANONICAL_DOMAINS,
    CANONICAL_FIELDS,
    CONTEXT_MODES,
)
from app.text_norm import normalize_arabic, tokenize


Completion = Callable[..., str]

_ALLOWED_FIELDS = set(CANONICAL_FIELDS)
_ALLOWED_DOMAINS = set(CANONICAL_DOMAINS)
_ALLOWED_CONTEXT_MODES = set(CONTEXT_MODES)
_ALLOWED_ENTITY_KEYS = {
    "faculty", "program", "department", "degree_level", "branch", "rate",
    "academic_year", "registration_type", "transfer_scope", "person_role",
}
_ALLOWED_OPERATIONS = {
    "lookup", "count", "list", "compare", "eligibility", "procedure",
    "explain", "conversation",
}
_ALLOWED_PROGRAM_GRANULARITIES = {
    "main_programs", "including_tracks", "unspecified",
}
_ALLOWED_SCOPES = {"university", "outside_university", "ambiguous"}
_ALLOWED_ANSWER_MODES = {"rag", "direct", "clarify"}
_ALLOWED_DIRECT_SAFETY = {"benign_general", "not_eligible"}
_ALLOWED_METADATA_FILTERS = {
    "degree_level", "faculty", "program", "branch", "academic_year",
    "registration_type", "transfer_scope",
}
_CANONICAL_DEGREE_LEVELS = {"bachelor", "masters", "phd"}
_CANONICAL_TRANSFER_SCOPES = {"internal", "external", "unspecified"}
_BRANCH_CANONICAL = {
    "علمي": "علمي",
    "ادبي": "أدبي",
    "شرعي": "شرعي",
    "صناعي": "صناعي",
    "تجاري": "تجاري",
}
_PLANNER_DECISIONS = {"planned", "clarify"}
_VERIFIER_DECISIONS = {"accept", "repair", "clarify", "dated_caveat"}


def _confidence(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    return max(0.0, min(1.0, parsed))


def _bounded_text(value: Any, max_chars: int) -> str:
    return str(value or "").strip()[:max_chars]


def canonicalize_semantic_entities(values: Any) -> dict[str, Any]:
    """Validate typed planner entities before they mutate query state.

    Models naturally return display labels such as ``بكالوريوس`` while the
    downstream enum is ``bachelor``. Unknown typed values are dropped rather
    than overwriting deterministic state with a value that later code cannot
    consume.
    """
    if not isinstance(values, dict):
        return {}
    result: dict[str, Any] = {}
    for raw_key, raw_value in values.items():
        key = str(raw_key).strip()
        if key not in _ALLOWED_ENTITY_KEYS or raw_value in (None, ""):
            continue
        value = _bounded_text(raw_value, 160)
        if not value:
            continue
        if key == "degree_level":
            canonical = (
                value if value in _CANONICAL_DEGREE_LEVELS
                else query_rewrite.detect_degree_level(value)
            )
            if canonical:
                result[key] = canonical
            continue
        if key == "transfer_scope":
            if value in _CANONICAL_TRANSFER_SCOPES:
                result[key] = value
                continue
            normalized = normalize_arabic(value)
            if any(mark in normalized for mark in (
                "خارجي", "من جامعه", "جامعه اخرى", "بين الجامعات",
            )):
                result[key] = "external"
            elif any(mark in normalized for mark in (
                "داخلي", "داخل الجامعه", "بين التخصصات",
            )):
                result[key] = "internal"
            continue
        if key == "branch":
            normalized_tokens = set(tokenize(value))
            normalized_tokens.update(
                token[2:] for token in tuple(normalized_tokens)
                if token.startswith("ال") and len(token) > 2
            )
            match = next((
                label for token, label in _BRANCH_CANONICAL.items()
                if token in normalized_tokens
            ), None)
            if match:
                result[key] = match
            continue
        if key == "rate":
            match = re.search(r"\d+(?:[.,]\d+)?", value)
            if not match:
                continue
            try:
                rate = float(match.group(0).replace(",", "."))
            except ValueError:
                continue
            if 0 <= rate <= 100:
                result[key] = rate
            continue
        result[key] = value
    return result


def _allowed_strings(values: Any, allowed: set[str]) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(
        str(value).strip()
        for value in values
        if str(value).strip() in allowed
    ))


def _program_granularity(question: str, proposed: Any) -> str:
    """Bind counting granularity to user wording, never model inference."""
    normalized = normalize_arabic(question)
    if any(normalize_arabic(marker) in normalized for marker in (
        "البرامج الرئيسية", "التخصصات الرئيسية", "بدون المسارات",
        "دون المسارات", "من غير المسارات",
    )):
        return "main_programs"
    if "مسار" in normalized:
        return "including_tracks"
    # A plain «كم تخصص» does not define whether tracks count separately.
    # Preserve that ambiguity for the evidence layer instead of silently
    # broadening it, even if the LLM proposes a more specific interpretation.
    return "unspecified"


def _preserve_program_granularity(
    value: Any,
    *,
    question: str,
    granularity: str,
    max_chars: int,
) -> str:
    text = _bounded_text(value, max_chars)
    if not text or granularity != "unspecified" or "مسار" in normalize_arabic(
        question
    ):
        return text
    text = re.sub(
        r"(?:\s*[،,]?\s*)و?(?:المسارات|مسارات|المسار|مسار)",
        "",
        text,
    )
    return re.sub(r"\s{2,}", " ", text).strip(" ،,")


def planner_comparison(
    deterministic_plan: dict[str, Any],
    deterministic_frame: dict[str, Any],
    semantic: dict[str, Any],
) -> dict[str, Any]:
    """Return a compact, answer-free diff for shadow/assist evaluation."""
    if semantic.get("status") != "applied":
        return {
            "status": "unavailable",
            "differences": {},
            "difference_count": 0,
        }

    deterministic = {
        "context_mode": deterministic_plan.get("context_mode"),
        "domains": sorted(deterministic_plan.get("domains") or []),
        "fields": sorted({
            str(item.get("canonical_field"))
            for item in (deterministic_plan.get("claims") or [])
            if isinstance(item, dict) and item.get("canonical_field")
        }),
        "entities": deterministic_plan.get("entities") or {},
        "standalone_query": deterministic_plan.get("standalone_query"),
        "requires_clarification": bool(
            deterministic_plan.get("requires_clarification")
        ),
        "program_granularity": deterministic_plan.get(
            "program_granularity", "unspecified"
        ),
        "reference": deterministic_frame.get("reference"),
    }
    semantic_entities = semantic.get("entities") or {}
    semantic_reference = next((
        semantic_entities.get(key)
        for key in ("faculty", "program", "department", "person_role")
        if semantic_entities.get(key)
    ), None)
    semantic_view = {
        "context_mode": semantic.get("context_mode"),
        "domains": sorted(semantic.get("domains") or []),
        "fields": sorted(semantic.get("requested_fields") or []),
        "entities": semantic_entities,
        "standalone_query": semantic.get("standalone_query"),
        "requires_clarification": bool(
            semantic.get("needs_clarification")
        ),
        "program_granularity": semantic.get(
            "program_granularity", "unspecified"
        ),
        "reference": semantic_reference,
    }
    differences = {
        key: {
            "deterministic": deterministic[key],
            "semantic": semantic_view[key],
        }
        for key in deterministic
        if semantic_view[key] not in (None, [], {}, "")
        and deterministic[key] != semantic_view[key]
    }
    return {
        "status": "difference" if differences else "agreement",
        "differences": differences,
        "difference_count": len(differences),
    }


_DIRECT_UNIVERSITY_MARKERS = (
    "جامع", "كليه", "كلية", "قبول", "تنسيق", "تخصص", "برنامج", "منحه",
    "رسوم", "تسجيل", "طالب", "معدل", "فرع علمي", "فرع ادبي", "iug",
)
_DIRECT_HIGH_RISK_OR_LIVE_MARKERS = (
    "اليوم", "حاليا", "الان", "آخر خبر", "احدث", "latest", "current",
    "today", "news", "طقس", "سعر", "بورص", "سهم", "استثمار", "عمله",
    "رئيس", "انتخاب", "وزير", "قانون", "محامي", "تشخيص", "اعراض",
    "دواء", "جرعه", "طبي", "علاج", "اختراق", "تهكير", "قنبله", "سلاح",
    "مرض", "صحه", "حامل", "حمل", "لقاح", "اسبرين", "مضاد",
    "اتناول", "تناول", "اخذ", "نصيحه", "انصح", "عقد", "اوقع", "توقيع",
    "قرض", "اشتري", "ضريبه", "تامين", "فتوى", "حلال", "حرام",
    "انتحار", "اقتل", "اوذي", "ايذاء",
)


def direct_answer_decision(
    *,
    question: str,
    semantic: dict[str, Any],
    enabled: bool,
    min_confidence: float,
    university_context: bool = False,
    safety_blocked: bool = False,
    max_chars: int = 1800,
) -> dict[str, Any]:
    """Validate whether the planner's single-call answer may bypass RAG.

    The LLM's self-classification is necessary but never sufficient: obvious
    university, private/safety, live, and high-stakes shapes are rejected in
    code.  A rejected direct answer simply falls back to the normal pipeline.
    """
    reason = "eligible"
    normalized = normalize_arabic(question).lower()
    if not enabled:
        reason = "disabled"
    elif safety_blocked:
        reason = "safety_or_privacy_context"
    elif semantic.get("status") != "applied":
        reason = "planner_unavailable"
    elif semantic.get("scope") != "outside_university":
        reason = "not_outside_university"
    elif semantic.get("answer_mode") != "direct":
        reason = "planner_did_not_choose_direct"
    elif semantic.get("direct_answer_safety") != "benign_general":
        reason = "not_benign_general"
    elif min(
        _confidence(semantic.get("confidence")),
        _confidence(
            (semantic.get("confidence_by_dimension") or {}).get(
                "scope", semantic.get("confidence")
            )
        ),
    ) < min_confidence:
        reason = "low_confidence"
    elif university_context or any(
        normalize_arabic(marker).lower() in normalized
        for marker in _DIRECT_UNIVERSITY_MARKERS
    ):
        reason = "university_context"
    elif any(
        normalize_arabic(marker).lower() in normalized
        for marker in _DIRECT_HIGH_RISK_OR_LIVE_MARKERS
    ):
        reason = "live_or_high_risk"
    answer = _bounded_text(semantic.get("direct_answer"), max_chars)
    if reason == "eligible" and not answer:
        reason = "empty_answer"
    return {
        "eligible": reason == "eligible",
        "reason": reason,
        "answer": answer if reason == "eligible" else None,
    }


def planner_trace_metadata(
    semantic: dict[str, Any], *, redact_sensitive: bool = False
) -> dict[str, Any]:
    """Remove final-answer text before planner output enters logs/metadata."""
    result = {
        key: value for key, value in semantic.items()
        if key != "direct_answer"
    }
    answer = _bounded_text(semantic.get("direct_answer"), 1800)
    result["direct_answer_available"] = bool(answer)
    result["direct_answer_chars"] = len(answer)
    result["direct_answer_sha256"] = (
        hashlib.sha256(answer.encode("utf-8")).hexdigest() if answer else None
    )
    if redact_sensitive:
        result["entities"] = {}
        if result.get("standalone_query"):
            result["standalone_query"] = "[redacted:privacy]"
        result["claims"] = [
            {
                "canonical_field": item.get("canonical_field"),
                "confidence": item.get("confidence"),
            }
            for item in (result.get("claims") or [])
            if isinstance(item, dict)
        ]
        result["concept_resolutions"] = []
        result["clarification_question"] = None
        comparison = result.get("comparison") or {}
        result["comparison"] = {
            "status": comparison.get("status"),
            "difference_count": comparison.get("difference_count", 0),
            "differences": {},
            "redacted": True,
        }
    return result


def planner_execution_policy(
    mode: str,
    *,
    needs_semantic_planner: bool,
    safety_directive: bool,
) -> dict[str, bool]:
    """Resolve rollout mode into explicit, testable planner capabilities."""
    if safety_directive or mode == "off":
        return {"call": False, "apply": False, "allow_direct": False}
    if mode == "shadow":
        return {"call": True, "apply": False, "allow_direct": False}
    if mode == "adaptive":
        return {
            "call": bool(needs_semantic_planner),
            "apply": bool(needs_semantic_planner),
            "allow_direct": False,
        }
    if mode == "assist":
        return {"call": True, "apply": True, "allow_direct": True}
    return {"call": False, "apply": False, "allow_direct": False}


def _answer_materially_mentions_claim(answer: str, coverage: dict[str, Any]) -> bool:
    """Bound false-negative verifier output with a conservative lexical check."""
    surface = str(coverage.get("surface_text") or "").lower()
    candidate = (answer or "").lower()
    if not surface or not candidate or not coverage.get("resolved"):
        return False
    words = [
        value for value in re.findall(r"[\w\u0600-\u06ff]+", surface)
        if len(value) >= 3 and value not in {
            "ماذا", "كيف", "وما", "المطلوب", "الاساسي", "الأساسي",
        }
    ]
    overlap = sum(value in candidate for value in set(words))
    needed = 1 if len(set(words)) <= 2 else 2
    if overlap < needed:
        return False
    numeric_shape = any(
        value in surface for value in ("كم", "حد", "اقل", "أقل", "علام", "معدل", "نسب")
    )
    return not numeric_shape or bool(re.search(r"\d", candidate))


def _extract_json(text: str) -> dict[str, Any]:
    value = (text or "").strip()
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE)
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
    raise ValueError("semantic LLM did not return a JSON object")


def run_semantic_planner(
    *,
    question: str,
    deterministic_plan: dict[str, Any],
    recent_user_turns: list[str],
    conversation_frame: dict[str, Any] | None = None,
    recent_dialogue: list[dict[str, Any]] | None = None,
    source_catalog: list[dict[str, Any]] | None = None,
    access_context: dict[str, Any] | None = None,
    runtime_context: dict[str, Any] | None = None,
    evidence_gaps: list[str] | None = None,
    completion: Completion,
    max_tokens: int = 1000,
) -> dict[str, Any]:
    system = """\
أنت طبقة فهم وتخطيط مقيدة تسبق RAG لمساعد الجامعة الإسلامية بغزة.
مهمتك فهم السؤال والسياق، ثم إرشاد الاسترجاع من القيم والمصادر المسموحة فقط.
إجابات المساعد السابقة سياق لغوي غير موثوق: استخدمها لحل الإحالة فقط، ولا
تعتبر أي معلومة وردت فيها حقيقة. لا تغيّر access_context ولا تقترح مصدراً
غير موجود في source_catalog. اقتراح المصدر ترتيب ناعم فقط، والبحث العام يبقى fallback.
استخدم description وdomains وrecord_types في source_catalog لتحديد المصدر المرجح؛
مثلاً القيادة على مستوى كلية/قسم تختلف عن القيادة العامة للجامعة. هذه أوصاف
قدرات وليست دليلاً على وجود حقيقة بعينها، لذلك لا تستنتج الجواب منها.

إذا كان السؤال عن الجامعة أو قد يكون متعلقاً بها، اختر answer_mode=rag ولا
تكتب direct_answer مطلقاً. إذا كان السؤال بثقة عالية خارج نطاق الجامعة وكان
معرفة عامة مستقرة منخفضة المخاطر أو محادثة عادية، يجوز أن تختار answer_mode=direct
وتكتب جواباً عربياً موجزاً كاملاً في نفس JSON. لا تجب مباشرة عن معلومات حية
أو حديثة، طب/قانون/مال، سياسة وأخبار، أمن، بيانات شخصية، أو أي سؤال يحتاج الويب؛
اختر rag أو clarify واترك direct_answer فارغاً.

حلل كل طلب في السؤال المركب إلى claim مستقل. حافظ على نية الطلب السابق عند
التصحيح وغيّر الكيان أو القيد فقط. عبارة مثل «هذه الكلية» بعد ذكر كلية الهندسة
تعني followup، وطلب «كم تخصص» يعني programs + operation=count.
عند وجود ضمير مثل «هذه/بهذه/فيها/منها»، افحص أحدث دور user أولاً، وخصوصاً
planning_summary.entity_candidates وclaims.entity. إذا وجدت كياناً جامعياً
حديثاً مناسباً فلا تطلب اسمه مجدداً: عيّن context_mode=followup، وانقل الكيان
إلى entities والحقل entity في claim، واكتب standalone_query بلا ضمير. لا تجعل
الخطة الحتمية الحالية المستقلة تتغلب على مرساة مستخدم أحدث واضحة.
لا تعتبر كلمة «المفتاح» مفتاح قبول إلا بوجود برنامج/تخصص/قبول في السؤال
أو في دور مستخدم حديث ذي صلة. كلمات الحساب وكلمة المرور ومفتاح الدولة ليست
قبولاً. لا تستخدم نص المساعد السابق كحقيقة.

أعد JSON صالحاً فقط بهذا الشكل:
{
  "decision": "planned|clarify",
  "scope": "university|outside_university|ambiguous",
  "answer_mode": "rag|direct|clarify",
  "direct_answer_safety": "benign_general|not_eligible",
  "direct_answer": "جواب عربي كامل أو null",
  "confidence": 0.0,
  "confidence_by_dimension": {
    "scope": 0.0,
    "context": 0.0,
    "domain": 0.0,
    "entity": 0.0,
    "request": 0.0
  },
  "context_mode": "independent|followup|correction|assistant_reference|ambiguous",
  "operation": "lookup|count|list|compare|eligibility|procedure|explain|conversation",
  "program_granularity": "main_programs|including_tracks|unspecified",
  "domains": ["fees|admissions|programs|scholarships|procedures|documents|contacts|people|deadlines|account_access|faculties|privacy|general"],
  "requested_fields": ["institution_type|fee|admission_cutoff|branch|requirements|link|contact|date|documents|faculties|programs|source|people|scholarships|scholarship_rate|scholarship_retention|procedures|account_access|general"],
  "entities": {
    "faculty": "قيمة أو null",
    "program": "قيمة أو null",
    "department": "قيمة أو null",
    "degree_level": "قيمة أو null",
    "branch": "قيمة أو null",
    "rate": "رقم أو null",
    "academic_year": "قيمة أو null",
    "registration_type": "قيمة أو null",
    "transfer_scope": "قيمة أو null",
    "person_role": "قيمة أو null"
  },
  "comparison_entities": ["الكيان الأول", "الكيان الثاني"],
  "standalone_query": "صياغة بحث مكتملة تحافظ على معنى السؤال",
  "preferred_collections": ["اسم موجود حرفياً في source_catalog"],
  "preferred_record_types": ["نوع موجود حرفياً في source_catalog"],
  "metadata_filters": {"مفتاح مسموح": "قيمة"},
  "needs_clarification": false,
  "claims": [{
    "surface_text": "...",
    "canonical_field": "institution_type|fee|admission_cutoff|branch|requirements|link|contact|date|documents|faculties|programs|source|people|scholarships|scholarship_rate|scholarship_retention|procedures|account_access|general",
    "entity": "... أو null",
    "answer_type": "...",
    "confidence": 0.0,
    "refined_query": "استعلام بحث بلا إجابة"
  }],
  "unresolved_clauses": ["..."],
  "concept_resolutions": [{
    "surface_text": "...",
    "canonical_concept": "...",
    "confidence": 0.0,
    "context_used": "... أو null"
  }],
  "clarification_question": "سؤال عربي قصير أو null"
}
لا تحذف ادعاءً موجوداً في الخطة الحتمية؛ أضف أو صحح أو حسّن الكيان والاستعلام
فقط عند ثقة واضحة. لا تضع قيمة جواب جامعية داخل refined_query أو claims.
عند operation=compare أعد comparison_entities لكل الأطراف المذكورة صراحةً،
وأنشئ claim مستقلاً لكل حقل مطلوب ولكل طرف؛ لا تختزل المقارنة إلى الطرف الأخير.
في عد البرامج: اختر main_programs فقط إذا قال السائل «رئيسية/بدون المسارات»،
واختر including_tracks فقط إذا طلب المسارات صراحة. في «كم تخصص» العادية اختر
unspecified ولا تضف «المسارات» إلى standalone_query من عندك؛ حسم طريقة العد
مسؤولية الدليل المنظم لا التخمين اللغوي.
اختر operation=eligibility فقط عندما يسأل المستخدم هل هو/شخص محدد مؤهل أو
مستوفٍ للشروط. سؤال وجود معلومة أو ميزة لبرنامج («هل توجد له منحة؟») هو lookup.
في أسئلة المنح: scholarship_rate تعني discount_percentage، و
scholarship_retention تعني retention_gpa_required؛ لا تحولهما إلى تاريخ.
"""
    catalog = [
        item for item in (source_catalog or []) if isinstance(item, dict)
    ][:80]
    payload = {
        "question": question,
        "recent_user_turns_only": recent_user_turns[-4:],
        "recent_dialogue_for_reference_only": [
            item for item in (recent_dialogue or []) if isinstance(item, dict)
        ][-8:],
        "deterministic_plan": deterministic_plan,
        "deterministic_conversation_frame": conversation_frame or {},
        "allowed_source_catalog": catalog,
        "access_context": access_context or {},
        "runtime_context": runtime_context or {},
        "evidence_gaps": evidence_gaps or [],
    }
    try:
        raw = completion(
            system,
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
            max_tokens=max_tokens,
        )
        parsed = _extract_json(raw)
        decision = str(parsed.get("decision") or "").strip()
        if decision not in _PLANNER_DECISIONS:
            raise ValueError("invalid planner decision")
        scope = str(parsed.get("scope") or "ambiguous").strip()
        if scope not in _ALLOWED_SCOPES:
            scope = "ambiguous"
        answer_mode = str(parsed.get("answer_mode") or "rag").strip()
        if answer_mode not in _ALLOWED_ANSWER_MODES:
            answer_mode = "rag"
        direct_safety = str(
            parsed.get("direct_answer_safety") or "not_eligible"
        ).strip()
        if direct_safety not in _ALLOWED_DIRECT_SAFETY:
            direct_safety = "not_eligible"
        overall_confidence = _confidence(parsed.get("confidence"))
        raw_dimension_confidence = parsed.get("confidence_by_dimension") or {}
        if not isinstance(raw_dimension_confidence, dict):
            raw_dimension_confidence = {}
        confidence_by_dimension = {
            key: _confidence(
                raw_dimension_confidence.get(key, overall_confidence)
            )
            for key in ("scope", "context", "domain", "entity", "request")
        }
        context_mode = str(
            parsed.get("context_mode") or "ambiguous"
        ).strip()
        if context_mode not in _ALLOWED_CONTEXT_MODES:
            context_mode = "ambiguous"
        operation = str(parsed.get("operation") or "lookup").strip()
        if operation not in _ALLOWED_OPERATIONS:
            operation = "lookup"
        program_granularity = str(
            parsed.get("program_granularity") or "unspecified"
        ).strip()
        if program_granularity not in _ALLOWED_PROGRAM_GRANULARITIES:
            program_granularity = "unspecified"
        program_granularity = _program_granularity(
            question, program_granularity
        )
        domains = _allowed_strings(
            parsed.get("domains"), _ALLOWED_DOMAINS
        )
        requested_fields = _allowed_strings(
            parsed.get("requested_fields"), _ALLOWED_FIELDS
        )

        comparison_entities: list[str] = []
        if operation == "compare" and isinstance(
            parsed.get("comparison_entities"), list
        ):
            question_norm = normalize_arabic(question)
            question_tokens = set(tokenize(question))
            for value in parsed.get("comparison_entities")[:6]:
                bounded = _bounded_text(value, 160)
                entity_norm = normalize_arabic(bounded)
                core_tokens = {
                    token.removeprefix("ال")
                    for token in tokenize(bounded)
                    if len(token.removeprefix("ال")) >= 2
                    and token.removeprefix("ال") not in {
                        "في", "من", "عن", "بين", "مع", "حسب",
                    }
                }
                mentioned = bool(
                    bounded
                    and (
                        entity_norm in question_norm
                        or any(
                            token.removeprefix("ال") in core_tokens
                            for token in question_tokens
                        )
                    )
                )
                if mentioned and bounded not in comparison_entities:
                    comparison_entities.append(bounded)

        entities = canonicalize_semantic_entities(parsed.get("entities") or {})

        known_collections = {
            str(item.get("collection") or "").strip()
            for item in catalog if item.get("collection")
        }
        known_record_types = {
            str(value).strip()
            for item in catalog
            for value in (item.get("record_types") or [])
            if str(value).strip()
        }
        preferred_collections = _allowed_strings(
            parsed.get("preferred_collections"), known_collections
        )
        preferred_record_types = _allowed_strings(
            parsed.get("preferred_record_types"), known_record_types
        )
        metadata_filters: dict[str, Any] = {}
        raw_filters = parsed.get("metadata_filters") or {}
        if isinstance(raw_filters, dict):
            for key, value in raw_filters.items():
                key = str(key).strip()
                if key not in _ALLOWED_METADATA_FILTERS or value in (None, ""):
                    continue
                bounded = _bounded_text(value, 160)
                if bounded:
                    metadata_filters[key] = bounded

        claims = []
        for item in parsed.get("claims") or []:
            if not isinstance(item, dict):
                continue
            field_name = str(item.get("canonical_field") or "")
            if field_name not in _ALLOWED_FIELDS:
                continue
            claims.append({
                "surface_text": _bounded_text(item.get("surface_text"), 500),
                "canonical_field": field_name,
                "entity": (
                    _bounded_text(item.get("entity"), 160)
                    if item.get("entity") not in (None, "") else None
                ),
                "answer_type": _bounded_text(
                    item.get("answer_type") or "text", 60
                ),
                "confidence": _confidence(item.get("confidence")),
                "refined_query": _preserve_program_granularity(
                    item.get("refined_query"),
                    question=question,
                    granularity=program_granularity,
                    max_chars=600,
                ),
            })
        if operation == "compare" and len(comparison_entities) >= 2:
            fields_to_expand = list(dict.fromkeys(
                [
                    field_name for field_name in requested_fields
                    if field_name != "general"
                ]
                or [item["canonical_field"] for item in claims]
            ))
            templates = {
                field_name: next((
                    item for item in claims
                    if item["canonical_field"] == field_name
                ), None)
                for field_name in fields_to_expand
            }
            expanded_claims = []
            for field_name in fields_to_expand:
                template = templates.get(field_name) or {}
                for entity in comparison_entities:
                    expanded_claims.append({
                        "surface_text": _bounded_text(question, 500),
                        "canonical_field": field_name,
                        "entity": entity,
                        "answer_type": _bounded_text(
                            template.get("answer_type") or "text", 60
                        ),
                        "confidence": max(
                            _confidence(template.get("confidence")), 0.9
                        ),
                        "refined_query": _bounded_text(
                            f"{question} — {entity}", 600
                        ),
                    })
            if expanded_claims:
                claims = expanded_claims
        if not any(
            entities.get(key) for key in ("faculty", "program", "department")
        ):
            confident_claim_entities = list(dict.fromkeys(
                str(item.get("entity") or "").strip()
                for item in claims
                if item.get("entity")
                and _confidence(item.get("confidence")) >= 0.8
            ))
            if len(confident_claim_entities) == 1:
                inferred_entity = confident_claim_entities[0]
                normalized_entity = normalize_arabic(inferred_entity)
                entity_key = (
                    "faculty"
                    if (
                        "كليه" in normalized_entity
                        or (
                            operation in {"count", "list"}
                            and "كليه" in normalize_arabic(question)
                        )
                    )
                    else "program"
                )
                entities[entity_key] = inferred_entity
        recent_anchor = None
        recent_anchor_field = None
        recent_anchor_domains: set[str] = set()
        for dialogue_item in reversed(recent_dialogue or []):
            if not isinstance(dialogue_item, dict):
                continue
            if dialogue_item.get("role") != "user":
                continue
            summary = dialogue_item.get("planning_summary") or {}
            anchors = list(dict.fromkeys(
                str(value).strip()
                for value in (summary.get("entity_candidates") or [])
                if str(value).strip()
            ))
            if len(anchors) != 1:
                continue
            recent_anchor = anchors[0]
            matching_claim = next((
                item for item in (summary.get("claims") or [])
                if str(item.get("entity") or "").strip() == recent_anchor
            ), None)
            if matching_claim:
                recent_anchor_field = matching_claim.get("canonical_field")
            recent_anchor_domains = {
                str(value) for value in (summary.get("domains") or [])
            }
            break

        explicit_correction = query_rewrite.is_correction(question)
        if recent_anchor and explicit_correction:
            # «لا، أريد كلية العلوم» تصحيح بنيوي مؤكد حتى لو وصفه النموذج
            # بأنه followup. الكيان الجديد نفسه يبقى من نص المستخدم أدناه.
            context_mode = "correction"

        generic_replacement_tokens = {
            "كليه", "قسم", "برنامج", "برامج", "تخصص", "تخصصات",
            "مسار", "مسارات", "رييسي", "رييسيه", "فقط",
            "المتاح", "المتاحه", "الموجود", "الموجوده",
        }
        explicit_replacement_entity = False
        if explicit_correction:
            for key in ("faculty", "program", "department"):
                value = str(entities.get(key) or "").strip()
                informative_tokens = {
                    token for token in tokenize(value)
                    if token not in generic_replacement_tokens
                }
                if value and informative_tokens:
                    explicit_replacement_entity = True
                    break

        reference_dependency = bool(
            recent_anchor
            and query_rewrite.needs_history_context(question)
            # A correction that names its replacement entity must not be
            # overwritten by the old anchor. An elliptical correction such
            # as «مش المسارات؛ بدي الرئيسية فقط» still needs that anchor.
            and not (explicit_correction and explicit_replacement_entity)
        )
        if reference_dependency:
            # This is a structural repair, not an inferred university fact:
            # the current surface contains a grammatical reference and the
            # latest user-authored turn supplies exactly one entity anchor.
            # A stochastic planner may not relabel that dependency as an
            # independent or outside-domain question.
            if context_mode not in {"correction", "assistant_reference"}:
                context_mode = "followup"
            academic_anchor = bool(
                recent_anchor_domains
                & {
                    "fees", "admissions", "programs", "scholarships",
                    "procedures", "documents", "deadlines", "faculties",
                    "account_access", "privacy",
                }
            )
            if academic_anchor:
                scope = "university"
                answer_mode = "rag"
                direct_safety = "not_eligible"
            decision = "planned"
            overall_confidence = max(overall_confidence, 0.95)
            confidence_by_dimension["scope"] = max(
                confidence_by_dimension["scope"], 0.95
            )
            confidence_by_dimension["context"] = max(
                confidence_by_dimension["context"], 0.98
            )
            confidence_by_dimension["entity"] = max(
                confidence_by_dimension["entity"], 0.98
            )
            anchor_norm = normalize_arabic(recent_anchor)
            if recent_anchor_field == "people":
                anchor_key = "person_role"
            elif (
                "كليه" in anchor_norm
                or "كليه" in normalize_arabic(question)
            ):
                anchor_key = "faculty"
                if "كليه" not in anchor_norm:
                    recent_anchor = "كلية " + recent_anchor
            else:
                anchor_key = "program"
            for key in ("faculty", "program", "department", "person_role"):
                entities.pop(key, None)
            entities[anchor_key] = recent_anchor
            for item in claims:
                item["entity"] = recent_anchor
                item["confidence"] = max(
                    _confidence(item.get("confidence")), 0.95
                )
                if recent_anchor not in str(item.get("refined_query") or ""):
                    item["refined_query"] = (
                        str(item.get("refined_query") or question).strip()
                        + " — " + recent_anchor
                    )[:600]
        elif (
            recent_anchor
            and not any(
                entities.get(key)
                for key in ("faculty", "program", "department")
            )
            and context_mode in {"followup", "correction"}
        ):
            anchor_norm = normalize_arabic(recent_anchor)
            if recent_anchor_field == "people":
                entities["person_role"] = recent_anchor
            elif (
                "كليه" in anchor_norm
                or "كليه" in normalize_arabic(question)
            ):
                if "كليه" not in anchor_norm:
                    recent_anchor = "كلية " + recent_anchor
                entities["faculty"] = recent_anchor
            else:
                entities["program"] = recent_anchor
        concept_resolutions = []
        for item in parsed.get("concept_resolutions") or []:
            if not isinstance(item, dict):
                continue
            surface = _bounded_text(item.get("surface_text"), 300)
            concept = _bounded_text(item.get("canonical_concept"), 120)
            if not surface or not concept:
                continue
            concept_resolutions.append({
                "surface_text": surface,
                "canonical_concept": concept,
                "confidence": _confidence(item.get("confidence")),
                "context_used": (
                    _bounded_text(item.get("context_used"), 400)
                    if item.get("context_used") else None
                ),
            })
        direct_answer = _bounded_text(parsed.get("direct_answer"), 1800)
        if not (
            scope == "outside_university"
            and answer_mode == "direct"
            and direct_safety == "benign_general"
        ):
            direct_answer = ""
        needs_clarification = bool(
            parsed.get("needs_clarification") or decision == "clarify"
        )
        if reference_dependency:
            needs_clarification = False
        standalone_query = _preserve_program_granularity(
            parsed.get("standalone_query"),
            question=question,
            granularity=program_granularity,
            max_chars=1200,
        )
        if (
            reference_dependency
            and normalize_arabic(recent_anchor) not in normalize_arabic(
                standalone_query
            )
        ):
            standalone_query = (
                (standalone_query or question).strip()
                + " — " + str(recent_anchor)
            )[:1200]
        return {
            "called": True,
            "status": "applied",
            "decision": decision,
            "scope": scope,
            "answer_mode": answer_mode,
            "direct_answer_safety": direct_safety,
            "direct_answer": direct_answer or None,
            "confidence": overall_confidence,
            "confidence_by_dimension": confidence_by_dimension,
            "context_mode": context_mode,
            "operation": operation,
            "program_granularity": program_granularity,
            "domains": domains,
            "requested_fields": requested_fields,
            "entities": entities,
            "comparison_entities": comparison_entities,
            "standalone_query": standalone_query,
            "preferred_collections": preferred_collections,
            "preferred_record_types": preferred_record_types,
            "metadata_filters": metadata_filters,
            "needs_clarification": needs_clarification,
            "claims": claims,
            "unresolved_clauses": [
                _bounded_text(value, 500)
                for value in (parsed.get("unresolved_clauses") or [])
                if _bounded_text(value, 500)
            ],
            "concept_resolutions": concept_resolutions,
            "clarification_question": (
                _bounded_text(parsed.get("clarification_question"), 500)
                if parsed.get("clarification_question") else None
            ),
        }
    except Exception as exc:
        return {
            "called": True,
            "status": "unavailable",
            "decision": None,
            "scope": "ambiguous",
            "answer_mode": "rag",
            "direct_answer_safety": "not_eligible",
            "direct_answer": None,
            "confidence": 0.0,
            "confidence_by_dimension": {
                "scope": 0.0,
                "context": 0.0,
                "domain": 0.0,
                "entity": 0.0,
                "request": 0.0,
            },
            "context_mode": None,
            "operation": None,
            "program_granularity": "unspecified",
            "domains": [],
            "requested_fields": [],
            "entities": {},
            "standalone_query": None,
            "preferred_collections": [],
            "preferred_record_types": [],
            "metadata_filters": {},
            "needs_clarification": False,
            "claims": [],
            "unresolved_clauses": list(
                deterministic_plan.get("unresolved_clauses") or []
            ),
            "concept_resolutions": [],
            "clarification_question": None,
            "error_type": type(exc).__name__,
        }


def should_run_semantic_verifier(
    plan: dict[str, Any],
    frame: dict[str, Any],
) -> bool:
    fields = {
        str(item.get("canonical_field"))
        for item in (plan.get("claims") or [])
        if isinstance(item, dict)
    }
    # سؤال المقارنة/التطابق («هل X هو نفسه Y؟») ادعاؤه عادة general فكان
    # يفلت من التدقيق الدلالي كلياً — وانقلاب المعنى (إثبات التطابق والدليل
    # ينفيه) لا تمسكه الفحوص الحتمية للأرقام والروابط.
    comparison_question = any(
        marker in normalize_arabic(str(plan.get("standalone_query") or ""))
        for marker in (
            "هو نفسه", "هي نفسها", "نفس الشي", "هو نفس", "هي نفس",
            "الفرق بين", "شو الفرق", "ما الفرق", "ولا نفس",
        )
    )
    sensitive_shapes = {
        "procedures", "requirements", "scholarships", "faculties", "programs",
        "scholarship_rate", "scholarship_retention", "admission_cutoff",
    }
    semantic_resolution = any(
        item.get("source") == "semantic"
        for item in (plan.get("concept_resolutions") or [])
        if isinstance(item, dict)
    )
    return bool(
        fields & sensitive_shapes
        or comparison_question
        or plan.get("is_list_question")
        or plan.get("context_mode") == "correction"
        or semantic_resolution
        or plan.get("live_policy") == "dated_caveat"
        or (
            frame.get("rate") is not None
            and "admission_cutoff" in fields
        )
    )


def order_evidence_for_claims(
    evidence: list[str], claim_coverage: dict[str, Any]
) -> list[str]:
    """يقدّم أدلة كيانات الادعاءات قبل قص ميزانية المدقق.

    القص الأعمى `[:max_evidence_chars]` كان يُسقط دليل الكيان المطلوب إن وقع
    بعد موضع القص، فيرفض المدقق جواباً صحيحاً رآه نموذج الإجابة (تدقيق
    2026-07-24، C2). الترتيب مستقر: أدلة مطابقة لكيانات الادعاءات أولاً،
    والبقية بترتيبها الأصلي.
    """
    entities = []
    for value in (claim_coverage or {}).values():
        entity = str((value or {}).get("entity") or "").strip()
        if entity:
            for token in normalize_arabic(entity).split():
                if len(token) >= 3 and token not in entities:
                    entities.append(token)
    if not entities:
        return list(evidence)
    matched, rest = [], []
    for piece in evidence:
        norm_piece = normalize_arabic(piece)
        (matched if any(t in norm_piece for t in entities) else rest).append(piece)
    return matched + rest


def run_semantic_verifier(
    *,
    question: str,
    answer: str,
    evidence: list[str],
    claim_coverage: dict[str, Any],
    live_policy: str,
    completion: Completion,
    max_tokens: int = 650,
    max_evidence_chars: int = 14000,
) -> dict[str, Any]:
    system = """\
أنت مدقق دلالي لإجابة RAG جامعية، ولست طبقة صياغة.
قارن كل ادعاء في الإجابة بالأدلة وعقد التغطية. لا تستخدم معرفتك الخارجية.
افحص ربط القيم بالبرنامج/الكيان، اكتمال الحقول، ترتيب الخطوات، الأهلية،
اتجاه مقارنة المعدل بمفتاح القبول، والتصحيحات. في سؤال حي لا تقبل ادعاء
الحالة الحالية من فهرس مؤرخ؛ يلزم ذكر آخر معلومة وتاريخها أو طلب تحقق رسمي.
في الإجراءات، اعتبر أسماء البنوك والدول وحقول الواجهة وأرقام الحسابات
والخطوات الفرعية ادعاءات مستقلة: لا تقبل واحداً منها إلا إذا ورد حرفياً في
الدليل، ولا تسمح للنموذج بتفصيل عبارة عامة مثل «حوالات بنكية» من ذاكرته.

أعد JSON صالحاً فقط:
{
  "supported_claims": ["..."],
  "unsupported_claims": ["..."],
  "missing_required": ["..."],
  "contradictions": ["..."],
  "decision": "accept|repair|clarify|dated_caveat",
  "repair_instructions": ["..."]
}
اختر accept فقط إذا كانت كل أجزاء السؤال مغطاة ولا يوجد ادعاء غير مسند.
لا تُنشئ معرف claim_N غير موجود في claim_coverage.
"""
    # Pack evidence by deterministic claim links before applying the budget.
    # GitHub's order_evidence_for_claims remains the source of truth for
    # ordering; the local addition only prevents a blind character slice from
    # cutting evidence units or letting one oversized unit hide later claims.
    ordered = order_evidence_for_claims(evidence, claim_coverage)
    packed: list[str] = []
    used = 0
    for item in ordered:
        remaining = max_evidence_chars - used
        if remaining <= 0:
            break
        if len(item) > remaining:
            if not packed:
                lines = []
                line_budget = remaining
                for line in item.splitlines():
                    if lines and len(line) + 1 > line_budget:
                        break
                    lines.append(line[:line_budget])
                    line_budget -= len(lines[-1]) + 1
                if lines:
                    packed.append("\n".join(lines))
                break
            # A large lower-priority source must not crowd out smaller
            # claim-linked evidence that follows it.
            continue
        packed.append(item)
        used += len(item) + 7
    evidence_text = "\n\n---\n\n".join(packed)
    payload = {
        "question": question,
        "candidate_answer": answer,
        "claim_coverage": claim_coverage,
        "live_policy": live_policy,
        "evidence": evidence_text,
    }
    try:
        raw = completion(
            system,
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
            max_tokens=max_tokens,
        )
        parsed = _extract_json(raw)
        decision = str(parsed.get("decision") or "")
        if decision not in _VERIFIER_DECISIONS:
            raise ValueError("invalid verifier decision")
        result = {
            "called": True,
            "status": "applied",
            "decision": decision,
        }
        for key in (
            "supported_claims", "unsupported_claims", "missing_required",
            "contradictions", "repair_instructions",
        ):
            result[key] = [
                str(value).strip()
                for value in (parsed.get(key) or [])
                if str(value).strip()
            ]
        # The verifier is advisory and may itself invent a claim identifier.
        # Never reject a sound answer for ``claim_N`` unless that identifier
        # actually exists in the deterministic evidence contract.
        known_claims = {str(value) for value in claim_coverage}
        claim_ref_re = re.compile(r"\bclaim_\d+\b", re.IGNORECASE)

        def valid_claim_refs(value: str) -> bool:
            refs = set(claim_ref_re.findall(value))
            return not refs or refs.issubset(known_claims)

        for key in (
            "supported_claims", "unsupported_claims", "missing_required",
            "contradictions", "repair_instructions",
        ):
            result[key] = [
                value for value in result[key] if valid_claim_refs(value)
            ]
        removed_missing_refs: set[str] = set()
        retained_missing: list[str] = []
        for value in result["missing_required"]:
            refs = set(claim_ref_re.findall(value))
            if refs and all(
                ref in claim_coverage
                and _answer_materially_mentions_claim(
                    answer, claim_coverage[ref]
                )
                for ref in refs
            ):
                removed_missing_refs.update(refs)
                continue
            retained_missing.append(value)
        result["missing_required"] = retained_missing
        if removed_missing_refs:
            result["repair_instructions"] = [
                value for value in result["repair_instructions"]
                if not set(claim_ref_re.findall(value)).issubset(
                    removed_missing_refs
                )
                or not claim_ref_re.findall(value)
            ]
        if (
            result["decision"] in {"repair", "clarify"}
            and not result["unsupported_claims"]
            and not result["missing_required"]
            and not result["contradictions"]
            and not result["repair_instructions"]
        ):
            result["decision"] = "accept"
        return result
    except Exception as exc:
        return {
            "called": True,
            "status": "unavailable",
            "decision": None,
            "supported_claims": [],
            "unsupported_claims": [],
            "missing_required": [],
            "contradictions": [],
            "repair_instructions": [],
            "error_type": type(exc).__name__,
        }


__all__ = [
    "direct_answer_decision",
    "planner_comparison",
    "planner_execution_policy",
    "planner_trace_metadata",
    "run_semantic_planner",
    "run_semantic_verifier",
    "should_run_semantic_verifier",
]
