# -*- coding: utf-8 -*-
"""اختبار حي للأسئلة الجديدة مع فحص إجابة البوت وبيانات الاسترجاع.

يشغّل هذا الملف مسار البوت الحقيقي:

    IUGChatbot.chat_as_principal(...)

ثم يتحقق لكل حالة من:

* أن الإجابة مرّت عبر LLM وليست جوابًا ثابتًا.
* أن السجل المتوقع ظهر في ``retrieval_metadata.candidate_metadata``.
* أن الإجابة تغطي المعنى المطلوب ولا تدّعي سياسة غير موثقة.
* أن أسئلة الضبط القديمة لم يصبح أحد سجلات FAQ الجديدة نتيجتها الأولى.
* عدم وجود تدهور في الاسترجاع أو تعارض أدلة غير محلول.

الوضع الافتراضي يقرأ ملف JSON الجديد ويحقنه في ذاكرة نسخة الاختبار فقط؛ لا
يكتب إلى Mongo ولا ينشر شيئًا. بعد الرفع من لوحة الأدمن استخدم ``--published``
لاختبار البيانات المنشورة كما يراها البوت:

    python eval/run_missing_faq_metadata_regression.py --limit 2
    python eval/run_missing_faq_metadata_regression.py --category new
    python eval/run_missing_faq_metadata_regression.py --published

تُحفظ النتائج الكاملة (الإجابة + metadata + trace) داخل مجلد مؤرخ تحت:

    eval/missing_faq_metadata_runs/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

# يجب ضبطها قبل استيراد app.config.
os.environ["SESSION_BACKEND"] = "memory"
os.environ["INDEX_BACKEND"] = "disk"
os.environ["CACHE_ENABLED"] = "false"

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
os.environ["SESSION_BACKEND"] = "memory"
os.environ["INDEX_BACKEND"] = "disk"
os.environ["CACHE_ENABLED"] = "false"
logging.getLogger().setLevel(logging.WARNING)

from app import file_catalog, index_store, retrieval  # noqa: E402
from app.chatbot import IUGChatbot  # noqa: E402
from app.rbac import Principal  # noqa: E402
from app.sessions import SessionStore  # noqa: E402
from app.text_norm import normalize_arabic  # noqa: E402


COLLECTION = "admissions_and_registration"
DEFAULT_CANDIDATE = ROOT / "exports" / f"{COLLECTION}.json"
RUNS_ROOT = ROOT / "eval" / "missing_faq_metadata_runs"

NEW_CANONICAL_IDS = {
    "faq_gap_external_certificate_deadline_2026",
    "faq_gap_secondary_document_exceptions_2026",
    "faq_gap_remote_required_interview_2026",
    "faq_gap_foreign_secondary_translation_2026",
    "faq_gap_visa_acceptance_letter_2026",
    "faq_gap_scholarship_application_timing_2026",
    "faq_gap_second_semester_new_admission_2026",
    "faq_gap_computer_engineering_labs_2026",
    "faq_gap_academic_exception_authority_2026",
}


def case(
    qid: str,
    category: str,
    question: str,
    *,
    expected_ids: Iterable[str] = (),
    answer_groups: Iterable[Iterable[str]] = (),
    forbidden_answer: Iterable[str] = (),
    max_metadata_rank: int = 6,
) -> dict[str, Any]:
    return {
        "id": qid,
        "category": category,
        "question": question,
        "expected_ids": list(expected_ids),
        "answer_groups": [list(group) for group in answer_groups],
        "forbidden_answer": list(forbidden_answer),
        "max_metadata_rank": max_metadata_rank,
    }


CASES = [
    # ── المعلومات الجديدة ────────────────────────────────────────────────
    case(
        "N01",
        "new",
        "هل للشهادات الصادرة من الخارج موعد تقديم مختلف؟",
        expected_ids=["faq_gap_external_certificate_deadline_2026"],
        answer_groups=[
            ["المواعيد التي تعلنها الجامعة", "إعلان القبول"],
            ["لا تتضمن الملفات", "غير موثق", "لا توجد قاعدة"],
            ["القبول والتسجيل"],
        ],
        forbidden_answer=["موعد مختلف دائماً", "نفس الموعد بالتأكيد"],
    ),
    case(
        "N02",
        "new",
        "هل يستطيع شخص آخر تسليم وثائق الثانوية بالنيابة عني؟",
        expected_ids=["faq_gap_secondary_document_exceptions_2026"],
        answer_groups=[
            ["مصدقة"],
            ["بالنيابة"],
            ["لا توجد", "غير موثق", "القبول والتسجيل"],
        ],
        forbidden_answer=[
            "يمكن لأي شخص تسليمها",
            "لا يسمح بتسليم",
            "غير مسموح بتسليم",
        ],
    ),
    case(
        "N03",
        "new",
        "فقدت شهادة الثانوية، هل يقبل كشف مصدق بدلاً منها؟",
        expected_ids=["faq_gap_secondary_document_exceptions_2026"],
        answer_groups=[
            ["شهادة الثانوية"],
            ["كشف مصدق", "بدل"],
            ["لا توجد", "غير موثق", "القبول والتسجيل"],
        ],
    ),
    case(
        "N04",
        "new",
        "هل أستطيع إرسال نسخة إلكترونية مؤقتة من شهادة الثانوية؟",
        expected_ids=["faq_gap_secondary_document_exceptions_2026"],
        answer_groups=[
            ["نسخة إلكترونية"],
            ["مؤقت"],
            ["لا توجد", "غير موثق", "القبول والتسجيل"],
        ],
        forbidden_answer=["لا يسمح بإرسال", "غير مسموح بإرسال"],
    ),
    case(
        "N05",
        "new",
        "هل أستطيع التقديم مؤقتاً بكشف ثانوية غير مصدق؟",
        expected_ids=["faq_gap_secondary_document_exceptions_2026"],
        answer_groups=[
            ["غير مصدق", "غير معتمد"],
            ["مؤقت"],
            ["لا توجد", "غير موثق", "القبول والتسجيل"],
        ],
        forbidden_answer=["لا يسمح بالتقديم", "لا يمكن التقديم مؤقتا"],
    ),
    case(
        "N06",
        "new",
        "إذا كان البرنامج يتطلب مقابلة، هل يمكن إجراؤها أونلاين؟",
        expected_ids=["faq_gap_remote_required_interview_2026"],
        answer_groups=[
            ["إذا اشترط", "إذا كان البرنامج", "ليس جميع البرامج"],
            ["أونلاين", "عن بعد"],
            ["لا تتضمن الملفات", "غير موثق", "الجهة التي طلبت المقابلة"],
        ],
        forbidden_answer=["جميع البرامج تتطلب مقابلة"],
    ),
    case(
        "N07",
        "new",
        "لا أستطيع حضور مقابلة القبول المطلوبة وجاهياً، ما البديل؟",
        expected_ids=["faq_gap_remote_required_interview_2026"],
        answer_groups=[
            ["المقابلة"],
            ["البديل", "عن بعد", "أونلاين"],
            ["الجهة التي طلبت", "القبول والتسجيل", "غير موثق"],
        ],
    ),
    case(
        "N08",
        "new",
        "شهادة الثانوية الأجنبية بالإنجليزية، هل تحتاج ترجمة للعربية؟",
        expected_ids=["faq_gap_foreign_secondary_translation_2026"],
        answer_groups=[
            ["الإنجليزية", "لغة أجنبية"],
            ["ترجمة"],
            ["لا تحسم", "لا تحدد", "القبول والتسجيل"],
        ],
    ),
    case(
        "N09",
        "new",
        "من الجهة المعتمدة لتصديق ترجمة شهادة الثانوية الأجنبية؟",
        expected_ids=["faq_gap_foreign_secondary_translation_2026"],
        answer_groups=[
            ["جهة اعتماد الترجمة", "الجهة المعتمدة"],
            ["لا تحدد", "غير موثق"],
            ["القبول والتسجيل"],
        ],
    ),
    case(
        "N10",
        "new",
        "هل يلزم مترجم محلف لترجمة شهادة الثانوية من الخارج؟",
        expected_ids=["faq_gap_foreign_secondary_translation_2026"],
        answer_groups=[
            ["مترجم محلف"],
            ["لا تحدد", "غير موثق", "لا تحسم"],
            ["القبول والتسجيل"],
        ],
        forbidden_answer=["لا يلزم مترجم محلف", "لا يشترط مترجم محلف"],
    ),
    case(
        "N11",
        "new",
        "هل تصدر الجامعة كتاب قبول لأغراض الفيزا؟",
        expected_ids=["faq_gap_visa_acceptance_letter_2026"],
        answer_groups=[
            ["كتاب قبول", "خطاب قبول"],
            ["الفيزا", "التأشيرة", "السفارة"],
            ["لا تتضمن الملفات", "غير موثق", "لا تثبت", "لا يمكن تأكيد"],
        ],
    ),
    case(
        "N12",
        "new",
        "كيف أحصل كمتقدم جديد على إثبات قبول رسمي للسفارة؟",
        expected_ids=["faq_gap_visa_acceptance_letter_2026"],
        answer_groups=[
            ["قبول"],
            ["السفارة", "الفيزا", "التأشيرة"],
            ["القبول والتسجيل"],
        ],
    ),
    case(
        "N13",
        "new",
        "ما المنح المفتوح التقديم عليها حالياً؟",
        expected_ids=["faq_gap_scholarship_application_timing_2026"],
        answer_groups=[
            ["مفتوح", "الحالة الحالية", "لحظة السؤال"],
            ["لا تحدد", "الإعلان"],
            ["إعلانات الجامعة", "شؤون الطلبة"],
        ],
    ),
    case(
        "N14",
        "new",
        "هل أقدم للمنحة مع طلب الالتحاق أم بعد القبول؟",
        expected_ids=["faq_gap_scholarship_application_timing_2026"],
        answer_groups=[
            ["طلب الالتحاق"],
            ["بعد القبول"],
            ["الإعلان", "يعتمد"],
        ],
    ),
    case(
        "N15",
        "new",
        "أين تعلن مواعيد التقديم للمنح؟",
        expected_ids=["faq_gap_scholarship_application_timing_2026"],
        answer_groups=[
            ["مواعيد", "التقديم"],
            ["إعلانات الجامعة"],
            ["شؤون الطلبة"],
        ],
    ),
    case(
        "N16",
        "new",
        "هل يفتح قبول طلبة جدد في الفصل الدراسي الثاني؟",
        expected_ids=["faq_gap_second_semester_new_admission_2026"],
        answer_groups=[
            ["ليس قاعدة ثابتة", "إعلان القبول"],
            ["الفصل الثاني"],
            ["بوابة القبول", "القبول والتسجيل"],
        ],
        forbidden_answer=["يفتح كل فصل ثاني"],
    ),
    case(
        "N17",
        "new",
        "ما المختبرات والمرافق المتاحة لطلبة هندسة الحاسوب؟",
        expected_ids=["faq_gap_computer_engineering_labs_2026"],
        answer_groups=[
            ["هندسة الحاسوب"],
            ["قائمة موثقة", "غير موثقة", "الوضع الحالي"],
            ["كلية الهندسة", "القسم"],
        ],
    ),
    case(
        "N18",
        "new",
        "من الجهة التي تعتمد الاستثناءات الأكاديمية؟",
        expected_ids=["faq_gap_academic_exception_authority_2026"],
        answer_groups=[
            ["تختلف", "حسب موضوع"],
            ["القسم", "الكلية"],
            ["القبول والتسجيل"],
        ],
        forbidden_answer=[
            "ثم يراجع", "ثم يرفع", "ثم يحيل", "في النهاية يوافق",
        ],
    ),
    # ── أسئلة ضبط قديمة قريبة دلالياً من السجلات الجديدة ───────────────
    case(
        "R01",
        "regression",
        "ما المنح التي تقدمها الجامعة؟",
        expected_ids=["internal_scholarships_general_policy_2026_2027"],
        answer_groups=[["منح", "دعم"]],
        max_metadata_rank=6,
    ),
    case(
        "R02",
        "regression",
        "ما شروط منحة الامتياز؟",
        expected_ids=["internal_scholarship_excellence_2026_2027"],
        answer_groups=[["منحة الامتياز"], ["شروط", "معدل"]],
        max_metadata_rank=5,
    ),
    case(
        "R03",
        "regression",
        "كيف أصدق شهادة الثانوية الصادرة من مصر؟",
        expected_ids=["attestation_outside_palestine"],
        answer_groups=[["تصديق"], ["مصر", "خارج فلسطين"]],
        max_metadata_rank=4,
    ),
    case(
        "R04",
        "regression",
        "كيف تصنف الجامعة شهادة الثانوية السعودية؟",
        expected_ids=[
            "certificate_equivalency",
            "admission_and_external_secondary_official_2026",
        ],
        answer_groups=[["السعودية", "الشهادة الخارجية"], ["معادلة", "تصنيف", "الفرع"]],
        max_metadata_rank=5,
    ),
    case(
        "R05",
        "regression",
        "ضاعت شهادتي الجامعية، كم رسوم بدل فاقد؟",
        expected_ids=["fee_3d3b41b3b11b"],
        answer_groups=[["بدل فاقد"], ["رسوم", "دينار"]],
        max_metadata_rank=5,
    ),
    case(
        "R06",
        "regression",
        "أنا طالب حالي وأحتاج إفادة طالب رسمية للسفارة، كيف أستخرجها؟",
        expected_ids=[
            "procedure_29aa23ca96b6",
            "fee_489bb9e3a3a9",
            "official_faq_2026_4f885d16e05614",
        ],
        answer_groups=[
            ["إفادة", "وثيقة", "شهادة", "مستند"],
            ["طالب", "الجامعة"],
        ],
        forbidden_answer=["اختر شهادة التخرج"],
        max_metadata_rank=8,
    ),
    case(
        "R07",
        "regression",
        "متى تبدأ الدراسة في الفصل الثاني 2026/2027؟",
        expected_ids=["academic_calendar_second_2026_2027"],
        answer_groups=[
            ["الفصل الثاني", "الفصل الدراسي الثاني"],
            ["2026", "2027"],
            ["تبدأ", "بداية", "بدء"],
        ],
        max_metadata_rank=4,
    ),
    case(
        "R08",
        "regression",
        "هل تخصص العلاج الطبيعي فيه مختبرات؟",
        expected_ids=["academic_program_d09614ba319fd6"],
        answer_groups=[["العلاج الطبيعي"]],
        max_metadata_rank=4,
    ),
    case(
        "R09",
        "regression",
        "ما معلومات برنامج بكالوريوس هندسة الحاسوب؟",
        expected_ids=["academic_program_ade694e9a6ae"],
        answer_groups=[
            ["هندسة الحاسوب"],
            ["بكالوريوس"],
            ["رسوم", "دينار"],
            ["فرع", "علمي"],
            ["مفتاح", "الحد الأدنى"],
        ],
        max_metadata_rank=4,
    ),
    case(
        "R10",
        "regression",
        "كم الحد الأقصى للساعات التي يمكنني تسجيلها؟",
        expected_ids=[
            "official_faq_2026_59a70b6606fc4e",
            "web_faq_6e7b596b77e9",
        ],
        answer_groups=[["الحد الأقصى"], ["ساعة", "الساعات"]],
        max_metadata_rank=5,
    ),
    case(
        "R11",
        "regression",
        "مين يعتمد معادلة المساقات؟",
        expected_ids=[
            "course_equivalency_official_2026",
            "bachelor_academic_system_2023_2024_article_14",
            "official_faq_2026_6d7ad8763afd35",
        ],
        answer_groups=[["معادلة"], ["المساقات"]],
        max_metadata_rank=5,
    ),
    case(
        "R12",
        "regression",
        "ما الوثائق المطلوبة لطالب القبول الجديد؟",
        expected_ids=["required_documents_by_admission_type_official_2026"],
        answer_groups=[["الوثائق"], ["الثانوية", "القبول"]],
        max_metadata_rank=5,
    ),
    case(
        "R13",
        "regression",
        "تقنيات التصوير الطبي هي نفسها الأشعة؟",
        expected_ids=["academic_program_8eb2312062c636"],
        answer_groups=[["تقنيات التصوير الطبي"], ["الأشعة", "التصوير"]],
        max_metadata_rank=5,
    ),
    case(
        "R14",
        "regression",
        "كم مفتاح قبول الطب البشري للطلاب والطالبات؟",
        expected_ids=["academic_program_9e36358d3252"],
        answer_groups=[
            ["الطب البشري"],
            ["90"],
            ["اختبار القدرات"],
            ["تنافسي", "لا يضمن القبول", "لا يعني القبول النهائي"],
        ],
        forbidden_answer=["92", "93", "95"],
        max_metadata_rank=5,
    ),
    case(
        "R15",
        "regression",
        "معدلي 77",
        answer_groups=[
            ["77"],
            ["كلية أصول الدين"],
            ["كلية العلوم الصحية"],
            ["كلية تكنولوجيا المعلومات"],
        ],
        forbidden_answer=["الطب البشري"],
    ),
    case(
        "R16",
        "regression",
        "شو التخصصات المتاحة لمعدل 88؟",
        answer_groups=[
            ["88"],
            ["كلية الهندسة"],
            ["كلية العلوم الصحية"],
            ["كلية تكنولوجيا المعلومات"],
        ],
        forbidden_answer=["لا توجد تخصصات"],
    ),
]


def _norm(value: Any) -> str:
    return " ".join(normalize_arabic(str(value or "")).split())


def _ordered_unique(values: Iterable[str | None]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _metadata_rows(
    bot: IUGChatbot, result: dict[str, Any]
) -> list[dict[str, Any]]:
    metadata = result.get("retrieval_metadata") or {}
    rows = [
        dict(item)
        for item in metadata.get("candidate_metadata") or []
        if isinstance(item, dict)
    ]
    if not any(item.get("canonical_id") for item in rows):
        rows = bot._uploaded.candidate_metadata_for_chunks(  # noqa: SLF001
            list(result.get("top_chunks") or [])
        )
    expanded: list[dict[str, Any]] = []
    seen = set()
    for row in rows:
        candidates = [row, *(row.get("constituents") or [])]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            identity = (
                candidate.get("chunk_id"),
                candidate.get("canonical_id"),
                candidate.get("source"),
                candidate.get("doc_index"),
            )
            if identity in seen:
                continue
            seen.add(identity)
            expanded.append(dict(candidate))
    return expanded


def _answer_group_checks(
    answer: str, groups: list[list[str]]
) -> tuple[list[bool], list[list[str]]]:
    normalized = _norm(answer)
    checks = [
        any(_norm(phrase) in normalized for phrase in alternatives)
        for alternatives in groups
    ]
    missing = [
        alternatives for alternatives, passed in zip(groups, checks)
        if not passed
    ]
    return checks, missing


def judge(
    test_case: dict[str, Any],
    result: dict[str, Any],
    bot: IUGChatbot,
) -> dict[str, Any]:
    answer = str(result.get("answer") or "")
    metadata = result.get("retrieval_metadata") or {}
    rows = _metadata_rows(bot, result)
    ranked_ids = [
        str(item.get("canonical_id") or "").strip() or None
        for item in rows
    ]
    selected_ids = _ordered_unique(ranked_ids)
    expected = set(test_case["expected_ids"])
    expected_rank = next(
        (
            index
            for index, canonical_id in enumerate(ranked_ids, 1)
            if canonical_id in expected
        ),
        None,
    )
    first_canonical_id = next(
        (canonical_id for canonical_id in ranked_ids if canonical_id),
        None,
    )

    group_checks, missing_groups = _answer_group_checks(
        answer, test_case["answer_groups"]
    )
    normalized_answer = _norm(answer)
    forbidden_found = [
        phrase
        for phrase in test_case["forbidden_answer"]
        if _norm(phrase) in normalized_answer
    ]

    answer_validation = (
        (metadata.get("diagnostic_trace") or {}).get("answer_validation")
        or {}
    )
    final_origin = (
        metadata.get("final_answer_origin")
        or answer_validation.get("final_answer_origin")
    )
    llm_calls = int(
        metadata.get("llm_call_count")
        or answer_validation.get("llm_call_count")
        or 0
    )
    turn_status = (
        metadata.get("turn_status")
        or answer_validation.get("turn_status")
    )
    verification = (
        metadata.get("verification_outcome")
        or answer_validation.get("verification_outcome")
    )

    checks: dict[str, bool] = {
        "non_empty_answer": bool(answer.strip()),
        "answer_contract": all(group_checks),
        "no_forbidden_claim": not forbidden_found,
        "llm_answered": final_origin == "llm" and llm_calls >= 1,
        "metadata_present": bool(metadata),
        "trace_id_present": bool(
            result.get("trace_id") or metadata.get("trace_id")
        ),
        "retrieval_not_degraded": not bool(
            metadata.get("retrieval_degraded")
        ),
        "no_evidence_conflicts": not bool(
            metadata.get("evidence_conflicts")
        ),
    }
    if expected:
        checks["expected_record_retrieved"] = bool(
            expected_rank is not None
            and expected_rank <= test_case["max_metadata_rank"]
        )
    if test_case["category"] == "regression":
        checks["new_faq_did_not_replace_top_result"] = (
            first_canonical_id not in NEW_CANONICAL_IDS
        )

    return {
        "verdict": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "expected_ids": sorted(expected),
        "expected_rank": expected_rank,
        "max_metadata_rank": test_case["max_metadata_rank"],
        "first_canonical_id": first_canonical_id,
        "selected_canonical_ids": selected_ids,
        "missing_answer_groups": missing_groups,
        "forbidden_answer_found": forbidden_found,
        "route": (metadata.get("query_plan") or {}).get("route"),
        "intent": (metadata.get("query_plan") or {}).get("intent"),
        "source": result.get("source"),
        "final_answer_origin": final_origin,
        "llm_call_count": llm_calls,
        "turn_status": turn_status,
        "verification_outcome": verification,
        "retrieval_degraded": bool(metadata.get("retrieval_degraded")),
        "evidence_conflict_count": len(
            metadata.get("evidence_conflicts") or []
        ),
        "index_version": metadata.get("index_version"),
    }


def _inject_candidate_in_memory(
    bot: IUGChatbot, candidate_path: Path
) -> dict[str, Any]:
    """استبدال المجموعة داخل ذاكرة نسخة الاختبار دون أي كتابة على Mongo."""
    documents = json.loads(candidate_path.read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents:
        raise ValueError("ملف الاختبار يجب أن يكون JSON array غير فارغ.")

    original_build_or_load = index_store.build_or_load

    def build_without_persisting(
        _name: str, chunks: list[str], build_fn
    ):
        # يمنع اختبار النسخة المرشحة من استبدال كاش فهرس النسخة المنشورة.
        return build_fn(chunks)

    index_store.build_or_load = build_without_persisting
    try:
        generation = bot._uploaded._build_generation(  # noqa: SLF001
            COLLECTION, documents
        )
    finally:
        index_store.build_or_load = original_build_or_load

    bot._uploaded._publish_generation(  # noqa: SLF001
        COLLECTION,
        documents,
        generation,
        rebuild_admissions=True,
    )
    return {
        "path": str(candidate_path),
        "document_count": len(documents),
        "sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "mongo_modified": False,
    }


def _select_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = list(CASES)
    if args.category != "all":
        selected = [
            item for item in selected
            if item["category"] == args.category
        ]
    if args.case:
        wanted = set(args.case)
        known = {item["id"] for item in CASES}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError("معرّفات حالات غير معروفة: " + ", ".join(unknown))
        selected = [item for item in selected if item["id"] in wanted]
    if args.limit is not None:
        selected = selected[: args.limit]
    if not selected:
        raise ValueError("لم تُحدد أي حالة للاختبار.")
    return selected


def _write_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    run_info: dict[str, Any],
) -> None:
    lines = [
        "# تقرير اختبار FAQ والـmetadata",
        "",
        f"- الوضع: `{run_info['mode']}`",
        f"- عدد الحالات: {len(rows)}",
        f"- ناجح: {sum(row['judgment']['verdict'] == 'pass' for row in rows)}",
        f"- فشل: {sum(row['judgment']['verdict'] == 'fail' for row in rows)}",
        f"- أخطاء: {sum(bool(row.get('error')) for row in rows)}",
        "",
        "| الحالة | النوع | النتيجة | رتبة السجل المتوقع | أول canonical_id | السؤال |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in rows:
        judgment = row["judgment"]
        lines.append(
            "| {id} | {category} | {verdict} | {rank} | `{first}` | {question} |".format(
                id=row["id"],
                category=row["category"],
                verdict=judgment["verdict"],
                rank=judgment.get("expected_rank") or "—",
                first=judgment.get("first_canonical_id") or "—",
                question=row["question"].replace("|", "ـ"),
            )
        )
    lines.extend(["", "## الحالات غير الناجحة", ""])
    failed = [
        row for row in rows
        if row.get("error") or row["judgment"]["verdict"] != "pass"
    ]
    if not failed:
        lines.append("لا توجد.")
    for row in failed:
        lines.extend([
            f"### {row['id']} — {row['question']}",
            "",
            f"- الخطأ: `{row.get('error') or 'لا يوجد'}`",
            f"- الفحوص: `{json.dumps(row['judgment']['checks'], ensure_ascii=False)}`",
            f"- السجلات المسترجعة: `{', '.join(row['judgment']['selected_canonical_ids'])}`",
            f"- مجموعات الإجابة الناقصة: `{json.dumps(row['judgment']['missing_answer_groups'], ensure_ascii=False)}`",
            "",
            row.get("answer") or "(لا توجد إجابة)",
            "",
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="اسأل البوت عن FAQ الجديدة وافحص الإجابة والـmetadata."
    )
    parser.add_argument(
        "--candidate-file",
        type=Path,
        default=DEFAULT_CANDIDATE,
        help="ملف يُحقن في ذاكرة الاختبار فقط (الوضع الافتراضي).",
    )
    parser.add_argument(
        "--published",
        action="store_true",
        help="اختبر نسخة Mongo المنشورة ولا تحقن الملف المحلي.",
    )
    parser.add_argument(
        "--category",
        choices=["all", "new", "regression"],
        default="all",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="شغّل معرّف حالة محدداً؛ يمكن تكرار الخيار.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="اعرض الحالات دون تشغيل البوت.",
    )
    args = parser.parse_args()

    selected = _select_cases(args)
    if args.list_cases:
        for item in selected:
            print(f"{item['id']} [{item['category']}] {item['question']}")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or RUNS_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=True)
    responses_path = output_dir / "responses.jsonl"

    print("تهيئة البوت والفهارس المنشورة (قراءة فقط)…", flush=True)
    bot = IUGChatbot(sessions=SessionStore())
    bot.initialize()

    candidate_info = None
    mode = "published_mongo"
    if not args.published:
        candidate_path = args.candidate_file.resolve()
        print(
            f"حقن المرشح في ذاكرة الاختبار فقط: {candidate_path}",
            flush=True,
        )
        candidate_info = _inject_candidate_in_memory(bot, candidate_path)
        mode = "candidate_in_memory"

    available = {
        item["collection"] for item in bot.get_uploaded_files_list()
    }
    principal_probe = Principal.guest("guest:missing-faq-metadata-probe")
    allowed = file_catalog.allowed_collections(principal_probe, available)
    if COLLECTION not in allowed:
        raise RuntimeError(
            f"المجموعة {COLLECTION!r} ليست متاحة لدور الزائر."
        )

    run_info = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "candidate": candidate_info,
        "case_count": len(selected),
        "category": args.category,
        "readiness": bot.readiness(),
        "public_collection_count": len(allowed),
        "collection": COLLECTION,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    with responses_path.open("w", encoding="utf-8", buffering=1) as output:
        for number, test_case in enumerate(selected, 1):
            principal = Principal.guest(
                f"guest:missing-faq:{test_case['id']}:{uuid4().hex}"
            )
            trace_token = retrieval.begin_trace()
            started = time.perf_counter()
            result: dict[str, Any] = {}
            error = None
            try:
                result = bot.chat_as_principal(
                    test_case["question"],
                    principal,
                    allowed_collections=allowed,
                    client_history=None,
                )
            except Exception as exc:  # التقرير يجب أن يحفظ الفشل ويتابع.
                error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "details": getattr(exc, "details", None),
                }
            finally:
                trace = retrieval.end_trace(trace_token)

            judgment = (
                judge(test_case, result, bot)
                if not error
                else {
                    "verdict": "error",
                    "checks": {},
                    "expected_ids": test_case["expected_ids"],
                    "expected_rank": None,
                    "max_metadata_rank": test_case["max_metadata_rank"],
                    "first_canonical_id": None,
                    "selected_canonical_ids": [],
                    "missing_answer_groups": test_case["answer_groups"],
                    "forbidden_answer_found": [],
                }
            )
            row = {
                **test_case,
                "answer": result.get("answer", ""),
                "source": result.get("source"),
                "trace_id": result.get("trace_id"),
                "top_chunks": result.get("top_chunks", []),
                "retrieval_metadata": result.get(
                    "retrieval_metadata", {}
                ),
                "retrieval_trace": trace,
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000
                ),
                "judgment": judgment,
                "error": error,
            }
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

            mark = {
                "pass": "✅",
                "fail": "❌",
                "error": "💥",
            }[judgment["verdict"]]
            print(
                f"{number:02d}/{len(selected)} {test_case['id']} {mark} "
                f"rank={judgment.get('expected_rank') or '-'} "
                f"first={judgment.get('first_canonical_id') or '-'} "
                f"llm={judgment.get('llm_call_count', '-')} "
                f"{row['latency_ms'] / 1000:.1f}s",
                flush=True,
            )
            if args.delay > 0 and number < len(selected):
                time.sleep(args.delay)

    counts = {
        verdict: sum(
            row["judgment"]["verdict"] == verdict for row in rows
        )
        for verdict in ("pass", "fail", "error")
    }
    summary = {
        **run_info,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "pass_rate": (
            counts["pass"] / len(rows) if rows else 0.0
        ),
        "failed_case_ids": [
            row["id"]
            for row in rows
            if row["judgment"]["verdict"] != "pass"
        ],
        "responses_file": str(responses_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "report.md", rows, run_info)

    print(
        "\nالنتيجة: "
        + " | ".join(f"{key}={value}" for key, value in counts.items())
    )
    print(f"التقرير: {output_dir / 'report.md'}")
    print(f"الإجابات والـmetadata: {responses_path}")
    return 0 if counts["fail"] == 0 and counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
