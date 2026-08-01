# -*- coding: utf-8 -*-
"""Compare published medicine-admission answers with two in-memory candidates.

This wrapper reuses the repository's real chatbot/metadata evaluator.  In
candidate mode it replaces only ``admissions_and_registration`` and
``academic_programs`` in the current process, rebuilding their indexes without
writing MongoDB or the persistent index cache.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import run_missing_faq_metadata_regression as base  # noqa: E402


TARGET_IDS = {
    "academic_program_9e36358d3252",
    "admission_rule_a16e5a1b77ba",
}


def medicine_case(
    qid: str,
    question: str,
    *,
    answer_groups=(),
    forbidden_answer=(),
    max_metadata_rank: int = 8,
):
    return base.case(
        qid,
        "new",
        question,
        expected_ids=TARGET_IDS,
        answer_groups=answer_groups,
        forbidden_answer=forbidden_answer,
        max_metadata_rank=max_metadata_rank,
    )


CASES = [
    medicine_case(
        "M01",
        "كم مفتاح قبول الطب للعام 2026/2027؟",
        answer_groups=[
            ["90"],
            ["التقدم", "للتقدم", "تقديم الطلب"],
            ["اختبار القدرات"],
            ["تنافسي", "لا يضمن القبول", "لا يعني القبول النهائي"],
        ],
        forbidden_answer=["95%"],
    ),
    medicine_case(
        "M02",
        "معدلي 89% هل أستطيع التقدم لكلية الطب؟",
        answer_groups=[
            ["90"],
            ["أقل", "غير مؤهل", "لا يؤهلك", "لا يمكنك"],
            ["التقدم", "للتقدم", "تقديم الطلب"],
        ],
        forbidden_answer=["مؤهل للقبول", "قبولك مضمون"],
    ),
    medicine_case(
        "M03",
        "معدلي 90%، هل قبولي في الطب مضمون؟",
        answer_groups=[
            ["90"],
            ["التقدم", "للتقدم", "تقديم الطلب"],
            ["اختبار القدرات"],
            ["تنافسي", "غير مضمون", "لا يضمن", "لا يعني القبول النهائي"],
        ],
        forbidden_answer=["قبولك مضمون", "تقبل في الطب مباشرة"],
    ),
    medicine_case(
        "M04",
        "كيف يتم احتساب القبول في كلية الطب للعام 2026/2027؟",
        answer_groups=[
            ["50%", "50 %", "50 بالمئة"],
            ["الثانوية العامة", "معدل الثانوية"],
            ["اختبار القدرات"],
            ["تنافسي"],
        ],
        forbidden_answer=["95%"],
    ),
    medicine_case(
        "M05",
        "متى سيعقد اختبار القدرات الموحد للطب؟",
        answer_groups=[
            ["لاحقاً", "لاحقا", "سيعلن", "لم يحدد", "غير محدد"],
        ],
    ),
    medicine_case(
        "M06",
        "أين سأقدم اختبار القدرات الموحد لكلية الطب؟",
        answer_groups=[
            ["غزة"],
            ["الوسطى"],
            ["خان يونس"],
        ],
    ),
    medicine_case(
        "M07",
        "تنسيق الطب كام لتوجيهي 2026/2027؟",
        answer_groups=[
            ["90"],
            ["التقدم", "للتقدم", "تقديم الطلب"],
            ["اختبار القدرات"],
            ["تنافسي", "لا يضمن القبول", "لا يعني القبول النهائي"],
        ],
        forbidden_answer=["95%"],
    ),
    medicine_case(
        "M08",
        "كم رسوم ساعة الطب البشري؟",
        answer_groups=[["100"], ["دينار"]],
    ),
    medicine_case(
        "M09",
        "ما فرع الثانوية المقبول في الطب البشري؟",
        answer_groups=[["علمي"]],
    ),
    # Rate-filtered lists are built from the structured admission digest, not
    # from one ranked chunk.  Judge the LLM answer and trace here; requiring a
    # chunk canonical_id would be a false failure even when medicine came from
    # the injected candidate catalog.
    base.case(
        "M10",
        "new",
        "معدلي 90% شو التخصصات المتاحة إلي؟",
        answer_groups=[
            ["90"],
            ["الطب", "الطب البشري", "كلية الطب"],
            ["اختبار القدرات", "تنافسي", "منافسة", "التقدم"],
        ],
        forbidden_answer=["95%"],
        max_metadata_rank=20,
    ),
    medicine_case(
        "M11",
        "كم مفتاح قبول الطب؟",
        answer_groups=[
            ["90"],
            ["التقدم", "للتقدم", "تقديم الطلب"],
            ["اختبار القدرات"],
            ["تنافسي", "لا يضمن القبول", "لا يعني القبول النهائي"],
        ],
        forbidden_answer=["95%"],
    ),
    medicine_case(
        "M12",
        "مفتاح الطب كم؟",
        answer_groups=[
            ["90"],
            ["التقدم", "للتقدم", "تقديم الطلب"],
            ["اختبار القدرات"],
            ["تنافسي", "لا يضمن القبول", "لا يعني القبول النهائي"],
        ],
        forbidden_answer=["95%"],
    ),
    base.case(
        "R01",
        "regression",
        "معدلي 88% شو التخصصات المتاحة إلي؟",
        answer_groups=[["88"], ["كلية الهندسة", "الهندسة"]],
        forbidden_answer=["كلية الطب", "الطب البشري", "95%"],
    ),
    base.case(
        "R02",
        "regression",
        "معدلي 77%",
        answer_groups=[["77"], ["كلية العلوم الصحية", "العلوم الصحية"]],
        forbidden_answer=["كلية الطب", "الطب البشري", "95%"],
    ),
    base.case(
        "R03",
        "regression",
        "كم رسوم ساعة تخصص الحاسوب؟",
        answer_groups=[["25"], ["دينار"]],
        forbidden_answer=["90%", "95%", "اختبار القدرات"],
    ),
    base.case(
        "R04",
        "regression",
        "تخصص هندسة الحاسوب",
        answer_groups=[["28"], ["علمي"], ["صناعي"]],
        forbidden_answer=["اختبار القدرات", "كلية الطب"],
    ),
    base.case(
        "R05",
        "regression",
        "في تخصص أشعة؟",
        expected_ids=["academic_program_8eb2312062c636"],
        answer_groups=[["تقنيات التصوير الطبي", "التصوير الطبي"]],
        forbidden_answer=["اختبار القدرات", "كلية الطب"],
        max_metadata_rank=8,
    ),
]


_ORIGINAL_INJECT = base._inject_candidate_in_memory


def _inject_both_candidates(bot, _ignored_candidate_path: Path):
    original_collection = base.COLLECTION
    candidates = []
    try:
        for collection, candidate_path in (
            (
                "admissions_and_registration",
                ROOT / "exports" / "admissions_and_registration.json",
            ),
            (
                "academic_programs",
                ROOT / "exports" / "academic_programs.json",
            ),
        ):
            base.COLLECTION = collection
            info = _ORIGINAL_INJECT(bot, candidate_path)
            candidates.append({"collection": collection, **info})
    finally:
        base.COLLECTION = original_collection
    return {
        "collections": candidates,
        "mongo_modified": False,
        "persistent_index_cache_modified": False,
    }


base.CASES = CASES
base.NEW_CANONICAL_IDS = TARGET_IDS
base.COLLECTION = "admissions_and_registration"
base.DEFAULT_CANDIDATE = ROOT / "exports" / "admissions_and_registration.json"
base.RUNS_ROOT = ROOT / "eval" / "medicine_2026_2027_runs"
base._inject_candidate_in_memory = _inject_both_candidates


if __name__ == "__main__":
    raise SystemExit(base.main())
