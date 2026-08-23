# -*- coding: utf-8 -*-
"""ثوابت ربط الرسوم بلا كيان برنامج (L1-12/L3-01، ثبت حي 2026-08-23).

«كم الرسوم الثابتة الفصلية في الجامعة؟» كان كيانُ ادعائها عبارةَ المستخدم
نفسها («الرسوم الثابته الفصليه») فيُستبعد السجل الموثّق قبل الترتيب بحجب
أنواع السجلات. و«أنا طالب آداب ومسجل 15 ساعة… كم بكلفني الفصل كامل مع
الثوابت؟» كان كيانه «بكلفني الفصل كامل الثوابت» فلا تُربط رسوم ساعة
الآداب (18) ولا يُحسب المثال الموثّق 13 + 18×15 = 283.

الإصلاح عند أقدم طبقة خاطئة:
• الفتحات: «الثوابت» موردٌ مالي مكتوب بالنوع لا كيان، ووصف السائل نفسه
  («طالب آداب») يُربط عبر قاموس الأسماء المنصَّب من المدوّنة.
• الاسترجاع: مدوّنة v2 توثّق الرسوم في سجلات faq/admission_knowledge/
  procedure أيضاً؛ حصر الأنواع السابق كان يخفي السجل قبل الترتيب.
• عقد الأدلة: ادعاء النوع المكتوب لا يُستوفى إلا بدليل يحمل هوية الرسم
  الثابت نفسها.
"""
import pytest

from app import name_vocabulary
from app.chatbot import IUGChatbot
from app.conversation_frame import (
    FIXED_SEMESTER_FEE_RESOURCE,
    build_query_plan,
)
from app.evidence_contract import (
    RELATIONSHIP_UNRESOLVED,
    SUPPORTED,
    build_evidence_map,
)

Q_FIXED_FEE = "كم الرسوم الثابتة الفصلية في الجامعة؟"
Q_ARTS_SEMESTER = (
    "أنا طالب آداب ومسجل 15 ساعة هذا الفصل، "
    "كم بكلفني الفصل كامل مع الثوابت؟"
)
Q_ENGINEERING_NO_FIXED = (
    "طالب هندسة مسجل 17 ساعة، كم رسوم الساعات فقط بدون الثوابت؟"
)

ARTS_VOCAB_RECORDS = [
    {
        "scope": {
            "faculty": faculty,
            "program": program,
            "degree_level": "bachelor",
        },
        "data": {"faculty_name": faculty, "program_name": program},
    }
    for faculty, program in (
        ("كلية الآداب", "اللغة العربية"),
        ("كلية الآداب", "اللغة الإنجليزية"),
        ("كلية الهندسة", "هندسة الحاسوب"),
        ("كلية الطب", "الطب البشري"),
    )
]


@pytest.fixture
def arts_vocabulary():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build(ARTS_VOCAB_RECORDS))
    try:
        yield name_vocabulary.installed()
    finally:
        name_vocabulary.install(previous)


# ── طبقة الفتحات ──────────────────────────────────────────────────────────


def test_generic_fixed_fee_resolves_typed_resource_without_program_entity(
    arts_vocabulary,
):
    _frame, plan = build_query_plan(Q_FIXED_FEE, [])

    [claim] = plan.claims
    assert claim.canonical_field == "fee"
    assert claim.entity is None
    assert claim.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    assert plan.requires_clarification is False


def test_fixed_fee_filter_keeps_record_types_that_document_fees():
    _frame, plan = build_query_plan(Q_FIXED_FEE, [])
    metadata_filter = IUGChatbot._metadata_filter_for_claim(
        plan, plan.claims[0]
    )

    # سجل «الرسوم الثابتة الفصلية» في المدوّنة الحية سجلُ أسئلةٍ شائعة؛
    # حصر الأنواع في fee/academic_program/payment_method كان يستبعد
    # السجل قبل الترتيب رغم أن استرجاعه الخام يحتل المرتبة الأولى.
    assert "faq" in metadata_filter["record_types"]
    assert "admission_knowledge" in metadata_filter["record_types"]
    assert "procedure" in metadata_filter["record_types"]
    assert metadata_filter["entity"] is None


def test_self_described_student_binds_faculty_through_vocabulary(
    arts_vocabulary,
):
    _frame, plan = build_query_plan(Q_ARTS_SEMESTER, [])

    assert plan.requires_clarification is False
    bound = [claim for claim in plan.claims if claim.entity_kind == "faculty"]
    assert len(bound) == 1
    [claim] = bound
    # الاسم الرسمي كما تكتبه السجلات، لا بقية جملة المستخدم المحرفة
    assert claim.entity == "كلية الآداب"
    assert claim.canonical_field == "fee"
    assert claim.resource_type is None
    # طالب مسجل ساعات هذا الفصل = بكالوريوس ما لم يسمِّ مرحلة أعلى
    assert claim.scope["degree_level"] == "bachelor"
    assert plan.entities["faculty"] == "كلية الآداب"
    subtype = [
        claim for claim in plan.claims
        if claim.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    ]
    assert len(subtype) == 1
    assert subtype[0].entity is None


def test_negated_thawabet_is_not_a_requested_resource(arts_vocabulary):
    """«بدون الثوابت» (ثبت حياً L3-02) استبعادٌ للنوع لا طلب له."""
    _frame, plan = build_query_plan(Q_ENGINEERING_NO_FIXED, [])

    assert all(
        claim.resource_type != FIXED_SEMESTER_FEE_RESOURCE
        for claim in plan.claims
    )
    bound = [claim for claim in plan.claims if claim.entity_kind == "faculty"]
    assert len(bound) == 1
    assert bound[0].entity == "كلية الهندسة"


def test_explicit_higher_degree_beats_the_student_default(arts_vocabulary):
    _frame, plan = build_query_plan(
        "أنا طالب ماجستير آداب، كم سعر الساعة مع الثوابت؟", []
    )

    bound = next(c for c in plan.claims if c.entity_kind == "faculty")
    assert bound.scope["degree_level"] == "masters"


def test_explicit_named_fee_target_outranks_self_description_medicine(
    arts_vocabulary,
):
    """«طالب آداب… رسوم الطب البشري» الهدف المسمّى يتفوق على وصف السائل."""
    _frame, plan = build_query_plan(
        "أنا طالب آداب وبدي أعرف كم رسوم الطب البشري؟", []
    )

    [claim] = plan.claims
    assert claim.canonical_field == "fee"
    assert claim.entity == "الطب البشري"
    assert claim.entity_kind == "program"
    assert plan.entities["program"] == "الطب البشري"
    assert plan.entities.get("faculty") is None


def test_explicit_faculty_target_outranks_self_description_engineering(
    arts_vocabulary,
):
    _frame, plan = build_query_plan(
        "أنا طالب آداب وبدي أعرف كم رسوم الساعة في الهندسة؟", []
    )

    [claim] = plan.claims
    assert claim.entity == "كلية الهندسة"
    assert claim.entity_kind == "faculty"
    assert claim.scope["degree_level"] == "bachelor"
    assert plan.entities["faculty"] == "كلية الهندسة"


def test_third_party_request_keeps_explicit_target_over_asker_faculty(
    arts_vocabulary,
):
    """وصديقي بدو يعرف رسوم الطب البشري — الهدف صديقه لا كلية السائل."""
    _frame, plan = build_query_plan(
        "أنا طالب آداب، وصديقي بدو يعرف رسوم الطب البشري؟", []
    )

    [claim] = plan.claims
    assert claim.entity == "الطب البشري"
    assert claim.entity_kind == "program"
    assert plan.entities.get("faculty") is None
    assert plan.entities["program"] == "الطب البشري"


def test_self_description_still_binds_without_explicit_target(
    arts_vocabulary,
):
    """L3-01: بلا هدف رسوم مسمّى يبقى ربط وصف السائل سليماً."""
    _frame, plan = build_query_plan(Q_ARTS_SEMESTER, [])

    bound = next(c for c in plan.claims if c.entity_kind == "faculty")
    assert bound.entity == "كلية الآداب"
    assert plan.entities["faculty"] == "كلية الآداب"
    assert bound.scope["degree_level"] == "bachelor"


def test_compound_self_description_with_hourly_and_fixed_fee(arts_vocabulary):
    """هدفٌ مسمّى + ثوابت: ادعاء مُقيَّد بالهدف وادعاء مستقل للنوع الموحد."""
    _frame, plan = build_query_plan(
        "أنا طالب آداب، كم رسوم الساعة في الهندسة ومع الثوابت؟", []
    )

    typed = [c for c in plan.claims if c.entity_kind == "faculty"]
    assert len(typed) == 1
    assert typed[0].entity == "كلية الهندسة"
    assert typed[0].scope["degree_level"] == "bachelor"
    subtype = [
        c for c in plan.claims
        if c.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    ]
    assert len(subtype) == 1
    assert subtype[0].entity is None


def test_hourly_named_target_survives_compound_with_fixed_fee(
    arts_vocabulary,
):
    """«كم سعر ساعة الطب البشري مع الثوابت؟» ادعاء الساعة لا يختفي."""
    _frame, plan = build_query_plan(
        "كم سعر ساعة الطب البشري مع الثوابت؟", []
    )

    assert len(plan.claims) == 2
    hourly, subtype = plan.claims
    assert hourly.canonical_field == "fee"
    assert hourly.entity == "الطب البشري"
    assert hourly.entity_kind == "program"
    assert hourly.resource_type is None
    assert subtype.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    assert subtype.entity is None
    assert plan.entities["program"] == "الطب البشري"


def test_program_fee_survives_compound_with_fixed_fee(arts_vocabulary):
    """«كم رسوم هندسة الحاسوب مع الثوابت؟» ادعاء رسم البرنامج لا يختفي."""
    _frame, plan = build_query_plan(
        "كم رسوم هندسة الحاسوب مع الثوابت؟", []
    )

    assert len(plan.claims) == 2
    program_fee, subtype = plan.claims
    assert program_fee.entity == "هندسة الحاسوب"
    assert program_fee.entity_kind == "program"
    assert program_fee.resource_type is None
    assert subtype.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    assert subtype.entity is None
    assert plan.entities["program"] == "هندسة الحاسوب"


def test_population_qualified_thawabet_is_exactly_one_typed_claim(
    arts_vocabulary,
):
    """«كم الثوابت لطلاب الطب البشري؟» ثوابتٌ فقط — بلا ادعاء ساعة مزيف."""
    _frame, plan = build_query_plan("كم الثوابت لطلاب الطب البشري؟", [])

    assert len(plan.claims) == 1
    [claim] = plan.claims
    assert claim.canonical_field == "fee"
    assert claim.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    assert claim.entity is None
    assert claim.entity_kind is None


def test_fixed_fee_head_with_later_population_is_pure_fixed(arts_vocabulary):
    """«رسوم الثوابت لطلاب…» الرأس هو الثوابت والاسم اللاحق مؤهِّل لا هدف."""
    for question in (
        "كم رسوم الثوابت لطلاب الطب البشري؟",
        "ما قيمة الرسوم الثابتة لطلاب الطب البشري؟",
    ):
        _frame, plan = build_query_plan(question, [])

        assert len(plan.claims) == 1, question
        [claim] = plan.claims
        assert claim.canonical_field == "fee"
        assert claim.resource_type == FIXED_SEMESTER_FEE_RESOURCE
        assert claim.entity is None
        assert claim.entity_kind is None
        typed = {k: v for k, v in plan.entities.items()
                 if v and k in ("faculty", "program")}
        assert typed == {}, question


def test_attached_preposition_semester_cost_keeps_program_target(
    arts_vocabulary,
):
    """«تكلفة الفصل للطب البشري مع الثوابت» جرّ ملتصق: الهدف يُكتشف ويُضاف الثوابت."""
    _frame, plan = build_query_plan(
        "كم تكلفة الفصل للطب البشري مع الثوابت؟", []
    )

    assert len(plan.claims) == 2
    program_fee, subtype = plan.claims
    assert program_fee.canonical_field == "fee"
    assert program_fee.entity == "الطب البشري"
    assert program_fee.entity_kind == "program"
    assert program_fee.resource_type is None
    assert subtype.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    assert subtype.entity is None
    assert plan.entities["program"] == "الطب البشري"


def test_generic_fixed_fee_is_exactly_one_typed_claim(arts_vocabulary):
    _frame, plan = build_query_plan(Q_FIXED_FEE, [])

    assert len(plan.claims) == 1
    [claim] = plan.claims
    assert claim.resource_type == FIXED_SEMESTER_FEE_RESOURCE
    assert claim.entity is None


def test_negated_fixed_fee_emits_single_bound_hourly_claim(arts_vocabulary):
    """بدون الثوابت (L3-02): ادعاء واحد مُقيَّد بالهدف وبلا ادعاء ثوابت."""
    _frame, plan = build_query_plan(Q_ENGINEERING_NO_FIXED, [])

    assert len(plan.claims) == 1
    [claim] = plan.claims
    assert claim.entity_kind == "faculty"
    assert claim.resource_type is None


def test_program_named_fee_questions_keep_their_existing_binding():
    """ضابط سلبي: رسوم برنامج مُسمّى لا يتغير ربطه إطلاقاً."""
    _frame, plan = build_query_plan("كم سعر ساعة الطب البشري؟", [])

    [claim] = plan.claims
    assert claim.entity == "الطب البشري"
    assert claim.entity_kind is None
    assert claim.resource_type is None


def test_other_fields_keep_their_deterministic_record_types():
    _frame, plan = build_query_plan("كيف أصدق شهادة الثانوية من مصر؟", [])
    metadata_filter = IUGChatbot._metadata_filter_for_claim(
        plan, plan.claims[0]
    )

    assert plan.claims[0].canonical_field == "procedures"
    assert metadata_filter["record_types"] == [
        "procedure", "payment_method", "faq",
        "admission_knowledge", "admission_rule",
    ]


# ── عقد الأدلة ────────────────────────────────────────────────────────────

FIXED_FEE_EVIDENCE = (
    "[ملف: fees_and_payments]\nالرسوم الثابتة الفصلية\n"
    "الرسوم الثابتة الفصلية هي 13 ديناراً أردنياً كل فصل. مثال موثق: "
    "طالب آداب (18 ديناراً/ساعة) مسجل 15 ساعة يدفع 13 + 18×15 = 283.\n"
    "بيانات منظمة:\ndata.fixed_fee_per_semester: 13\ndata.currency: JOD"
)
GENERIC_HOURLY_EVIDENCE = (
    "[ملف: academic_programs]\nالفيزياء — العلوم — ماجستير\n"
    "رسوم الساعة 65 ديناراً.\n"
    "بيانات منظمة:\ndata[0].credit_hour_fee: 65"
)
ARTS_HOURLY_EVIDENCE = (
    "[ملف: academic_programs]\nاللغة العربية — كلية الآداب — بكالوريوس\n"
    "رسوم الساعة لجميع تخصصات الكلية 18 ديناراً أردنياً.\n"
    "بيانات منظمة:\ndata.program_name: اللغة العربية\n"
    "data.faculty_name: كلية الآداب\ndata.credit_hour_fee: 18"
)
ENGINEERING_HOURLY_EVIDENCE = (
    "[ملف: academic_programs]\nهندسة الحاسوب — كلية الهندسة — بكالوريوس\n"
    "رسوم الساعة 28 ديناراً.\n"
    "بيانات منظمة:\ndata.faculty_name: كلية الهندسة\n"
    "data.credit_hour_fee: 28"
)


def test_typed_fixed_fee_claim_resolves_only_fixed_fee_identity(
    arts_vocabulary,
):
    frame, plan = build_query_plan(Q_FIXED_FEE, [])
    claim = plan.claims[0]

    typed_map = build_evidence_map(plan, frame, [
        GENERIC_HOURLY_EVIDENCE, FIXED_FEE_EVIDENCE,
    ])
    assert typed_map.claim_coverage[claim.claim_id]["resolved"] is True

    generic_only = build_evidence_map(plan, frame, [GENERIC_HOURLY_EVIDENCE])
    coverage = generic_only.claim_coverage[claim.claim_id]
    assert coverage["resolved"] is False
    assert coverage["evidence_state"] == RELATIONSHIP_UNRESOLVED


def test_faculty_bound_fee_claim_needs_that_faculty_row(arts_vocabulary):
    frame, plan = build_query_plan(Q_ARTS_SEMESTER, [])
    bound = next(claim for claim in plan.claims if claim.entity_kind == "faculty")

    right = build_evidence_map(plan, frame, [
        ARTS_HOURLY_EVIDENCE, FIXED_FEE_EVIDENCE,
    ])
    assert right.claim_coverage[bound.claim_id]["resolved"] is True
    assert right.evidence_state == SUPPORTED

    # سجل كلية أخرى وحده (بلا دليل يحمل هوية الآداب) لا يُستوفى به الادعاء
    wrong = build_evidence_map(plan, frame, [ENGINEERING_HOURLY_EVIDENCE])
    assert wrong.claim_coverage[bound.claim_id]["resolved"] is False


def test_fixed_fee_evidence_supports_the_bound_faculty_claim(
    arts_vocabulary,
):
    """سجل الثوابت نفسه يحمل المثال الموثّق لطالب آداب فيُغني عن صف منفصل."""
    frame, plan = build_query_plan(Q_ARTS_SEMESTER, [])

    evidence_map = build_evidence_map(plan, frame, [FIXED_FEE_EVIDENCE])

    assert evidence_map.resolved_fields == ["fee"]
    assert all(
        item["resolved"] for item in evidence_map.claim_coverage.values()
    )


NEGATED_IDENTITY_EVIDENCE = (
    "[ملف: fees_and_payments]\nرسوم غير ثابتة\n"
    "هذه الرسوم غير ثابتة وتتغير حسب التخصص والمستوى.\n"
    "بيانات منظمة:\ndata.variable_fee_note: رسوم غير ثابتة"
)


def test_negated_fixed_fee_wording_never_satisfies_typed_claim(
    arts_vocabulary,
):
    """«رسوم غير ثابتة» تذكر الجذر لتنفيه — لا تُحقق هوية الرسم الثابت."""
    frame, plan = build_query_plan(Q_FIXED_FEE, [])
    claim = plan.claims[0]

    evidence_map = build_evidence_map(plan, frame, [
        GENERIC_HOURLY_EVIDENCE, NEGATED_IDENTITY_EVIDENCE,
    ])
    coverage = evidence_map.claim_coverage[claim.claim_id]
    assert coverage["resolved"] is False
    assert coverage["evidence_state"] == RELATIONSHIP_UNRESOLVED

    # الصيغ الصحيحة تظل محقِّقة للهوية
    assert build_evidence_map(plan, frame, [
        NEGATED_IDENTITY_EVIDENCE, FIXED_FEE_EVIDENCE,
    ]).claim_coverage[claim.claim_id]["resolved"] is True
