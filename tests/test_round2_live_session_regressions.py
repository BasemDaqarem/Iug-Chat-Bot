"""جولة 2 — اختبارات انحدار مأخوذة حرفياً من جلسةٍ حية فاشلة.

كل اختبار مسمّى بعطله ومُساق بنصّ الدور كما كتبه المستخدم. الأعطال
السبعة موصوفة في ``RAG_REMEDIATION_REPORT.md`` تحت «Round 2».
"""

from types import SimpleNamespace

import pytest

from app import answer_check, config, name_vocabulary
from app.name_vocabulary import NameVocabulary


@pytest.fixture
def corpus_vocabulary():
    """مفردات مصغّرة تحاكي المدونة الحقيقية للكيانات موضع الأعطال."""
    records = [
        {
            "record_type": "academic_program",
            "scope": {"faculty": "كلية الهندسة", "degree_level": "bachelor"},
            "data": {
                "program_name": "هندسة الحاسوب",
                "faculty_name": "كلية الهندسة",
                "degree_level": "bachelor",
            },
        },
        {
            "record_type": "academic_program",
            "scope": {
                "faculty": "كلية تكنولوجيا المعلومات",
                "degree_level": "bachelor",
            },
            "data": {
                "program_name": "تكنولوجيا المعلومات",
                "faculty_name": "كلية تكنولوجيا المعلومات",
                "degree_level": "bachelor",
            },
        },
    ]
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build(records))
    yield name_vocabulary.installed()
    name_vocabulary.install(previous)


# ── T3 — طرفا المقارنة، والاسم اللاتيني بعد أداة التعريف ────────────────

def test_t3_comparison_sentence_yields_both_entities_not_just_the_longest(
    corpus_vocabulary,
):
    """«ما هو الفرق بين هندسة الحاسوب وال it ?»

    ``longest_name_in`` تعيد الأطول وحده، فكان طرفٌ واحد يُسترجع له دليل
    والطرف الآخر يُكتب من معرفة النموذج ثم يُنفى وجوده.
    """
    question = "ما هو الفرق بين هندسة الحاسوب وال it ?"

    assert corpus_vocabulary.longest_name_in(question) == "هندسه الحاسوب"
    assert corpus_vocabulary.names_in(question) == [
        "هندسه الحاسوب", "تكنولوجيا المعلومات",
    ]


@pytest.mark.parametrize("surface", ["وال it", "ال IT", "IT", "الايتي"])
def test_t3_latin_alias_survives_the_arabic_article(corpus_vocabulary, surface):
    assert "تكنولوجيا المعلومات" in corpus_vocabulary.names_in(surface)


def test_t3_deterministic_comparison_fallback_overrides_planner_shape():
    """المخطط صنّف السؤال «قائمة»، فلم تعمل مصفوفة المقارنة إطلاقاً."""
    from app.semantic_plan_bridge import _looks_like_explicit_comparison

    assert _looks_like_explicit_comparison("ما هو الفرق بين هندسة الحاسوب وال it ?")
    assert _looks_like_explicit_comparison("قارن بين الطب والتمريض")
    assert not _looks_like_explicit_comparison("ما هي تخصصات كلية الهندسة؟")


# ── T6 — التناقض الذاتي داخل الجلسة نفسها ────────────────────────────────

def test_t6_denying_a_documented_entity_is_a_finding(corpus_vocabulary):
    """نصّ الدور الحي: إنكار وجود برنامج تكنولوجيا المعلومات."""
    answer = (
        "الفرق بين هندسة الحاسوب وتقنية المعلومات (IT) غير موثق في البيانات "
        "المتوفرة للجامعة الإسلامية."
    )

    found = answer_check.contradicted_entity_documentation(
        answer, known_entities=["تكنولوجيا المعلومات", "هندسه الحاسوب"]
    )

    assert "تكنولوجيا المعلومات" in found


def test_t6_denial_contradicting_our_own_earlier_answer_is_a_finding(
    corpus_vocabulary,
):
    """الدور 6 سرد تكنولوجيا المعلومات، والدور 12 أنكر وجودها."""
    prior = answer_check.asserted_entities(
        "برامج كلية تكنولوجيا المعلومات: تكنولوجيا المعلومات، هندسة الحاسوب.",
        ["تكنولوجيا المعلومات هندسه الحاسوب"],
    )
    assert "تكنولوجيا المعلومات" in prior

    found = answer_check.contradicted_entity_documentation(
        "لا توجد وثائق رسمية في النظام الحالي حول برنامج تقنية المعلومات.",
        prior_entities=prior,
    )

    assert found == ["تكنولوجيا المعلومات"]


def test_t6_missing_field_value_is_not_a_self_contradiction(corpus_vocabulary):
    """«ليس له حد أدنى مسجل» قد يكون صحيحاً تماماً ويجب ألا يُقمع.

    أربعة برامج هندسية بلا حد مسجل فعلاً في المدونة؛ خلطُ غيابِ قيمةِ حقل
    بإنكارِ وجودِ الكيان يحوّل الحارس إلى مُنتج إيجابيات كاذبة.
    """
    answer = (
        "برنامج هندسة الحاسوب متاح، لكن لا يتوفر له حد أدنى مسجل في "
        "البيانات المتاحة."
    )

    assert answer_check.contradicted_entity_documentation(
        answer, known_entities=["هندسه الحاسوب"]
    ) == []


def test_t6_guard_is_disabled_by_its_flag(corpus_vocabulary, monkeypatch):
    monkeypatch.setattr(config, "SELF_CONSISTENCY_GUARD_ENABLED", False)
    from app.answer_generation import _evidence_entities

    assert _evidence_entities(["هندسة الحاسوب وتكنولوجيا المعلومات"]) == []


# ── T2 — «وين باقي التخصصات؟» يجب أن يرتبط بالقائمة السابقة ──────────────

def test_t2_where_is_the_rest_is_a_result_set_reference():
    from app.semantic_slot_contract import (
        _is_coverage_continuation,
        _is_result_set_reference,
    )

    assert _is_result_set_reference("وين باقي التخصصات؟") is True
    assert _is_coverage_continuation("وين باقي التخصصات؟") is True
    # سؤال مستقل لا يُعدّ إحالة.
    assert _is_result_set_reference("ما هي تخصصات كلية الهندسة؟") is False


def test_t2_coverage_continuation_binds_without_materialised_members():
    """وصفٌ بهوية صحيحة وبلا أعضاء كان يُرفض فيتحوّل السؤال إلى استيضاح."""
    from app.semantic_slot_contract import _apply_referenced_result_set

    dialogue = [{
        "role": "user",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "kind": "program_catalog",
                "state_authority": "planner_declared",
                "entity": None,
                "filters": {"degree_level": "bachelor"},
                "members": None,
                "unique_count": None,
                "completeness_verified": False,
            },
        },
    }]
    semantic = {
        "operation": "list",
        "context_mode": "followup",
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [],
    }

    referenced = _apply_referenced_result_set(
        semantic,
        question="وين باقي التخصصات؟",
        recent_dialogue=dialogue,
        explicit_slots={},
    )

    assert referenced is not None
    assert referenced["field"] == "programs"
    assert referenced.get("coverage_continuation") is True
    assert semantic["needs_clarification"] is False
    diagnostics = semantic["_result_set_binding_diagnostics"]
    assert diagnostics["reference_binding_applied"] is True
    assert diagnostics["reference_binding_reason"] == (
        "coverage_continuation_over_active_result_set"
    )


def test_t2_count_still_requires_materialised_members():
    """العدّ وحده يبقى مشروطاً بالأعضاء لأن الرقم مشتق منها."""
    from app.semantic_slot_contract import _apply_referenced_result_set

    dialogue = [{
        "role": "user",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "kind": "program_catalog",
                "state_authority": "planner_declared",
                "members": None,
                "unique_count": None,
                "completeness_verified": False,
                "filters": {},
            },
        },
    }]
    semantic = {
        "operation": "count",
        "context_mode": "followup",
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [],
    }

    assert _apply_referenced_result_set(
        semantic,
        question="وين باقي التخصصات؟",
        recent_dialogue=dialogue,
        explicit_slots={},
    ) is None


# ── T4 — حلقة الاستيضاح ─────────────────────────────────────────────────

def _clarifying_plan(**entities):
    base = {
        "degree_level": None, "branch": None, "rate": None,
        "rate_type": None, "transfer_scope": None,
    }
    base.update(entities)
    return SimpleNamespace(
        requires_clarification=True, is_ambiguous=True, entities=base,
    )


def test_t4b_complete_eligibility_input_must_not_clarify():
    """«معدلي 88 علمي» مدخلُ أهلية مكتمل ورُدّ عليه باستيضاح."""
    from app.rag_preparation import _release_clarification_deadlock

    plan = _clarifying_plan(rate=88.0, branch="علمي")
    _release_clarification_deadlock(
        plan, None, {}, question="معدلي 88 علمي",
    )

    assert plan.requires_clarification is False


def test_t4c_bare_yes_after_our_own_clarification_does_not_clarify_again():
    """«نعم» رُدّ عليها بـ«يرجى توضيح السؤال» — فقدانٌ كامل للخيط."""
    from app.rag_preparation import _release_clarification_deadlock

    plan = _clarifying_plan()
    _release_clarification_deadlock(
        plan, None,
        {"status": "needs_clarification", "user": "معدلي 88 علمي"},
        question="نعم",
    )

    assert plan.requires_clarification is False


def test_t4_never_two_clarifications_in_a_row():
    from app.rag_preparation import _release_clarification_deadlock

    plan = _clarifying_plan()
    _release_clarification_deadlock(
        plan, None, {"status": "needs_clarification"},
        question="ايش معدلات القبول",
    )

    assert plan.requires_clarification is False


def test_t4_first_clarification_of_a_thread_is_still_allowed():
    """الحارس يمنع التتابع فقط؛ استيضاحٌ أول مشروع."""
    from app.rag_preparation import _release_clarification_deadlock

    plan = _clarifying_plan()
    _release_clarification_deadlock(
        plan, None, {"status": "grounded"}, question="ايش بتنصحني اسجل ؟",
    )

    assert plan.requires_clarification is True


def test_t4_deadlock_release_is_disabled_by_its_flag(monkeypatch):
    from app.rag_preparation import _release_clarification_deadlock

    monkeypatch.setattr(config, "CLARIFICATION_DEADLOCK_RELEASE", False)
    plan = _clarifying_plan(rate=88.0, branch="علمي")
    _release_clarification_deadlock(
        plan, None, {"status": "needs_clarification"}, question="نعم",
    )

    assert plan.requires_clarification is True


# ── T1 / T7 — اكتمال القائمة وتكرارها وتجميعها ───────────────────────────

def test_t1_duplicate_program_rows_collapse_on_faculty_and_degree():
    """«اللغة العربية — الآداب — دكتوراه» ظهرت مرتين في السجل الحي."""
    from app.semantic_set_contract import _complete_program_set

    rows = [
        {
            "record_type": "academic_program", "faculty": "كلية الآداب",
            "program": "اللغة العربية", "degree_level": "doctorate",
        },
        {  # نفس السجل واصلاً من مقطعٍ ثانٍ، بلا canonical_id
            "record_type": "academic_program", "faculty": "كلية الآداب",
            "program": "اللغة العربية", "degree_level": "doctorate",
        },
        {  # اسمٌ متطابق في كليةٍ أخرى — يجب ألا ينهار مع سابقه
            "record_type": "academic_program", "faculty": "كلية التربية",
            "program": "اللغة العربية", "degree_level": "doctorate",
        },
    ]

    class _Store:
        def list_files(self):
            return [{"collection": "academic_programs"}]

        def chunks_of(self, _collection):
            return ["a", "b", "c"]

        def candidate_metadata_for_chunks(self, _chunks):
            return rows

    plan = SimpleNamespace(
        original_question="ايش في تخصصات عندكم في الجامعة؟",
        claims=[SimpleNamespace(
            canonical_field="programs", entity=None,
            answer_type="list", scope={},
        )],
        entities={},
        expected_answer_type="list",
    )

    chunk = _complete_program_set(SimpleNamespace(_uploaded=_Store()), plan, None)

    assert chunk is not None
    assert "عدد البرامج الفريدة: 2" in chunk
    assert plan.verified_result_set["unique_count"] == 2


def test_t7_faculty_spelling_variants_do_not_duplicate_a_program():
    """المدونة تكتب الكلية بصيغتين، فظهر البرنامج الواحد مرتين حيّاً."""
    from app.semantic_set_contract import _complete_program_set

    rows = [
        {
            "record_type": "academic_program", "faculty": "كلية الآداب",
            "program": "الجغرافيا", "degree_level": "bachelor",
        },
        {
            "record_type": "academic_program", "faculty": "الآداب",
            "program": "الجغرافيا", "degree_level": "bachelor",
        },
    ]

    class _Store:
        def list_files(self):
            return [{"collection": "academic_programs"}]

        def chunks_of(self, _collection):
            return ["a", "b"]

        def candidate_metadata_for_chunks(self, _chunks):
            return rows

    plan = SimpleNamespace(
        original_question="ايش في تخصصات عندكم في الجامعة؟",
        claims=[SimpleNamespace(
            canonical_field="programs", entity=None,
            answer_type="list", scope={},
        )],
        entities={},
        expected_answer_type="list",
    )

    chunk = _complete_program_set(SimpleNamespace(_uploaded=_Store()), plan, None)

    assert "عدد البرامج الفريدة: 1" in chunk


def test_structured_field_paths_are_flagged_if_they_reach_the_answer():
    """أجوبةٌ حيّة طبعت «data.credit_hour_fee: 28» بعد تشديد الإسناد."""
    findings = answer_check.exposed_internal_metadata(
        "رسوم الساعة 28 ديناراً ( data.credit_hour_fee: 28 ) والحد الأدنى "
        "80% ( data.admission_criteria.min_high_school_percentage: 80 )"
    )

    assert findings, "مسار الحقل المهيكل يجب أن يُرصد بوصفه ميتاداتا داخلية"


def test_t7_roster_is_grouped_by_faculty_and_labelled_by_degree():
    """الدور 5 كان تفريغاً مسطّحاً من تسعين سطراً بلا بنية ولا وسم مرحلة."""
    from app.semantic_set_contract import _complete_program_set

    rows = [
        {
            "record_type": "academic_program", "faculty": "كلية الهندسة",
            "program": "هندسة الحاسوب", "degree_level": "bachelor",
        },
        {
            "record_type": "academic_program", "faculty": "كلية الهندسة",
            "program": "الهندسة المدنية", "degree_level": "bachelor",
        },
        {
            "record_type": "academic_program", "faculty": "كلية الآداب",
            "program": "اللغة العربية", "degree_level": "doctorate",
        },
    ]

    class _Store:
        def list_files(self):
            return [{"collection": "academic_programs"}]

        def chunks_of(self, _collection):
            return ["a", "b", "c"]

        def candidate_metadata_for_chunks(self, _chunks):
            return rows

    plan = SimpleNamespace(
        original_question="ايش في تخصصات عندكم في الجامعة؟",
        claims=[SimpleNamespace(
            canonical_field="programs", entity=None,
            answer_type="list", scope={},
        )],
        entities={},
        expected_answer_type="list",
    )

    chunk = _complete_program_set(SimpleNamespace(_uploaded=_Store()), plan, None)

    assert "كلية الهندسة (2):" in chunk
    assert "كلية الآداب (1):" in chunk
    assert "هندسة الحاسوب — بكالوريوس" in chunk
    assert "اللغة العربية — دكتوراه" in chunk
    assert "عدد الكليات: 2" in chunk


# ── T5 — تعداد أعضاء مجموعة معروفة ───────────────────────────────────────

def test_t5_faculty_enumeration_produces_a_verified_countable_set():
    """الدور 12 أعاد برنامجين من أحد عشر وأعلن أن التسعة بلا حد أدنى.

    التعداد المهيكل يجعل العدد قابلاً للتحقق بدل أن يكون سرداً حراً.
    """
    from app.semantic_set_contract import _complete_program_set

    rows = [
        {
            "record_type": "academic_program", "faculty": "كلية الهندسة",
            "program": name, "degree_level": "bachelor",
        }
        for name in (
            "الهندسة المدنية", "الهندسة الصناعية", "الهندسة الكهربائية",
            "الهندسة الميكانيكية", "الهندسة البيئية", "هندسة الحاسوب",
        )
    ]

    class _Store:
        def list_files(self):
            return [{"collection": "academic_programs"}]

        def chunks_of(self, _collection):
            return ["x"] * len(rows)

        def candidate_metadata_for_chunks(self, _chunks):
            return rows

    plan = SimpleNamespace(
        original_question="ايش معدلات القبول في كلية الهندسة؟",
        claims=[SimpleNamespace(
            canonical_field="programs", entity="الهندسة",
            answer_type="list", scope={"degree_level": "bachelor"},
        )],
        entities={"faculty": "كلية الهندسة", "degree_level": "bachelor"},
        expected_answer_type="list",
    )

    chunk = _complete_program_set(SimpleNamespace(_uploaded=_Store()), plan, None)

    assert chunk is not None
    assert plan.verified_result_set["unique_count"] == 6
    assert plan.verified_result_set["completeness_verified"] is True
    assert len(plan.verified_result_set["members"]) == 6
