from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import name_vocabulary, query_rewrite
from app.advantage_continuity_contract import (
    _advantage_evidence_priority,
    advantage_evidence_denial,
)
from app.chatbot import IUGChatbot
from app.conversation_frame import build_query_plan
from app.rag_retrieval import search_claims_for_plan
from app.rag_preparation import _academic_program_comparison_instruction


@pytest.fixture(autouse=True)
def _academic_vocabulary():
    previous = name_vocabulary.installed()
    records = [
        {
            "scope": {
                "faculty": "كلية الآداب",
                "program": "اللغة العربية",
                "degree_level": "bachelor",
            },
            "data": {"program_name": "اللغة العربية"},
        },
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية (عام)",
                "degree_level": "bachelor",
            },
            "data": {"program_name": "الهندسة المعمارية (عام)"},
        },
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية / تصميم داخلي",
                "degree_level": "bachelor",
            },
            "data": {
                "program_name": "الهندسة المعمارية / تصميم داخلي",
            },
        },
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية",
                "degree_level": "masters",
            },
            "data": {"program_name": "الهندسة المعمارية"},
        },
    ]
    name_vocabulary.install(name_vocabulary.build(records))
    try:
        yield
    finally:
        name_vocabulary.install(previous)


@pytest.mark.parametrize(
    ("question", "program"),
    [
        (
            "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وشروط "
            "ورابط التسجيل؟",
            "اللغة العربية",
        ),
        (
            "ايش بلزمني عشان اسجل هندسة معمارية من معدل وسعر وشروط "
            "ورابط التسجيل؟",
            "الهندسة المعمارية (عام)",
        ),
    ],
)
def test_named_program_admission_bundle_is_closed_without_clarification(
    question, program,
):
    frame, plan = build_query_plan(question, [])

    claims = {claim.canonical_field: claim for claim in plan.claims}
    assert set(claims) == {
        "admission_cutoff", "fee", "requirements", "link",
    }
    assert frame.degree_level == "bachelor"
    assert plan.unresolved_clauses == []
    assert plan.requires_clarification is False
    assert plan.needs_semantic_planner is False
    assert plan.preferred_collections == ["admissions_and_registration"]
    assert all(
        claim.scope["degree_level"] == "bachelor"
        for claim in claims.values()
    )
    assert claims["fee"].entity == program
    assert claims["admission_cutoff"].entity == program
    assert claims["requirements"].entity == program
    assert claims["link"].entity is None
    assert "تقديم طلب الالتحاق للطالب الجديد" in claims[
        "link"
    ].retrieval_query


@pytest.mark.parametrize(
    "question",
    [
        "ليش اختار الجامعة الإسلامية وما اختار جامعة ثانية؟",
        "بدي اعرف مميزات الجامعة الي ممكن تخليني ارغب اسجل فيها",
    ],
)
def test_host_university_advantage_request_is_answerable_without_clarification(
    question,
):
    _frame, plan = build_query_plan(question, [])

    assert len(plan.claims) == 1
    assert plan.claims[0].canonical_field == "general"
    assert plan.claims[0].answer_type in {"list", "explanation"}
    assert "مميزات الجامعة الإسلامية بغزة" in plan.claims[0].retrieval_query
    assert "الاعتراف والاعتماد" in plan.claims[0].retrieval_query
    assert "التصنيف الجامعي" in plan.claims[0].retrieval_query
    assert plan.unresolved_clauses == []
    assert plan.requires_clarification is False
    assert plan.preferred_collections == ["university_profile"]


def test_bare_registration_still_requires_clarification():
    _frame, plan = build_query_plan("كيف أسجل؟", [])

    assert plan.claims == []
    assert plan.requires_clarification is True


def test_registration_trouble_is_not_reclassified_as_advantages():
    _frame, plan = build_query_plan("ليش ما بقدر أسجل في الجامعة؟", [])

    assert all(
        "مميزات الجامعة الإسلامية" not in claim.retrieval_query
        for claim in plan.claims
    )
    assert not any(
        claim.canonical_field == "general"
        and claim.answer_type in {"list", "explanation"}
        for claim in plan.claims
    )


def test_course_registration_remains_course_registration():
    _frame, plan = build_query_plan("كيف اسجل مساق اللغة العربية؟", [])

    assert plan.requires_clarification is False
    assert any(claim.canonical_field == "procedures" for claim in plan.claims)
    assert all(claim.scope["degree_level"] is None for claim in plan.claims)


def test_admission_bundle_resolves_registration_lifecycle_from_its_fields():
    question = (
        "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وشروط "
        "ورابط التسجيل؟"
    )

    assert query_rewrite.registration_stage(question) == (
        "new_student_application"
    )


def test_admission_bundle_keeps_program_facts_but_hides_plan_resources():
    question = (
        "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وشروط "
        "ورابط التسجيل؟"
    )
    programme = (
        "[ملف: academic_programs.json]\n"
        "data.program_name: اللغة العربية\n"
        "data.credit_hour_fee: 18\n"
        "data.study_plan_url: https://example.test/arabic-plan"
    )
    application = (
        "[ملف: admissions.json]\n"
        "خطوات طالب جديد وتعبئة طلب الالتحاق\n"
        "المصدر: https://example.test/new-student"
    )
    course = (
        "[ملف: registration.json]\n"
        "التسجيل الفصلي وتسجيل المساقات من الجدول الدراسي"
    )

    chunks, applied = query_rewrite.prefer_registration_stage_chunks(
        question, [programme, application, course],
    )

    assert applied is True
    assert len(chunks) == 2
    assert "data.credit_hour_fee: 18" in chunks[0]
    assert "study_plan_url" not in chunks[0]
    assert "https://example.test/new-student" in chunks[1]
    assert all("التسجيل الفصلي" not in chunk for chunk in chunks)


def test_semantic_assist_cannot_erase_code_owned_source_preferences():
    question = (
        "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وشروط "
        "ورابط التسجيل؟"
    )
    frame, plan = build_query_plan(question, [])
    semantic = {
        "status": "applied",
        "confidence": 1.0,
        "confidence_by_dimension": {
            "context": 1.0,
            "domain": 1.0,
            "entity": 1.0,
            "request": 1.0,
            "scope": 1.0,
        },
        "entities": {},
        "claims": [],
        "domains": ["admissions", "fees", "contacts"],
        "requested_fields": [
            "admission_cutoff", "fee", "requirements", "link",
        ],
        "preferred_collections": [],
        "preferred_record_types": [],
        "metadata_filters": {},
        "needs_clarification": False,
        "unresolved_clauses": [],
        "operation": "lookup",
    }

    assert IUGChatbot._apply_semantic_plan_base(plan, frame, semantic) is True
    assert plan.preferred_collections == ["admissions_and_registration"]


def test_general_academic_comparison_allows_bounded_field_explanation():
    plan = SimpleNamespace(
        expected_answer_type="comparison",
        claims=[
            SimpleNamespace(
                canonical_field="programs",
                entity="علوم البحار",
                answer_type="compare",
            ),
            SimpleNamespace(
                canonical_field="programs",
                entity="علوم الأرض والبيئة",
                answer_type="compare",
            ),
        ],
    )

    instruction = _academic_program_comparison_instruction(plan)

    assert instruction is not None
    assert "معرفتك العامة المستقرة" in instruction
    assert "لا تنسب مقررات" in instruction
    assert "اختزال المقارنة إلى الاسمين" in instruction


def test_fee_only_comparison_stays_evidence_only():
    plan = SimpleNamespace(
        expected_answer_type="comparison",
        claims=[
            SimpleNamespace(
                canonical_field="fee",
                entity="علوم البحار",
                answer_type="compare",
            ),
            SimpleNamespace(
                canonical_field="fee",
                entity="علوم الأرض والبيئة",
                answer_type="compare",
            ),
        ],
    )

    assert _academic_program_comparison_instruction(plan) is None


def _prepared_advantage_batch(count: int = 8) -> dict:
    return {
        "retrieval_metadata": {
            "concept_result_set": {
                "version": "advantage-evidence-continuity-v1",
                "concept": "advantages",
                "current_batch_count": count,
            }
        }
    }


def test_nonempty_advantage_batch_rejects_bare_evidence_denial():
    answer = (
        "لا توجد في الأدلة المسترجعة قائمة مفصلة بمميزات الجامعة؛ "
        "راجع الموقع الرسمي."
    )

    assert advantage_evidence_denial(answer, _prepared_advantage_batch())


def test_advantage_evidence_prioritizes_student_decision_factors():
    ranking = (
        "[ملف: university_profile]\n"
        "حلت الجامعة في تصنيف QS العربي في المرتبة 83."
    )
    transfer = (
        "[ملف: admissions_and_registration]\n"
        "يشترط في التحويل أن تكون الجامعة السابقة معترفاً بها."
    )

    assert _advantage_evidence_priority(ranking) > (
        _advantage_evidence_priority(transfer)
    )


def test_soft_source_preference_reserves_a_source_specific_retrieval_wave():
    calls = []
    general = ["global-1", "global-2", "global-3"]
    preferred = ["profile-ranking", "profile-accreditation"]

    class Store:
        @staticmethod
        def candidate_metadata_for_chunks(values):
            return [
                {
                    "source": (
                        "university_profile"
                        if value.startswith("profile-")
                        else "other"
                    )
                }
                for value in values
            ]

    class Bot:
        _uploaded = Store()

        @staticmethod
        def _metadata_filter_for_claim(_plan, _claim):
            return None

        @staticmethod
        def _search_all_for_question(
            _query, _limit, allowed_collections, _metadata_filter=None,
        ):
            scope = (
                None
                if allowed_collections is None
                else frozenset(allowed_collections)
            )
            calls.append(scope)
            return preferred if scope == frozenset({"university_profile"}) else general

    claim = SimpleNamespace(
        retrieval_query="مميزات الجامعة",
        canonical_field="general",
    )
    plan = SimpleNamespace(
        claims=[claim],
        standalone_query="مميزات الجامعة",
        preferred_collections=["university_profile"],
        preferred_record_types=[],
        semantic_metadata_filters={},
    )

    values = search_claims_for_plan(Bot(), plan, 5)

    assert calls == [None, frozenset({"university_profile"})]
    assert values == [
        "global-1", "global-2", "profile-ranking",
        "profile-accreditation", "global-3",
    ]


def test_advantage_denial_guard_ignores_empty_batch_and_useful_caveated_list():
    denial = "لا توجد معلومات عن مميزات الجامعة في الأدلة."
    useful = (
        "لا توجد قائمة رسمية موحدة، لكن الأدلة توثق نقاط قوة منها:\n"
        "- الجامعة معترف بها وعضو في اتحادات جامعية.\n"
        "- تضم 171 برنامجاً أكاديمياً و33 مركزاً بحثياً."
    )

    assert not advantage_evidence_denial(denial, _prepared_advantage_batch(0))
    assert not advantage_evidence_denial(useful, _prepared_advantage_batch())


def test_advantage_evidence_denial_triggers_one_llm_retry():
    bot = IUGChatbot.__new__(IUGChatbot)
    answers = iter([
        "لا توجد في الأدلة معلومات مفصلة عن مميزات الجامعة.",
        "- الجامعة معترف بها وتخضع لإشراف وزارة التعليم.\n"
        "- تضم 171 برنامجاً أكاديمياً و33 مركزاً علمياً وبحثياً.",
    ])
    calls = []
    bot._build_user_message = lambda *_args, **_kwargs: (
        "ما مميزات الجامعة الإسلامية؟", None, []
    )
    bot._anchor_active_constraints = lambda message, _prepared: message

    def complete(_system, user_message, **_kwargs):
        calls.append(user_message)
        return next(answers)

    bot._complete_llm = complete
    evidence = (
        "الجامعة الإسلامية مؤسسة أكاديمية مستقلة معترف بها، وتقدم 171 "
        "برنامجاً أكاديمياً وتضم 33 مركزاً علمياً وبحثياً."
    )
    prepared = {
        "system": "أجب من الدليل فقط:\n" + evidence,
        "chunks": [evidence],
        "validation_chunks": [evidence],
        "excluded": [],
        "retrieval_metadata": {
            "conversation_question": "ما مميزات الجامعة الإسلامية؟",
            "query_plan": {
                "context_mode": "independent",
                "requires_clarification": False,
            },
            "evidence_map": {
                "coverage_complete": True,
                "sufficient": True,
                "resolved_fields": ["general"],
                "missing_fields": [],
                "entity_terms": [],
                "unresolved_clauses": [],
            },
            "semantic_planner_call_count": 0,
            "live_policy": "indexed",
            **_prepared_advantage_batch()["retrieval_metadata"],
        },
    }

    answer, _vector, metadata = bot._generate_validated_answer_base(
        prepared, "ما مميزات الجامعة الإسلامية؟", "guest-advantages-test"
    )

    assert answer.startswith("- الجامعة معترف")
    assert len(calls) == 2
    assert "تصحيح إلزامي" in calls[1]
    assert metadata["answer_check_retry"] is True
    assert metadata["llm_generation_count"] == 2


def test_missing_student_branch_rejection_triggers_one_llm_retry():
    bot = IUGChatbot.__new__(IUGChatbot)
    question = "معدلي 81 وبد اتخصص طب في طريقة ممكنة بتخليني اتخصص طب؟"
    answers = iter([
        (
            "معدلك 81% ووضعك «غير مقدم» لا يحقق أيًا من الشرطين، "
            "لذلك لا يمكنك التقدم للطب."
        ),
        (
            "معدلك 81% أقل من حد التقدم 90%، لذلك لا يظهر مسار موثق "
            "للتقدم بهذا المعدل. يلزم رفعه إلى 90% على الأقل، وإذا كنت "
            "من الفرع العلمي يمكنك تقديم الطلب؛ والقبول النهائي غير مضمون."
        ),
    ])
    calls = []
    bot._build_user_message = lambda *_args, **_kwargs: (question, None, [])
    bot._anchor_active_constraints = lambda message, _prepared: message

    def complete(_system, user_message, **_kwargs):
        calls.append(user_message)
        return next(answers)

    bot._complete_llm = complete
    evidence = (
        "[تقييم أهلية مهيكل|admission_eligibility]\n"
        "النتيجة التجميعية: غير مؤهل لأن قيداً واحداً على الأقل فشل\n"
        "قيد المعدل: قيمة الطالب=81.0%؛ المطلوب=90.0%؛ مستوفى=لا\n"
        "قيد الفرع: فرع الطالب=لم يذكره السائل (لا يُعد فشلاً)؛ "
        "الفروع المقبولة=علمي؛ مستوفى=غير محسوم لأن السائل لم يذكر فرعه"
    )
    prepared = {
        "system": "أجب من التقييم المهيكل فقط:\n" + evidence,
        "chunks": [evidence],
        "validation_chunks": [evidence],
        "excluded": [],
        "retrieval_metadata": {
            "conversation_question": question,
            "active_academic_constraints": {"rate": 81, "branch": None},
            "query_plan": {
                "context_mode": "independent",
                "requires_clarification": False,
            },
            "evidence_map": {
                "coverage_complete": True,
                "sufficient": True,
                "resolved_fields": ["admission_cutoff"],
                "missing_fields": [],
                "entity_terms": ["الطب البشري"],
                "unresolved_clauses": [],
            },
            "semantic_planner_call_count": 0,
            "live_policy": "indexed",
        },
    }

    answer, _vector, metadata = bot._generate_validated_answer_base(
        prepared, question, "guest-medicine-unknown-branch-test"
    )

    assert answer.startswith("معدلك 81% أقل")
    assert len(calls) == 2
    assert "عدم ذكر السائل لفرعه" in calls[1]
    assert metadata["answer_check_retry"] is True
    assert metadata["llm_generation_count"] == 2
