from __future__ import annotations

import pytest

from app import name_vocabulary, query_rewrite
from app.chatbot import IUGChatbot
from app.conversation_frame import build_query_plan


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
