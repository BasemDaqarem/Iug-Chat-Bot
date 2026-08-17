import pytest

from app import name_vocabulary, query_rewrite
from app.conversation_frame import build_query_plan


@pytest.fixture
def study_plan_vocabulary():
    previous = name_vocabulary.installed()
    records = [
        {"scope": {
            "faculty": "كلية الطب", "program": "الطب البشري",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الهندسة",
            "program": "هندسة النظم الذكية (عام)",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الهندسة",
            "program": "هندسة النظم الذكية / أنظمة الطاقة الذكية",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الهندسة", "program": "هندسة الحاسوب",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الهندسة", "program": "الهندسة الكهربائية",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية تكنولوجيا المعلومات", "program": "علم الحاسوب",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية التربية",
            "program": "الحاسوب وأساليب تدريسه",
            "degree_level": "bachelor",
        }},
    ]
    name_vocabulary.install(name_vocabulary.build(records))
    try:
        yield
    finally:
        name_vocabulary.install(previous)


@pytest.mark.parametrize(
    "question",
    [
        "هات خطة تخصص تطوير البرمجيات.",
        "اعطيني الخطة الدراسية لعلم الحاسوب.",
        "بدي خطة مساق الرياضيات.",
    ],
)
def test_academic_plan_request_is_exposed_as_a_link_request(question):
    rewritten = query_rewrite.canonicalize_study_plan_request(question)

    assert rewritten != question
    assert "رابط" in rewritten
    assert query_rewrite.is_study_plan_query(question)


@pytest.mark.parametrize(
    "question",
    [
        "ايش بلزمني عشان اسجل هندسة معمارية من معدل وسعر وشروط ورابط التسجيل؟",
        "هات خطة التسجيل للفصل القادم.",
        "ما هي خطة الجامعة الاستراتيجية؟",
    ],
)
def test_non_academic_plan_questions_are_not_rewritten(question):
    assert query_rewrite.canonicalize_study_plan_request(question) == question


def test_effective_plan_question_builds_a_link_claim():
    question = "هات خطة تخصص تطوير البرمجيات."
    frame, plan = build_query_plan(question, [])

    assert "link" in frame.requested_fields
    assert [claim.canonical_field for claim in plan.claims] == ["link"]
    assert plan.claims[0].resource_type == "study_plan"
    assert "رابط" in query_rewrite.effective_conversation_question(
        question, question,
    )


@pytest.mark.parametrize(
    ("question", "program"),
    [
        ("بدي خطة الطب", "الطب البشري"),
        ("بدي خطة النظم الذكية؟؟", "هندسة النظم الذكية (عام)"),
    ],
)
def test_corpus_unique_plan_shorthand_builds_one_link_claim(
    study_plan_vocabulary, question, program,
):
    frame, plan = build_query_plan(question, [])

    assert query_rewrite.resolve_study_plan_program(question) == program
    assert query_rewrite.canonicalize_study_plan_request(question) != question
    assert frame.requested_fields == ["link"]
    assert [(claim.canonical_field, claim.entity) for claim in plan.claims] == [
        ("link", program),
    ]


def test_ambiguous_program_fragment_is_not_promoted_to_a_plan_link(
    study_plan_vocabulary,
):
    question = "بدي خطة الحاسوب"

    assert query_rewrite.resolve_study_plan_program(question) is None
    assert query_rewrite.canonicalize_study_plan_request(question) == question


def test_plan_link_reference_is_a_typed_academic_resource():
    question = "رابط خطتها؟"

    assert query_rewrite.is_study_plan_reference(question)
    assert query_rewrite.is_academic_study_plan_request(question)
    assert query_rewrite.canonicalize_study_plan_request(question) == question


def test_unique_colloquial_program_surface_resolves_only_inside_plan_scope(
    study_plan_vocabulary,
):
    question = "ي رابط خطة هندسة الكهرباء"

    assert query_rewrite.resolve_study_plan_program(question) == (
        "الهندسة الكهربائية"
    )
    frame, plan = build_query_plan(question, [])
    assert frame.requested_fields == ["link"]
    assert plan.claims[0].entity == "الهندسة الكهربائية"
    assert plan.claims[0].resource_type == "study_plan"
    assert plan.claims[0].entity_kind == "program"
