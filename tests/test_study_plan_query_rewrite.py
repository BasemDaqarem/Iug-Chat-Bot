import pytest

from app import query_rewrite
from app.conversation_frame import build_query_plan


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
    assert "رابط" in query_rewrite.effective_conversation_question(
        question, question,
    )
