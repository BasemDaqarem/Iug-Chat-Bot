from types import SimpleNamespace

import pytest

from app import name_vocabulary
from app.conversation_frame import (
    ClaimRequirement,
    CONTEXT_INDEPENDENT,
    ConversationFrame,
    QueryPlan,
)
from app.domain_router import DomainRoute, project_structured_evidence
from app.evidence_contract import (
    RELATIONSHIP_UNRESOLVED,
    SUPPORTED,
    build_evidence_map,
)


@pytest.fixture(autouse=True)
def _restore_name_vocabulary_after_test():
    previous = name_vocabulary.installed()
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _route():
    return DomainRoute(
        mode="structured_plus_rag",
        domains=["programs"],
        structured_first=True,
        use_wide_retrieval=False,
        use_reranker=True,
        reason="test",
    )


def _plan(question, field="link"):
    return SimpleNamespace(
        original_question=question,
        claims=[SimpleNamespace(
            canonical_field=field,
            resource_type=("study_plan" if field == "link" else None),
        )],
    )


def test_program_plan_projection_keeps_exact_study_plan_url():
    chunk = (
        "[ملف: academic_programs.json]\n"
        "النطاق: faculty: كلية تكنولوجيا المعلومات؛ program: تطوير البرمجيات؛ "
        "degree_level: bachelor\n"
        "data.program_name: تطوير البرمجيات\n"
        "data.credit_hour_fee: 25\n"
        "data.study_plan_url: https://tinyurl.com/29wpjtgq"
    )

    projected = project_structured_evidence(
        _route(),
        [chunk],
        plan=_plan("هات خطة تخصص تطوير البرمجيات."),
    )

    assert len(projected) == 1
    assert "program: تطوير البرمجيات" in projected[0]
    assert "data.study_plan_url: https://tinyurl.com/29wpjtgq" in projected[0]
    assert "data.credit_hour_fee" not in projected[0]


def test_non_plan_program_projection_does_not_expand_to_study_plan_url():
    chunk = (
        "[ملف: academic_programs.json]\n"
        "data.program_name: تطوير البرمجيات\n"
        "data.study_plan_url: https://tinyurl.com/29wpjtgq"
    )

    projected = project_structured_evidence(
        _route(),
        [chunk],
        plan=_plan("ما معلومات تخصص تطوير البرمجيات؟", field="programs"),
    )

    assert len(projected) == 1
    assert "data.study_plan_url" not in projected[0]


def _link_plan(program):
    claim = ClaimRequirement(
        claim_id="claim_link",
        surface_text=f"هات خطة {program}",
        canonical_field="link",
        entity=program,
        scope={"degree_level": "bachelor"},
        answer_type="exact_link",
        time_state="indexed",
        retrieval_query=f"رابط خطة {program}",
        resource_type="study_plan",
        entity_kind="program",
    )
    frame = ConversationFrame(
        intent="programs",
        reference=program,
        degree_level="bachelor",
        requested_fields=["link"],
        domains=["programs"],
    )
    plan = QueryPlan(
        original_question=f"هات خطة تخصص {program}.",
        standalone_query=f"رابط خطة تخصص {program}",
        context_mode=CONTEXT_INDEPENDENT,
        intent="programs",
        domains=["programs"],
        entities={"program": program, "degree_level": "bachelor"},
        expected_answer_type="exact_link",
        is_followup=False,
        is_ambiguous=False,
        is_compound=False,
        is_list_question=False,
        route="fast_rag",
        needs_reranking=True,
        needs_query_expansion=False,
        claims=[claim],
    )
    return frame, plan


def _program_evidence(program, url):
    return (
        "[ملف: academic_programs.json]\n"
        f"النطاق: faculty: كلية الاختبار؛ program: {program}؛ "
        "degree_level: bachelor\n"
        f"data.program_name: {program}\n"
        f"data.study_plan_url: {url}"
    )


def test_study_plan_link_is_supported_only_by_same_program_record():
    name_vocabulary.install(name_vocabulary.build([
        {"scope": {
            "faculty": "كلية الاختبار",
            "program": "هندسة الذكاء الاصطناعي",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الاختبار",
            "program": "هندسة النظم الذكية (عام)",
            "degree_level": "bachelor",
        }},
    ]))
    frame, plan = _link_plan("هندسة الذكاء الاصطناعي")

    correct = build_evidence_map(
        plan,
        frame,
        [_program_evidence(
            "هندسة الذكاء الاصطناعي", "https://example.test/ai"
        )],
    )
    wrong = build_evidence_map(
        plan,
        frame,
        [_program_evidence(
            "هندسة النظم الذكية (عام)", "https://example.test/smart"
        )],
    )

    assert correct.evidence_state == SUPPORTED
    assert wrong.evidence_state == RELATIONSHIP_UNRESOLVED
    assert wrong.claim_coverage["claim_link"]["matched_parent_entity"] is None


def test_typed_plan_followup_does_not_depend_on_original_surface_wording():
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {
            "faculty": "كلية الهندسة",
            "program": "الهندسة المعمارية",
            "degree_level": "bachelor",
        },
    }]))
    frame, plan = _link_plan("الهندسة المعمارية")
    plan.original_question = "رابط خطتها؟"

    evidence = build_evidence_map(
        plan,
        frame,
        [_program_evidence(
            "الهندسة المعمارية", "https://example.test/architecture"
        )],
    )

    assert evidence.evidence_state == SUPPORTED


def test_entityless_program_plan_url_is_never_supported():
    claim = ClaimRequirement(
        claim_id="claim_link",
        surface_text="رابط خطتها؟",
        canonical_field="link",
        entity=None,
        scope={"degree_level": "bachelor"},
        answer_type="exact_link",
        time_state="indexed",
        retrieval_query="رابط خطة البرنامج",
        resource_type="study_plan",
        entity_kind="program",
    )
    frame, plan = _link_plan("الهندسة المعمارية")
    plan.claims = [claim]
    plan.entities.pop("program", None)

    evidence = build_evidence_map(
        plan,
        frame,
        [_program_evidence(
            "برنامج آخر", "https://example.test/another-program"
        )],
    )

    assert evidence.evidence_state == RELATIONSHIP_UNRESOLVED
    assert evidence.claim_coverage["claim_link"]["resolved"] is False


def test_general_business_plan_never_binds_english_variant_url():
    name_vocabulary.install(name_vocabulary.build([
        {"scope": {
            "faculty": "كلية الاختبار",
            "program": "إدارة الأعمال",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الاختبار",
            "program": "إدارة الأعمال (الدراسة باللغة الإنجليزية)",
            "degree_level": "bachelor",
        }},
    ]))
    frame, plan = _link_plan("إدارة الأعمال")

    evidence_map = build_evidence_map(
        plan,
        frame,
        [_program_evidence(
            "إدارة الأعمال (الدراسة باللغة الإنجليزية)",
            "https://example.test/business-en",
        )],
    )

    assert evidence_map.evidence_state == RELATIONSHIP_UNRESOLVED
    assert evidence_map.claim_coverage["claim_link"]["resolved"] is False
