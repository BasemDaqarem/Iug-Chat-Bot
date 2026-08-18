import json
from pathlib import Path

import pytest

from app import name_vocabulary, query_rewrite
from app.rag_context import pack_claim_context

_pack_claim_context = pack_claim_context
from app.conversation_frame import build_query_plan
from app.evidence_contract import RELATIONSHIP_UNRESOLVED, SUPPORTED, build_evidence_map
from app.kb_v2 import build_evidence_text, build_projection
from app.rag_agent import plan_rag_actions
from app.uploaded_files import UploadedFilesStore
from tests.test_study_plan_context_projection import (
    _link_plan,
    _route,
)
from app.domain_router import project_structured_evidence


EXPECTED_BACHELOR_PLAN_LINKS = {
    "الهندسة الكهربائية": "https://tinyurl.com/2ybtuzfk",
    "هندسة النظم الذكية (عام)": "https://tinyurl.com/22ubzlgq",
    "علم الحاسوب": "https://tinyurl.com/2d73yt6y",
    "الكيمياء": "https://tinyurl.com/25g7m3dq",
    "تطوير البرمجيات": "https://tinyurl.com/29wpjtgq",
    "الطب البشري": "https://tinyurl.com/2y9p6a36",
    "الحاسوب وأساليب تدريسه": "https://tinyurl.com/2byst9ug",
}

PLAN_QUESTIONS = {
    "الهندسة الكهربائية": "بدي خطة الهندسة الكهربائية الرسمية.",
    "هندسة النظم الذكية (عام)": "اعطيني خطة هندسة النظم الذكية.",
    "علم الحاسوب": "اعطيني رابط الخطة الدراسية لعلم الحاسوب.",
    "الكيمياء": "وين خطة الكيمياء في كلية العلوم؟",
    "تطوير البرمجيات": "هات خطة تخصص تطوير البرمجيات.",
    "الطب البشري": "اعطيني رابط خطة الطب البشري.",
    "الحاسوب وأساليب تدريسه": "هات الخطة الدراسية للحاسوب وأساليب تدريسه.",
}


@pytest.fixture(scope="module")
def academic_records():
    path = Path(__file__).resolve().parents[1] / "exports" / "academic_programs.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _restore_name_vocabulary_after_test():
    previous = name_vocabulary.installed()
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _bachelor_record(records, program):
    return next(
        record for record in records
        if record.get("record_type") == "academic_program"
        and (record.get("scope") or {}).get("degree_level") == "bachelor"
        and (record.get("scope") or {}).get("program") == program
    )


def _projected_store(records):
    projection = build_projection(records, "academic_programs")
    store = UploadedFilesStore()
    store._chunks = {
        "academic_programs": [item.evidence_text for item in projection]
    }
    store._v2_meta = {
        "academic_programs": [item.metadata for item in projection]
    }
    return store


@pytest.mark.parametrize(
    ("program", "expected_url"), EXPECTED_BACHELOR_PLAN_LINKS.items()
)
def test_known_bachelor_plan_links_reach_projection_and_evidence_contract(
    academic_records, program, expected_url,
):
    record = _bachelor_record(academic_records, program)
    name_vocabulary.install(name_vocabulary.build(academic_records))
    evidence = build_evidence_text(record, "academic_programs")
    frame, plan = _link_plan(program)

    projection = project_structured_evidence(
        _route(), [evidence], plan=plan,
    )
    evidence_map = build_evidence_map(plan, frame, [evidence])

    assert record["data"]["study_plan_url"] == expected_url
    assert expected_url in projection[0]
    assert evidence_map.evidence_state == SUPPORTED


@pytest.mark.parametrize(
    ("program", "expected_url"), EXPECTED_BACHELOR_PLAN_LINKS.items()
)
def test_exact_study_plan_lookup_returns_only_the_named_program_record(
    academic_records, program, expected_url,
):
    name_vocabulary.install(name_vocabulary.build(academic_records))
    store = _projected_store(academic_records)

    evidence = store.study_plan_evidence(
        PLAN_QUESTIONS[program],
        degree_level="bachelor",
    )

    assert len(evidence) == 1
    assert expected_url in evidence[0]
    assert f"program: {program}" in evidence[0]


@pytest.mark.parametrize(
    ("question", "program", "expected_url"),
    [
        ("بدي خطة الطب", "الطب البشري", "https://tinyurl.com/2y9p6a36"),
        (
            "بدي خطة النظم الذكية؟؟",
            "هندسة النظم الذكية (عام)",
            "https://tinyurl.com/22ubzlgq",
        ),
    ],
)
def test_shorthand_plan_reaches_the_same_program_link_evidence(
    academic_records, question, program, expected_url,
):
    name_vocabulary.install(name_vocabulary.build(academic_records))
    store = _projected_store(academic_records)
    frame, plan = build_query_plan(question, [])

    assert [(claim.canonical_field, claim.entity) for claim in plan.claims] == [
        ("link", program),
    ]
    evidence = store.study_plan_evidence(
        plan.original_question,
        program=plan.claims[0].entity,
        degree_level="bachelor",
    )
    evidence_map = build_evidence_map(plan, frame, evidence)
    prompt_chunks = _pack_claim_context(
        evidence,
        evidence,
        evidence_map.claim_coverage,
        max_chars=1200,
    )

    assert len(evidence) == 1
    assert expected_url in evidence[0]
    assert expected_url in "\n".join(prompt_chunks)
    assert f"program: {program}" in evidence[0]
    assert evidence_map.evidence_state == SUPPORTED


def test_ambiguous_plan_shorthand_does_not_select_a_program_record(
    academic_records,
):
    name_vocabulary.install(name_vocabulary.build(academic_records))
    store = _projected_store(academic_records)
    question = "بدي خطة الحاسوب"
    _frame, plan = build_query_plan(question, [])

    assert all(claim.canonical_field != "link" for claim in plan.claims)
    assert store.study_plan_evidence(
        question,
        program=None,
        degree_level="bachelor",
    ) == []


def test_exact_plan_record_reaches_small_final_context_without_reranking(
    academic_records,
):
    program = "الهندسة الكهربائية"
    expected_url = EXPECTED_BACHELOR_PLAN_LINKS[program]
    name_vocabulary.install(name_vocabulary.build(academic_records))
    store = _projected_store(academic_records)
    frame, plan = _link_plan(program)
    evidence = store.study_plan_evidence(
        plan.original_question,
        degree_level="bachelor",
    )
    irrelevant = [f"[ملف: ضجيج-{index}]\n" + ("س" * 900) for index in range(4)]
    contract = build_evidence_map(plan, frame, [*evidence, *irrelevant])

    prompt_chunks = _pack_claim_context(
        [*evidence, *irrelevant],
        evidence,
        contract.claim_coverage,
        max_chars=1200,
    )
    agent = plan_rag_actions(
        plan,
        frame,
        _route(),
        has_authoritative_evidence=True,
        safety_directive=False,
    )

    assert expected_url in "\n".join(prompt_chunks)
    assert agent.use_hybrid_retrieval is False
    assert agent.use_reranker is False
    assert agent.allow_evidence_retry is False


def test_missing_ai_plan_never_binds_smart_energy_plan(academic_records):
    ai = _bachelor_record(academic_records, "هندسة الذكاء الاصطناعي")
    smart_energy = _bachelor_record(
        academic_records, "هندسة النظم الذكية / أنظمة الطاقة الذكية"
    )
    name_vocabulary.install(name_vocabulary.build(academic_records))
    frame, plan = _link_plan("هندسة الذكاء الاصطناعي")

    evidence_map = build_evidence_map(
        plan,
        frame,
        [build_evidence_text(smart_energy, "academic_programs")],
    )

    assert "study_plan_url" not in ai["data"]
    assert smart_energy["data"]["study_plan_url"] == "https://tinyurl.com/28frfpoa"
    assert evidence_map.evidence_state == RELATIONSHIP_UNRESOLVED


def test_arabic_business_variant_never_inherits_english_plan(academic_records):
    arabic = _bachelor_record(
        academic_records, "إدارة الأعمال (الدراسة باللغة العربية)"
    )
    english = _bachelor_record(
        academic_records, "إدارة الأعمال (الدراسة باللغة الإنجليزية)"
    )
    name_vocabulary.install(name_vocabulary.build(academic_records))
    frame, plan = _link_plan("إدارة الأعمال (الدراسة باللغة العربية)")

    evidence_map = build_evidence_map(
        plan,
        frame,
        [build_evidence_text(english, "academic_programs")],
    )

    assert "study_plan_url" not in arabic["data"]
    assert english["data"]["study_plan_url"] == "https://tinyurl.com/2dl6x5v2"
    assert evidence_map.evidence_state == RELATIONSHIP_UNRESOLVED


def test_exact_lookup_does_not_choose_a_business_language_variant(
    academic_records,
):
    name_vocabulary.install(name_vocabulary.build(academic_records))
    store = _projected_store(academic_records)

    ambiguous = store.study_plan_evidence(
        "بدي خطة إدارة الأعمال للبكالوريوس",
        degree_level="bachelor",
    )
    arabic = store.study_plan_evidence(
        "بدي خطة إدارة الأعمال (الدراسة باللغة العربية)",
        degree_level="bachelor",
    )
    chatbot_like_ambiguous = store.study_plan_evidence(
        "بدي خطة إدارة الأعمال للبكالوريوس",
        program=query_rewrite.resolve_study_plan_program(
            "بدي خطة إدارة الأعمال للبكالوريوس",
        ),
        degree_level="bachelor",
    )
    chatbot_like_arabic = store.study_plan_evidence(
        "بدي خطة إدارة الأعمال (الدراسة باللغة العربية)",
        program=query_rewrite.resolve_study_plan_program(
            "بدي خطة إدارة الأعمال (الدراسة باللغة العربية)",
        ),
        degree_level="bachelor",
    )

    assert ambiguous == []
    assert chatbot_like_ambiguous == []
    assert len(arabic) == 1
    assert len(chatbot_like_arabic) == 1
    assert "إدارة الأعمال (الدراسة باللغة العربية)" in arabic[0]
    assert "إدارة الأعمال (الدراسة باللغة العربية)" in chatbot_like_arabic[0]
    assert "https://tinyurl.com/2dl6x5v2" not in arabic[0]
    assert "https://tinyurl.com/2dl6x5v2" not in chatbot_like_arabic[0]


def test_exact_lookup_keeps_missing_ai_link_separate_from_smart_systems(
    academic_records,
):
    name_vocabulary.install(name_vocabulary.build(academic_records))
    store = _projected_store(academic_records)

    evidence = store.study_plan_evidence(
        "هات خطة هندسة الذكاء الاصطناعي",
        degree_level="bachelor",
    )

    assert len(evidence) == 1
    assert "هندسة الذكاء الاصطناعي" in evidence[0]
    assert "https://tinyurl.com/28frfpoa" not in evidence[0]
