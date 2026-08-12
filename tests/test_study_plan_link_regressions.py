import json
from pathlib import Path

import pytest

from app import name_vocabulary
from app.evidence_contract import RELATIONSHIP_UNRESOLVED, SUPPORTED, build_evidence_map
from app.kb_v2 import build_evidence_text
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
