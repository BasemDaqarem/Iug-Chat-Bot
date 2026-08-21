from types import SimpleNamespace

import pytest

from app import name_vocabulary
from app.admissions import ELIGIBILITY_EVALUATOR_VERSION
from app.chatbot import IUGChatbot
from app.conversation_frame import build_query_plan
from app.semantic_slot_contract import (
    _active_result_set_from_summary,
    _clear_stale_plan_slots,
    _result_set_operation,
    _role_hint,
    _validated_model_academic_entities,
    reconcile_semantic_slots,
)


@pytest.fixture(autouse=True)
def _restore_name_vocabulary_after_test():
    previous = name_vocabulary.installed()
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _install_it_collision_vocabulary():
    records = [
        {
            "scope": {"faculty": "كلية تكنولوجيا المعلومات"},
            "data": {"faculty_name": "كلية تكنولوجيا المعلومات"},
            "retrieval": {"aliases": []},
        },
        {
            "scope": {
                "faculty": "كلية تكنولوجيا المعلومات",
                "program": "تكنولوجيا المعلومات",
            },
            "data": {"program_name": "تكنولوجيا المعلومات"},
            "retrieval": {"aliases": ["it", "الايتي"]},
        },
        {
            "scope": {"faculty": "كلية الهندسة", "program": "هندسة الحاسوب"},
            "data": {"program_name": "هندسة الحاسوب"},
            "retrieval": {"aliases": []},
        },
    ]
    name_vocabulary.install(name_vocabulary.build(records))


def _install_architecture_variant_vocabulary():
    records = [
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية (عام)",
                "degree_level": "bachelor",
            },
        },
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية / تصميم داخلي",
                "degree_level": "bachelor",
            },
        },
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية",
                "degree_level": "masters",
            },
        },
    ]
    name_vocabulary.install(name_vocabulary.build(records))


def _install_medicine_vocabulary():
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {
            "faculty": "كلية الطب",
            "program": "الطب البشري",
            "degree_level": "bachelor",
        },
        "data": {
            "faculty_name": "كلية الطب",
            "program_name": "الطب البشري",
        },
    }]))


def test_articleless_program_name_resolves_only_in_unique_faculty_degree_scope():
    _install_architecture_variant_vocabulary()
    vocabulary = name_vocabulary.installed()

    assert vocabulary.unique_program_in_scope(
        "هندسة معمارية",
        faculty="كلية الهندسة",
        degree="bachelor",
    ) == "الهندسة المعمارية (عام)"
    assert vocabulary.unique_program_in_scope(
        "هندسة معمارية",
        faculty=None,
        degree="bachelor",
    ) == "الهندسة المعمارية (عام)"
    assert vocabulary.unique_program_in_scope(
        "هندسة معمارية",
        faculty="كلية الهندسة",
        degree=None,
    ) is None
    assert vocabulary.unique_program_in_scope(
        "هندسة معمارية داخلية",
        faculty="كلية الهندسة",
        degree="bachelor",
    ) is None


def test_semantic_assist_keeps_current_named_program_for_eligibility():
    _install_medicine_vocabulary()
    question = (
        "معدلي 81 وبد اتخصص طب في طريقة ممكنة بتخليني اتخصص طب؟"
    )
    frame, plan = build_query_plan(question, [])
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "confidence": 0.98,
        "confidence_by_dimension": {
            "context": 0.98,
            "domain": 0.98,
            "entity": 0.95,
            "request": 0.98,
            "scope": 0.99,
        },
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["admissions"],
        "requested_fields": ["admission_cutoff"],
        "entities": {},
        "standalone_query": "مفتاح قبول الطب لمعدل 81",
        "claims": [{
            "surface_text": question,
            "canonical_field": "admission_cutoff",
            "entity": None,
            "answer_type": "lookup",
            "confidence": 1.0,
            "refined_query": "مفتاح قبول الطب لمعدل 81",
        }],
        "needs_clarification": False,
        "unresolved_clauses": [],
    }
    raw_model = {
        **semantic,
        "entities": {},
        "claims": [dict(semantic["claims"][0])],
    }

    result = reconcile_semantic_slots(
        semantic,
        question=question,
        raw_model=raw_model,
        deterministic_plan=plan.as_metadata(),
    )
    assert IUGChatbot._apply_semantic_plan(plan, frame, result) is True

    assert result["operation"] == "eligibility"
    assert result["entities"]["program"] == "الطب البشري"
    assert result["claims"][0]["entity"] == "الطب البشري"
    assert result["semantic_slot_contract"]["subject"] == "الطب البشري"
    assert result["semantic_slot_contract"]["role_hint"] == "program"
    assert result["semantic_slot_contract"]["role_source"] == (
        "corpus_validated_deterministic_program"
    )
    assert plan.entities["program"] == "الطب البشري"
    assert plan.claims[0].entity == "الطب البشري"
    recovery = result["semantic_slot_contract"][
        "deterministic_program_recovery"
    ]
    assert recovery["eligibility_operation_restored"] is True


def test_semantic_model_articleless_program_keeps_program_claim_binding():
    _install_architecture_variant_vocabulary()
    effective = {
        "semantic_contract": {"action": "current"},
        "entities": {
            "faculty": "كلية الهندسة",
            "degree_level": "bachelor",
        },
        "claims": [],
    }
    raw_model = {
        "entities": {
            "faculty": "كلية الهندسة",
            "program": "هندسة معمارية",
            "degree_level": "bachelor",
        },
    }

    entities = _validated_model_academic_entities(
        raw_model,
        effective,
        question=(
            "ايش بلزمني عشان اسجل هندسة معمارية من معدل وسعر وشروط "
            "ورابط التسجيل؟"
        ),
    )

    assert entities["program"] == "الهندسة المعمارية (عام)"
    assert entities["faculty"] == "كلية الهندسة"


def _semantic_it_lookup():
    return {
        "status": "applied",
        "decision": "planned",
        "context_mode": "followup",
        "operation": "lookup",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {"faculty": "تكنولوجيا المعلومات"},
        "metadata_filters": {"faculty": "تكنولوجيا المعلومات"},
        "claims": [
            {
                "surface_text": "طيب شو تخصص ال it سمعت فيه بس مفهمتش شو هو",
                "canonical_field": "programs",
                "entity": "تكنولوجيا المعلومات",
                "answer_type": "program_or_list",
                "refined_query": "old engineering + arabic + it",
                "confidence": 0.99,
            }
        ],
        "standalone_query": "old engineering + arabic + it",
    }


def test_current_wording_soft_types_it_as_program_despite_name_collision():
    _install_it_collision_vocabulary()
    semantic = _semantic_it_lookup()

    result = reconcile_semantic_slots(
        semantic,
        question="طيب شو تخصص ال it سمعت فيه بس مفهمتش شو هو",
    )

    assert result["entities"]["program"] == "تكنولوجيا المعلومات"
    assert "faculty" not in result["entities"]
    assert result["metadata_filters"] == {"program": "تكنولوجيا المعلومات"}
    assert result["context_mode"] == "independent"
    assert result["standalone_query"] == "معلومات عن برنامج تكنولوجيا المعلومات"
    contract = result["semantic_slot_contract"]
    assert contract["role_hint"] == "program"
    assert contract["self_contained"] is True
    assert not any(contract["history_dependency"].values())


def test_singular_it_definition_overrides_list_operation_collision():
    _install_it_collision_vocabulary()
    semantic = _semantic_it_lookup()
    semantic["operation"] = "list"
    raw_model = {
        **semantic,
        "confidence": 0.99,
        "needs_clarification": False,
    }

    result = reconcile_semantic_slots(
        semantic,
        question="طيب شو تخصص ال IT؟ سمعت فيه بس مش فاهم شو هو",
        raw_model=raw_model,
    )

    assert result["entities"] == {"program": "تكنولوجيا المعلومات"}
    assert result["operation"] == "lookup"
    assert result["standalone_query"] == "معلومات عن برنامج تكنولوجيا المعلومات"
    assert result["semantic_slot_contract"]["operation_correction"] == {
        "from": "list",
        "to": "lookup",
        "source": "current_singular_program_wording",
    }


def test_plural_programs_in_faculty_soft_types_same_surface_as_faculty():
    _install_it_collision_vocabulary()
    assert _role_hint("شو تخصصات كلية تكنولوجيا المعلومات؟")[0] == "faculty"


def test_slot_contract_drops_old_rate_and_history_query_from_program_lookup():
    _install_it_collision_vocabulary()
    semantic = reconcile_semantic_slots(
        _semantic_it_lookup(),
        question="طيب شو تخصص ال it سمعت فيه بس مفهمتش شو هو",
    )

    claim = SimpleNamespace(
        canonical_field="programs",
        entity="تكنولوجيا المعلومات",
        scope={
            "rate": 79.0,
            "branch": None,
            "degree_level": None,
            "transfer_scope": None,
        },
        retrieval_query="engineering — arabic — it — 79%",
        resolution_source="semantic_contract",
    )
    plan = SimpleNamespace(
        original_question="طيب شو تخصص ال it سمعت فيه بس مفهمتش شو هو",
        standalone_query="engineering — arabic — it — 79%",
        context_mode="followup",
        is_followup=True,
        is_list_question=True,
        expected_answer_type="multipart",
        domains=["programs"],
        intent="programs",
        is_compound=False,
        entities={
            "faculty": "تكنولوجيا المعلومات",
            "rate": 79.0,
            "rate_type": "high_school",
            "topic": "تخصصات",
            "degree_level": None,
            "branch": None,
            "transfer_scope": None,
        },
        semantic_metadata_filters={"faculty": "تكنولوجيا المعلومات"},
        claims=[claim],
    )
    frame = SimpleNamespace(
        rate=79.0,
        branch=None,
        degree_level=None,
        transfer_scope=None,
        reference="اللغة العربية",
        active_topic="اللغة العربية",
        context_mode="followup",
        followup=True,
    )

    _clear_stale_plan_slots(plan, frame, semantic)

    assert plan.context_mode == "independent"
    assert plan.is_followup is False
    assert plan.entities["program"] == "تكنولوجيا المعلومات"
    assert "faculty" not in plan.entities
    assert plan.entities["rate"] is None
    assert plan.entities["rate_type"] is None
    assert plan.semantic_metadata_filters == {"program": "تكنولوجيا المعلومات"}
    assert plan.standalone_query == "معلومات عن برنامج تكنولوجيا المعلومات"
    assert claim.retrieval_query == "معلومات عن برنامج تكنولوجيا المعلومات"
    assert claim.scope["rate"] is None
    assert frame.rate is None
    assert frame.reference == "تكنولوجيا المعلومات"
    assert frame.context_mode == "independent"


def test_eligibility_followup_can_still_inherit_previous_rate():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "followup",
        "operation": "eligibility",
        "requested_fields": ["admission_cutoff"],
        "entities": {"faculty": "الاقتصاد والعلوم الإدارية"},
        "claims": [{
            "canonical_field": "admission_cutoff",
            "entity": "الاقتصاد والعلوم الإدارية",
            "answer_type": "eligibility_or_list",
        }],
    }
    result = reconcile_semantic_slots(semantic, question="يعني بنقبل؟")
    assert result["semantic_slot_contract"]["history_dependency"]["rate"] is True


def test_current_rate_and_branch_survive_when_model_omits_them():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "independent",
        "operation": "eligibility",
        "domains": ["admissions", "programs", "faculties"],
        "requested_fields": ["programs", "faculties"],
        "entities": {},
        "claims": [{
            "surface_text": "انا معدلي 91 ايش فرع علمي ايش الي بيناسبني؟",
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
            "confidence": 0.92,
        }],
    }
    result = reconcile_semantic_slots(
        semantic,
        question="انا معدلي 91 ايش فرع علمي ايش الي بيناسبني؟",
    )
    contract = result["semantic_slot_contract"]
    assert result["entities"]["rate"] == 91.0
    assert result["entities"]["branch"] == "علمي"
    assert contract["current_explicit_slots"] == {
        "rate": 91.0,
        "branch": "علمي",
    }
    assert contract["slot_sources"]["rate"] == "current_explicit"
    assert contract["slot_sources"]["branch"] == "current_explicit"
    assert contract["active_result_set"]["collection_semantics"] == "filtered_complete_set"
    assert contract["active_result_set"]["filters"]["rate"] == 91.0
    assert contract["active_result_set"]["filters"]["branch"] == "علمي"

    claim = SimpleNamespace(
        canonical_field="programs",
        entity=None,
        scope={"rate": 91.0, "branch": "علمي", "degree_level": None, "transfer_scope": None},
        retrieval_query="old",
        resolution_source="explicit",
    )
    plan = SimpleNamespace(
        original_question="انا معدلي 91 ايش فرع علمي ايش الي بيناسبني؟",
        standalone_query="current",
        context_mode="independent",
        is_followup=False,
        is_list_question=False,
        expected_answer_type="list",
        domains=["programs"],
        intent="programs",
        is_compound=False,
        entities={
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": None,
            "transfer_scope": None,
            "rate_type": "high_school",
        },
        semantic_metadata_filters={},
        claims=[claim],
    )
    frame = SimpleNamespace(
        rate=91.0,
        branch="علمي",
        degree_level=None,
        transfer_scope=None,
        reference=None,
        active_topic=None,
        context_mode="independent",
        followup=False,
    )
    _clear_stale_plan_slots(plan, frame, result)
    assert plan.entities["rate"] == 91.0
    assert plan.entities["branch"] == "علمي"
    assert claim.scope["rate"] == 91.0
    assert claim.scope["branch"] == "علمي"
    assert frame.rate == 91.0
    assert frame.branch == "علمي"


def test_history_academic_anchor_must_resolve_through_corpus():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية الهندسة", "program": "هندسة الحاسوب"},
            "data": {"program_name": "هندسة الحاسوب"},
        }
    ]))
    try:
        semantic = {
            "status": "applied",
            "decision": "planned",
            "context_mode": "followup",
            "operation": "list",
            "domains": ["programs"],
            "requested_fields": ["programs"],
            "entities": {"program": "علمي بيناسبني"},
            "claims": [{
                "canonical_field": "programs",
                "entity": "علمي بيناسبني",
                "answer_type": "program_or_list",
                "confidence": 0.96,
            }],
            "metadata_filters": {"program": "علمي بيناسبني"},
            "semantic_contract": {
                "action": "history",
                "model_subject_valid": True,
                "subject_kind": "program",
            },
        }
        result = reconcile_semantic_slots(
            semantic,
            question="فيه تخصصات غيرهم؟",
            recent_dialogue=[],
        )
        assert "program" not in result["entities"]
        assert result["claims"][0]["entity"] is None
        assert "program" not in result["metadata_filters"]
        assert result["semantic_contract"]["action"] == "none"
        assert "علمي بيناسبني" in result["semantic_slot_contract"][
            "rejected_history_academic_anchor"
        ]
    finally:
        name_vocabulary.install(previous)


def test_high_confidence_model_fields_and_operation_beat_weak_procedures_guess():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "independent",
        "operation": "explain",
        "domains": ["general", "faculties", "programs", "fees", "scholarships"],
        # Simulate deterministic requested_fields winning before final reconciliation.
        "requested_fields": ["procedures"],
        "entities": {},
        "claims": [],
    }
    raw_model = {
        "decision": "planned",
        "confidence": 0.92,
        "context_mode": "independent",
        "operation": "explain",
        "domains": ["general", "faculties", "programs", "fees", "scholarships"],
        "requested_fields": [
            "institution_type", "fee", "scholarships", "programs", "faculties", "general"
        ],
        "needs_clarification": False,
        "claims": [{
            "surface_text": "ليش اسجل في الجامعة الاسلامية وما اسجل في جامعة ثانية؟",
            "canonical_field": "general",
            "entity": None,
            "answer_type": "explanation",
            "confidence": 0.9,
            "refined_query": "مميزات اختيار الجامعة الإسلامية بغزة",
        }],
    }
    result = reconcile_semantic_slots(
        semantic,
        question="ليش اسجل في الجامعة الاسلامية وما اسجل في جامعة ثانية؟",
        raw_model=raw_model,
    )
    assert result["operation"] == "explain"
    assert "procedures" not in result["requested_fields"]
    assert result["requested_fields"] == raw_model["requested_fields"]
    authority = result["semantic_slot_contract"]["field_authority"]
    assert authority["source"] == "semantic_model"
    assert authority["applied"] is True


def test_raw_field_authority_cannot_restore_rejected_conversational_entity():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "independent",
        "operation": "list",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "surface_text": "بصراحة عندي سؤال",
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
            "refined_query": None,
            "confidence": 0.96,
        }],
        "semantic_contract": {"action": "none"},
    }
    raw_model = {
        "decision": "planned",
        "confidence": 0.98,
        "operation": "list",
        "domains": ["programs", "invented_domain"],
        "requested_fields": ["programs"],
        "needs_clarification": False,
        "claims": [{
            "surface_text": "بصراحة عندي سؤال",
            "canonical_field": "programs",
            "entity": "بصراحة عندي سؤال",
            "answer_type": "list",
            "refined_query": "تخصصات بصراحة عندي سؤال",
            "confidence": 0.96,
        }],
    }

    result = reconcile_semantic_slots(
        semantic,
        question="بصراحة عندي سؤال",
        raw_model=raw_model,
    )

    assert "program" not in result["entities"]
    assert "faculty" not in result["entities"]
    assert result["claims"][0]["entity"] is None
    assert "invented_domain" not in result["domains"]


@pytest.mark.parametrize(
    "question",
    ["في غيرهم لو معدلي 75؟", "طيب لو معدلي 75؟"],
)
def test_explicit_current_rate_replaces_referenced_result_set_rate(question):
    dialogue = [{
        "role": "user",
        "text": "معدلي 91 وفرعي علمي، شو التخصصات المناسبة؟",
        "planning_summary": {
                    "active_result_set": {
                        "field": "programs",
                        "kind": "eligible_programs",
                        "state_authority": "canonical_structured_evaluator",
                        "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
                        "entity": None,
                        "entity_kind": None,
                "filters": {
                    "rate": 91.0,
                    "branch": "علمي",
                    "degree_level": "bachelor",
                },
                "collection_semantics": "filtered_complete_set",
                "kind": "eligible_programs",
                "members": [{
                    "faculty": "كلية الهندسة",
                    "program": "الهندسة المدنية",
                }],
                "unique_count": 1,
                "completeness_verified": True,
                "strategy": "structured_admission_filtered_enumeration",
                "index_version": "index-v1",
                "access_scope_hash": "scope-v1",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "followup",
        "operation": "list",
        "domains": ["programs", "admissions"],
        "requested_fields": ["programs", "admission_cutoff"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
        }],
    }

    result = reconcile_semantic_slots(
        semantic,
        question=question,
        recent_dialogue=dialogue,
    )

    contract = result["semantic_slot_contract"]
    assert result["entities"]["rate"] == 75.0
    assert contract["referenced_result_set"]["filters"]["rate"] == 75.0
    assert contract["active_result_set"]["filters"]["rate"] == 75.0
    assert contract["referenced_result_set"]["requires_recompute"] is True
    assert contract["referenced_result_set"][
        "invalidated_by_current_constraints"
    ] == ["rate"]
    assert "members" not in contract["referenced_result_set"]
    assert "unique_count" not in contract["referenced_result_set"]
    assert "completeness_verified" not in contract["referenced_result_set"]
    assert "75%" in result["standalone_query"]
    assert "91%" not in result["standalone_query"]


@pytest.mark.parametrize(
    ("question", "expected_branch"),
    [
        ("ولو فرعي أدبي ونفس المعدل؟", "أدبي"),
        ("طيب للفرع الأدبي؟", "أدبي"),
        ("وبالنسبة للفرع الصناعي؟", "صناعي"),
        ("فماذا عن الفرع الشرعي؟", "شرعي"),
    ],
)
def test_explicit_branch_change_reuses_rate_but_invalidates_previous_members(
    question, expected_branch,
):
    dialogue = [{
        "role": "user",
        "text": "معدلي 75 وفرعي علمي، شو التخصصات المناسبة؟",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "state_authority": "canonical_structured_evaluator",
                "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
                "filters": {
                    "rate": 75.0,
                    "branch": "علمي",
                    "degree_level": "bachelor",
                },
                "collection_semantics": "filtered_complete_set",
                "kind": "eligible_programs",
                "members": [{
                    "faculty": "كلية الهندسة",
                    "program": "الهندسة المدنية",
                }],
                "unique_count": 1,
                "completeness_verified": True,
                "strategy": "structured_admission_filtered_enumeration",
                "index_version": "index-v1",
                "access_scope_hash": "scope-v1",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "followup",
        "operation": "list",
        "reference_target": "result_set",
        "reference_confidence": 0.98,
        "confidence": 0.98,
        "domains": ["programs", "admissions"],
        "requested_fields": ["programs", "admission_cutoff"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
        }],
    }

    result = reconcile_semantic_slots(
        semantic,
        question=question,
        recent_dialogue=dialogue,
    )

    active = result["semantic_slot_contract"]["referenced_result_set"]
    assert result["entities"]["rate"] == 75.0
    assert result["entities"]["branch"] == expected_branch
    assert active["filters"]["rate"] == 75.0
    assert active["filters"]["branch"] == expected_branch
    assert active["requires_recompute"] is True
    assert active["invalidated_by_current_constraints"] == ["branch"]
    assert "members" not in active
    assert "لمعدل 75%" in result["standalone_query"]
    assert f"للفرع {expected_branch}" in result["standalone_query"]


def test_study_plan_resource_contract_restores_link_as_the_primary_claim():
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {
            "faculty": "كلية الطب",
            "program": "الطب البشري",
            "degree_level": "bachelor",
        },
    }]))
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "confidence": 0.96,
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["programs", "documents"],
        "requested_fields": ["programs", "documents"],
        "entities": {},
        "standalone_query": "بدي رابط خطة الطب",
        "claims": [{
            "surface_text": "بدي رابط خطة الطب",
            "canonical_field": "documents",
            "entity": "الطب",
            "answer_type": "document_list",
            "confidence": 0.96,
            "refined_query": "خطة الطب",
        }],
    }

    raw_model = {
        **semantic,
        "entities": dict(semantic["entities"]),
        "claims": [dict(claim) for claim in semantic["claims"]],
    }
    result = reconcile_semantic_slots(
        semantic,
        question="بدي رابط خطة الطب",
        raw_model=raw_model,
    )

    assert result["requested_fields"] == ["link"]
    assert result["domains"] == ["contacts"]
    assert result["entities"]["program"] == "الطب البشري"
    assert [claim["canonical_field"] for claim in result["claims"]] == [
        "link",
    ]
    assert result["claims"][0]["entity"] == "الطب البشري"
    assert result["claims"][0]["resource_type"] == "study_plan"
    assert result["claims"][0]["entity_kind"] == "program"
    contract = result["semantic_slot_contract"]["study_plan_link"]
    assert contract["applied"] is True
    assert contract["program"] == "الطب البشري"


def test_plan_link_followup_keeps_current_field_and_inherits_only_program():
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {
            "faculty": "كلية الهندسة",
            "program": "الهندسة المعمارية",
            "degree_level": "bachelor",
        },
    }]))
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "confidence": 0.96,
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["admissions", "fees", "procedures"],
        "requested_fields": [
            "admission_cutoff", "fee", "requirements",
        ],
        "entities": {
            "program": "الهندسة المعمارية",
            "degree_level": "bachelor",
        },
        "standalone_query": (
            "معدل ورسوم وشروط برنامج الهندسة المعمارية"
        ),
        "claims": [
            {
                "surface_text": "معدل الهندسة المعمارية",
                "canonical_field": "admission_cutoff",
                "entity": "الهندسة المعمارية",
                "answer_type": "exact_value",
                "confidence": 0.96,
                "refined_query": "معدل الهندسة المعمارية",
            },
            {
                "surface_text": "رسوم الهندسة المعمارية",
                "canonical_field": "fee",
                "entity": "الهندسة المعمارية",
                "answer_type": "exact_value",
                "confidence": 0.96,
                "refined_query": "رسوم الهندسة المعمارية",
            },
            {
                "surface_text": "شروط الهندسة المعمارية",
                "canonical_field": "requirements",
                "entity": "الهندسة المعمارية",
                "answer_type": "list",
                "confidence": 0.96,
                "refined_query": "شروط الهندسة المعمارية",
            },
        ],
        "needs_clarification": False,
        "unresolved_clauses": [],
    }
    raw_model = {
        **semantic,
        "entities": dict(semantic["entities"]),
        "claims": [dict(claim) for claim in semantic["claims"]],
    }

    result = reconcile_semantic_slots(
        semantic,
        question="رابط خطتها؟",
        raw_model=raw_model,
    )

    assert result["context_mode"] == "followup"
    assert result["requested_fields"] == ["link"]
    assert result["standalone_query"] == "رابط خطة الهندسة المعمارية"
    assert result["entities"]["program"] == "الهندسة المعمارية"
    assert len(result["claims"]) == 1
    assert result["claims"][0] == {
        "surface_text": "رابط خطتها؟",
        "canonical_field": "link",
        "entity": "الهندسة المعمارية",
        "resource_type": "study_plan",
        "entity_kind": "program",
        "answer_type": "exact_link",
        "confidence": 0.96,
        "refined_query": "رابط خطة الهندسة المعمارية",
    }


def test_study_plan_resource_contract_keeps_explicit_additional_documents():
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {
            "faculty": "كلية الطب",
            "program": "الطب البشري",
            "degree_level": "bachelor",
        },
    }]))
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "confidence": 0.96,
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["contacts", "programs", "documents"],
        "requested_fields": ["link", "programs", "documents"],
        "entities": {"program": "الطب البشري"},
        "standalone_query": "بدي رابط خطة الطب البشري والوثائق المطلوبة",
        "claims": [
            {
                "surface_text": "رابط خطة الطب البشري",
                "canonical_field": "link",
                "entity": "الطب البشري",
                "answer_type": "exact_link",
                "confidence": 0.96,
                "refined_query": "رابط خطة الطب البشري",
            },
            {
                "surface_text": "الوثائق المطلوبة",
                "canonical_field": "documents",
                "entity": "الطب البشري",
                "answer_type": "document_list",
                "confidence": 0.96,
                "refined_query": "وثائق الطب البشري",
            },
            {
                "surface_text": "برنامج الطب البشري",
                "canonical_field": "programs",
                "entity": "الطب البشري",
                "answer_type": "program_or_list",
                "confidence": 0.96,
                "refined_query": "برنامج الطب البشري",
            },
        ],
    }

    result = reconcile_semantic_slots(
        semantic,
        question="بدي رابط خطة الطب البشري والوثائق المطلوبة",
    )

    assert result["requested_fields"] == ["link", "documents"]
    assert [claim["canonical_field"] for claim in result["claims"]] == [
        "link", "documents",
    ]


@pytest.mark.parametrize(
    ("question", "field"),
    [
        ("في شروط غيرها؟", "requirements"),
        ("في معدلات قبول غيرها؟", "admission_cutoff"),
    ],
)
def test_explicit_fact_field_is_not_overwritten_by_result_set_reference(
    question, field,
):
    dialogue = [{
        "role": "user",
        "text": "شو تخصصات كلية الهندسة؟",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "entity": "كلية الهندسة",
                "entity_kind": "faculty",
                "filters": {"degree_level": "bachelor"},
                "collection_semantics": "complete_set",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "followup",
        "operation": "lookup",
        "domains": ["admissions"],
        "requested_fields": [field],
        "entities": {},
        "claims": [{
            "canonical_field": field,
            "entity": None,
            "answer_type": "text",
        }],
    }

    result = reconcile_semantic_slots(
        semantic,
        question=question,
        recent_dialogue=dialogue,
    )

    assert result["requested_fields"] == [field]
    assert result["operation"] == "lookup"
    assert "referenced_result_set" not in result["semantic_slot_contract"]


def test_comparison_claim_entities_are_not_collapsed_to_one_subject():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية الطب", "program": "الطب البشري"},
            "data": {"program_name": "الطب البشري"},
            "retrieval": {"aliases": ["medical-program-alias"]},
        },
        {
            "scope": {"faculty": "كلية التمريض", "program": "التمريض"},
            "data": {"program_name": "التمريض"},
            "retrieval": {"aliases": ["nursing-program-alias"]},
        },
    ]))
    try:
        semantic = {
            "status": "applied",
            "decision": "planned",
            "context_mode": "independent",
            "operation": "compare",
            "domains": ["fees"],
            "requested_fields": ["fee"],
            "entities": {},
            "claims": [
                {
                    "canonical_field": "fee",
                    "entity": "الطب البشري",
                    "answer_type": "money",
                    "refined_query": "رسوم الطب البشري",
                },
                {
                    "canonical_field": "fee",
                    "entity": "التمريض",
                    "answer_type": "money",
                    "refined_query": "رسوم التمريض",
                },
            ],
        }

        result = reconcile_semantic_slots(
            semantic,
            question="قارن رسوم الطب البشري والتمريض",
            raw_model={
                "decision": "planned",
                "confidence": 0.99,
                "operation": "compare",
                "domains": ["fees"],
                "requested_fields": ["fee"],
                "needs_clarification": False,
                "claims": [
                    {
                        "canonical_field": "fee",
                        "entity": "medical-program-alias",
                        "answer_type": "money",
                        "confidence": 0.99,
                    },
                    {
                        "canonical_field": "fee",
                        "entity": "nursing-program-alias",
                        "answer_type": "money",
                        "confidence": 0.99,
                    },
                ],
            },
        )

        assert [claim["entity"] for claim in result["claims"]] == [
            "الطب البشري", "التمريض",
        ]
        assert result["context_mode"] == "independent"
    finally:
        name_vocabulary.install(previous)


@pytest.mark.parametrize(
    "followup_question",
    ["فيه تخصصات غيرهم؟", "كم عددهم؟"],
)
def test_filtered_active_result_set_survives_program_followup_without_fake_entity(
    followup_question,
):
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([]))
    try:
        recent_dialogue = [{
            "role": "user",
            "text": "انا معدلي 91 فرع علمي ايش الي بيناسبني؟",
            "planning_summary": {
                "active_result_set": {
                    "field": "programs",
                    "kind": "eligible_programs",
                    "state_authority": "canonical_structured_evaluator",
                    "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
                    "entity": None,
                    "entity_kind": None,
                    "filters": {
                        "rate": 91.0,
                        "branch": "علمي",
                        "degree_level": "bachelor",
                        },
                        "members": [
                            {
                                "faculty": "كلية التمريض",
                                "program": "التمريض (عام)",
                            },
                            {
                                "faculty": "كلية الهندسة",
                                "program": "هندسة الحاسوب",
                            },
                        ],
                        "unique_count": 2,
                        "completeness_verified": True,
                        "collection_semantics": "filtered_complete_set",
                        "source": "shared_eligibility_evaluator",
                    }
            },
        }]
        semantic = {
            "status": "applied",
            "decision": "planned",
            "context_mode": "followup",
            "operation": (
                "exhaustiveness"
                if "غيرهم" in followup_question else "count"
            ),
            "reference_target": "result_set",
            "reference_confidence": 0.96,
            "domains": ["programs", "admissions"],
            "requested_fields": ["programs", "admission_cutoff"],
            "entities": {"program": "علمي بيناسبني"},
            "claims": [{
                "canonical_field": "programs",
                "entity": "علمي بيناسبني",
                "answer_type": "program_or_list",
                "confidence": 0.96,
            }],
            "semantic_contract": {"action": "history"},
        }
        result = reconcile_semantic_slots(
            semantic,
            question=followup_question,
            recent_dialogue=recent_dialogue,
        )
        contract = result["semantic_slot_contract"]
        referenced = contract["referenced_result_set"]
        assert referenced["entity"] is None
        assert referenced["filters"]["rate"] == 91.0
        assert referenced["filters"]["branch"] == "علمي"
        assert result["entities"]["rate"] == 91.0
        assert result["entities"]["branch"] == "علمي"
        assert "program" not in result["entities"]
        assert result["claims"][0]["entity"] is None
        assert "لمعدل 91%" in result["standalone_query"]
        assert "للفرع علمي" in result["standalone_query"]
        if "غيرهم" in followup_question:
            assert result["operation"] == "exhaustiveness"
            assert result["expected_answer_type"] == "boolean"
            assert referenced["operation"] == "exhaustiveness"
            assert result["claims"][0]["answer_type"] == "boolean"
        else:
            assert result["operation"] == "count"
        assert _active_result_set_from_summary({
            "active_result_set": referenced,
        })["collection_semantics"] == "filtered_complete_set"
    finally:
        name_vocabulary.install(previous)


def test_has_more_followup_overrides_contextual_cutoff_field_noise():
    recent_dialogue = [{
        "role": "user",
        "text": "معدلي 75 وفرعي علمي، ما التخصصات المناسبة؟",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "state_authority": "canonical_structured_evaluator",
                "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
                "filters": {
                    "rate": 75.0,
                    "branch": "علمي",
                    "degree_level": "bachelor",
                },
                "collection_semantics": "filtered_complete_set",
                "kind": "eligible_programs",
                "members": [{
                    "faculty": "كلية التمريض",
                    "program": "التمريض (عام)",
                }],
                "unique_count": 1,
                "completeness_verified": True,
                "strategy": "structured_admission_filtered_enumeration",
                "index_version": "index-v1",
                "access_scope_hash": "scope-v1",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "context_mode": "independent",
        "operation": "list",
        "domains": ["programs", "admissions"],
        "requested_fields": ["programs", "admission_cutoff"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
            "confidence": 0.95,
        }],
    }

    result = reconcile_semantic_slots(
        semantic,
        question="في غيرهم؟",
        recent_dialogue=recent_dialogue,
    )

    referenced = result["semantic_slot_contract"]["referenced_result_set"]
    assert result["context_mode"] == "followup"
    assert result["operation"] == "exhaustiveness"
    assert result["expected_answer_type"] == "boolean"
    assert result["requested_fields"] == ["programs"]
    assert result["claims"][0]["answer_type"] == "boolean"
    assert referenced["unique_count"] == 1
    assert referenced["operation"] == "exhaustiveness"
    assert referenced["members"][0]["program"] == "التمريض (عام)"


def test_fresh_result_set_phrase_does_not_manufacture_exhaustiveness():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "list",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
            "confidence": 0.95,
        }],
        "needs_clarification": False,
    }

    result = reconcile_semantic_slots(
        semantic,
        question="في غيرهم؟",
        recent_dialogue=[],
    )
    contract = result["semantic_slot_contract"]
    assert "referenced_result_set" not in contract
    assert result["operation"] == "list"
    assert not any(
        item.get("source") == "validated_active_reference"
        and item.get("applied")
        for item in result.get("semantic_overrides") or []
    )


@pytest.mark.parametrize(
    "question",
    ["في غيرهم؟", "فقط هدول؟", "بس هذول؟"],
)
def test_bounded_verified_set_exhaustiveness_phrases_share_one_operation(
    question,
):
    assert _result_set_operation(
        question, "list", validated_active_set=True
    ) == "exhaustiveness"


def test_bounded_verified_exhaustiveness_uses_semantic_operation():
    recent_dialogue = [{
        "role": "user",
        "text": "ما البرامج المناسبة لمعدلي؟",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "kind": "eligible_programs",
                "state_authority": "canonical_structured_evaluator",
                "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
                "filters": {
                    "rate": 100.0,
                    "branch": "أدبي",
                    "degree_level": "bachelor",
                },
                "members": [{
                    "faculty": "كلية الآداب",
                    "program": "اللغة العربية",
                }],
                "unique_count": 1,
                "completeness_verified": False,
                "collection_semantics": "filtered_partial_set",
                "source": "shared_eligibility_evaluator",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": "exhaustiveness",
        "reference_target": "result_set",
        "reference_confidence": 0.98,
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "boolean",
            "confidence": 0.98,
        }],
        "needs_clarification": False,
    }

    result = reconcile_semantic_slots(
        semantic,
        question="في غيرهم؟",
        recent_dialogue=recent_dialogue,
    )

    referenced = result["semantic_slot_contract"]["referenced_result_set"]
    assert result["operation"] == "exhaustiveness"
    assert result["expected_answer_type"] == "boolean"
    assert referenced["operation"] == "exhaustiveness"
    binding = result["semantic_slot_contract"]["result_set_binding"]
    assert binding["semantic_result_set_reference"] is True
    assert binding["reference_binding_applied"] is True


def test_coherent_semantic_set_operation_precedes_lexical_fallback():
    recent_dialogue = [{
        "role": "user",
        "text": "ما البرامج المناسبة لمعدلي؟",
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "kind": "eligible_programs",
                "state_authority": "canonical_structured_evaluator",
                "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
                "filters": {"rate": 91.0, "degree_level": "bachelor"},
                "members": [{
                    "faculty": "كلية التمريض",
                    "program": "التمريض (عام)",
                }],
                "unique_count": 1,
                "completeness_verified": True,
                "collection_semantics": "filtered_complete_set",
                "source": "shared_eligibility_evaluator",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": "count",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "number",
            "confidence": 0.96,
        }],
        "needs_clarification": False,
    }

    result = reconcile_semantic_slots(
        semantic,
        question="اذكرهم",
        recent_dialogue=recent_dialogue,
    )

    assert result["operation"] == "count"
    assert result["expected_answer_type"] == "number"
    assert result["semantic_slot_contract"][
        "referenced_result_set"
    ]["operation"] == "count"


def test_typed_official_names_keep_shared_faculty_program_surface_distinct():
    vocabulary = name_vocabulary.build([
        {
            "scope": {"faculty": "كلية التمريض"},
            "data": {"faculty_name": "كلية التمريض"},
        },
        {
            "scope": {
                "faculty": "كلية التمريض",
                "program": "التمريض (عام)",
            },
            "data": {"program_name": "التمريض (عام)"},
            "retrieval": {"aliases": ["التمريض"]},
        },
    ])

    assert vocabulary.official_name_in_as(
        "كم سعر الساعة في كلية التمريض؟", "faculty"
    ) == "كلية التمريض"
    assert vocabulary.official_name_in_as(
        "كم سعر الساعة في تخصص التمريض؟", "program"
    ) == "التمريض (عام)"


def test_explicit_nursing_program_correction_projects_typed_official_entity():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية التمريض"},
            "data": {"faculty_name": "كلية التمريض"},
        },
        {
            "scope": {
                "faculty": "كلية التمريض",
                "program": "التمريض (عام)",
            },
            "data": {"program_name": "التمريض (عام)"},
            "retrieval": {"aliases": ["التمريض"]},
        },
    ]))
    try:
        semantic = {
            "status": "applied",
            "decision": "planned",
            "scope": "university",
            "answer_mode": "rag",
            "context_mode": "correction",
            "operation": "lookup",
            "domains": ["fees"],
            "requested_fields": ["fee"],
            "entities": {"faculty": "كلية التمريض"},
            "metadata_filters": {"faculty": "كلية التمريض"},
            "claims": [{
                "surface_text": "قصدي سعر الساعة في تخصص التمريض",
                "canonical_field": "fee",
                "entity": "كلية التمريض",
                "answer_type": "money",
                "refined_query": "رسوم كلية التمريض",
                "confidence": 0.98,
            }],
        }

        result = reconcile_semantic_slots(
            semantic,
            question="قصدي سعر الساعة في تخصص التمريض",
        )

        assert result["entities"] == {"program": "التمريض (عام)"}
        assert result["metadata_filters"] == {"program": "التمريض (عام)"}
        assert result["claims"][0]["entity"] == "التمريض (عام)"
        assert "التمريض (عام)" in result["standalone_query"]
        contract = result["semantic_slot_contract"]
        assert contract["role_hint"] == "program"
        assert contract["entity_role_resolution"] == {
            "role": "program",
            "source": "current_program_word",
            "typed_official_name": "التمريض (عام)",
        }
    finally:
        name_vocabulary.install(previous)
