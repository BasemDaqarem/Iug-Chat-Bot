from types import SimpleNamespace

from app import name_vocabulary
from app.semantic_slot_contract import (
    _active_result_set_from_summary,
    _clear_stale_plan_slots,
    _role_hint,
    reconcile_semantic_slots,
)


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


def test_filtered_active_result_set_survives_program_followup_without_fake_entity():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([]))
    try:
        recent_dialogue = [{
            "role": "user",
            "text": "انا معدلي 91 فرع علمي ايش الي بيناسبني؟",
            "planning_summary": {
                "active_result_set": {
                    "field": "programs",
                    "entity": None,
                    "entity_kind": None,
                    "filters": {
                        "rate": 91.0,
                        "branch": "علمي",
                        "degree_level": "bachelor",
                    },
                    "collection_semantics": "filtered_complete_set",
                    "source": "current_turn",
                }
            },
        }]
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
            "semantic_contract": {"action": "history"},
        }
        result = reconcile_semantic_slots(
            semantic,
            question="فيه تخصصات غيرهم؟",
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
        assert _active_result_set_from_summary({
            "active_result_set": referenced,
        })["collection_semantics"] == "filtered_complete_set"
    finally:
        name_vocabulary.install(previous)
