from types import SimpleNamespace

from app import name_vocabulary
from app.semantic_slot_contract import (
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
