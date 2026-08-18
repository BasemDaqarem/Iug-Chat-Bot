from types import SimpleNamespace

from app.semantic_plan_bridge import _project_subject


def _claim(field="programs", entity="هادي", query="كم تخصص في الكلية هادي"):
    return SimpleNamespace(
        canonical_field=field,
        entity=entity,
        retrieval_query=query,
        resolution_source="explicit",
    )


def test_bridge_projects_valid_history_subject_into_live_plan():
    plan = SimpleNamespace(
        entities={"faculty": "هادي", "rate": 79.0},
        claims=[_claim()],
        standalone_query="كم تخصص في الكلية هادي",
        semantic_metadata_filters={"faculty": "هادي"},
        context_mode="independent",
        is_followup=False,
        requires_clarification=False,
    )
    frame = SimpleNamespace(
        reference="هادي",
        active_topic="هادي",
        context_mode="independent",
    )
    semantic = {
        "context_mode": "followup",
        "needs_clarification": False,
        "requested_fields": ["programs"],
        "entities": {"faculty": "كلية الهندسة"},
        "claims": [
            {"canonical_field": "programs", "entity": "كلية الهندسة"}
        ],
        "metadata_filters": {"faculty": "كلية الهندسة"},
        "semantic_contract": {"action": "history"},
    }

    _project_subject(plan, frame, semantic)

    assert plan.entities["faculty"] == "كلية الهندسة"
    assert plan.claims[0].entity == "كلية الهندسة"
    assert "كلية الهندسة" in plan.claims[0].retrieval_query
    assert "كلية الهندسة" in plan.standalone_query
    assert plan.semantic_metadata_filters["faculty"] == "كلية الهندسة"
    assert plan.context_mode == "followup"
    assert plan.is_followup is True
    assert frame.reference == "كلية الهندسة"
    assert frame.active_topic == "كلية الهندسة"


def test_bridge_projects_canonical_alias_without_forcing_followup():
    plan = SimpleNamespace(
        entities={"faculty": "كلية التجارة", "rate": 79.0},
        claims=[
            _claim(
                field="admission_cutoff",
                entity="كلية التجارة",
                query="كلية التجارة معدل 79 قبول",
            )
        ],
        standalone_query="كلية التجارة معدل 79 قبول",
        semantic_metadata_filters={},
        context_mode="independent",
        is_followup=False,
        requires_clarification=False,
    )
    frame = SimpleNamespace(
        reference="كلية التجارة",
        active_topic="كلية التجارة",
        context_mode="independent",
    )
    semantic = {
        "context_mode": "independent",
        "needs_clarification": False,
        "requested_fields": ["admission_cutoff"],
        "entities": {"faculty": "الاقتصاد والعلوم الإدارية", "rate": 79.0},
        "claims": [
            {
                "canonical_field": "admission_cutoff",
                "entity": "الاقتصاد والعلوم الإدارية",
            }
        ],
        "metadata_filters": {"faculty": "الاقتصاد والعلوم الإدارية"},
        "semantic_contract": {"action": "current_canonical"},
    }

    _project_subject(plan, frame, semantic)

    assert plan.entities["faculty"] == "الاقتصاد والعلوم الإدارية"
    assert plan.claims[0].entity == "الاقتصاد والعلوم الإدارية"
    assert "الاقتصاد والعلوم الإدارية" in plan.claims[0].retrieval_query
    assert plan.context_mode == "independent"
    assert plan.is_followup is False


def test_bridge_does_nothing_without_contract_validation():
    plan = SimpleNamespace(
        entities={"faculty": "كلية الهندسة"},
        claims=[_claim(entity="كلية الهندسة")],
        standalone_query="الهندسة",
        semantic_metadata_filters={},
        context_mode="independent",
        is_followup=False,
        requires_clarification=False,
    )
    frame = SimpleNamespace(
        reference="كلية الهندسة",
        active_topic="كلية الهندسة",
        context_mode="independent",
    )
    semantic = {
        "context_mode": "followup",
        "entities": {"faculty": "هادي"},
        "claims": [{"canonical_field": "programs", "entity": "هادي"}],
        "semantic_contract": {"action": "none"},
    }

    _project_subject(plan, frame, semantic)

    assert plan.entities["faculty"] == "كلية الهندسة"
    assert plan.claims[0].entity == "كلية الهندسة"
    assert plan.context_mode == "independent"
