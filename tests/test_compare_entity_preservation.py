from types import SimpleNamespace

import pytest

from app import name_vocabulary
from app.entity_mentions import explicit_corpus_entities
from app.semantic_contract import _context_pack
from app.semantic_diagnostics import _model_reading
from app.semantic_plan_bridge import _project_comparison, _project_subject


@pytest.fixture(autouse=True)
def _comparison_vocabulary():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية العلوم", "program": "علوم البحار"},
            "data": {
                "faculty_name": "كلية العلوم",
                "program_name": "علوم البحار",
            },
        },
        {
            "scope": {"faculty": "كلية العلوم", "program": "علوم الأرض"},
            "data": {
                "faculty_name": "كلية العلوم",
                "program_name": "علوم الأرض",
            },
        },
        {
            "scope": {"faculty": "كلية الآداب", "program": "اللغة العربية"},
            "data": {
                "faculty_name": "كلية الآداب",
                "program_name": "اللغة العربية",
            },
        },
        {
            "scope": {"faculty": "كلية العلوم", "program": "الفيزياء"},
            "data": {
                "faculty_name": "كلية العلوم",
                "program_name": "الفيزياء",
            },
        },
    ]))
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _claim(field="programs", entity="علوم البحار"):
    return SimpleNamespace(
        claim_id="claim_1",
        surface_text="ما الفرق بين علوم البحار وعلوم الأرض؟",
        canonical_field=field,
        entity=entity,
        scope={},
        answer_type="text",
        time_state="indexed",
        retrieval_query=f"{field} {entity}",
        resolution_source="semantic",
        confidence=0.95,
    )


def test_explicit_corpus_entities_returns_all_sides_in_current_turn_order():
    found = explicit_corpus_entities(
        "ما الفرق بين تخصص علوم البحار وتخصص علوم الأرض؟"
    )

    programs = [item["value"] for item in found if item["kind"] == "program"]
    assert programs == ["علوم البحار", "علوم الأرض"]


def test_semantic_context_does_not_collapse_multi_entity_turn_to_one_subject():
    context = _context_pack(
        "ما الفرق بين تخصص اللغة العربية وتخصص الفيزياء؟",
        [],
    )

    assert context["current_canonical_subject"] is None
    assert context["current_canonical_subject_count"] == 2
    assert [
        item["value"] for item in context["current_canonical_subjects"]
    ] == ["اللغة العربية", "الفيزياء"]


def test_compare_projection_recovers_missing_side_from_current_corpus_entities():
    question = "ما الفرق بين تخصص علوم البحار وتخصص علوم الأرض؟"
    plan = SimpleNamespace(
        original_question=question,
        entities={"program": "علوم البحار", "degree_level": "bachelor"},
        claims=[_claim()],
        semantic_metadata_filters={"program": "علوم البحار"},
        standalone_query=question,
        context_mode="independent",
        is_followup=False,
        requires_clarification=False,
    )
    frame = SimpleNamespace(
        reference="علوم البحار",
        active_topic="علوم البحار",
        context_mode="independent",
    )
    semantic = {
        "operation": "compare",
        "requested_fields": ["programs"],
        "comparison_entities": ["علوم البحار"],
        "entities": {"program": "علوم البحار", "degree_level": "bachelor"},
        "claims": [{
            "canonical_field": "programs",
            "entity": "علوم البحار",
            "answer_type": "text",
            "confidence": 0.95,
            "refined_query": "معلومات علوم البحار",
        }],
        "metadata_filters": {"program": "علوم البحار"},
        "model_reading": {"comparison_entity_count": 1},
    }

    assert _project_comparison(plan, frame, semantic) is True

    assert semantic["comparison_entities"] == ["علوم البحار", "علوم الأرض"]
    assert [claim.entity for claim in plan.claims] == [
        "علوم البحار", "علوم الأرض"
    ]
    assert all(
        claim.resolution_source == "current_explicit_corpus_comparison"
        for claim in plan.claims
    )
    # Singular identity residue must not bias both searches back to side one.
    assert "program" not in plan.entities
    assert plan.entities["degree_level"] == "bachelor"
    assert "program" not in plan.semantic_metadata_filters
    assert "program" not in semantic["metadata_filters"]

    diagnostics = semantic["comparison_projection_diagnostics"]
    assert diagnostics["raw_model_comparison_entity_count"] == 1
    assert diagnostics["explicit_corpus_entity_count"] >= 2
    assert diagnostics["final_comparison_entity_count"] == 2
    assert diagnostics["recovery_applied"] is True


def test_non_compare_projection_keeps_existing_singular_behavior():
    plan = SimpleNamespace(
        original_question="ما معلومات علوم البحار؟",
        entities={"program": "علوم البحار"},
        claims=[_claim()],
        semantic_metadata_filters={"program": "علوم البحار"},
        standalone_query="معلومات علوم البحار",
        context_mode="independent",
        is_followup=False,
        requires_clarification=False,
    )
    frame = SimpleNamespace(
        reference="علوم البحار",
        active_topic="علوم البحار",
        context_mode="independent",
    )
    semantic = {
        "operation": "lookup",
        "context_mode": "independent",
        "needs_clarification": False,
        "requested_fields": ["programs"],
        "entities": {"program": "علوم البحار"},
        "claims": [{"canonical_field": "programs", "entity": "علوم البحار"}],
        "metadata_filters": {"program": "علوم البحار"},
        "semantic_contract": {"action": "current_canonical"},
    }

    _project_subject(plan, frame, semantic)

    assert plan.entities["program"] == "علوم البحار"
    assert len(plan.claims) == 1
    assert plan.claims[0].entity == "علوم البحار"


def test_raw_comparison_diagnostics_fingerprint_entities_instead_of_logging_names():
    raw = {
        "operation": "compare",
        "comparison_entities": ["علوم البحار", "علوم الأرض"],
        "claims": [],
    }

    model = _model_reading(raw)

    assert model["comparison_entity_count"] == 2
    assert len(model["comparison_entities"]) == 2
    serialized = repr(model)
    assert "علوم البحار" not in serialized
    assert "علوم الأرض" not in serialized
    assert all(
        item["fingerprint_scheme"] == "hmac-sha256-v1"
        for item in model["comparison_entities"]
    )
