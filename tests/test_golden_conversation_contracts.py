import json
from pathlib import Path

import pytest

from app import chatbot as chatbot_module
from app import name_vocabulary
from app.admissions import ELIGIBILITY_EVALUATOR_VERSION
from app.api import deps as _production_installers  # noqa: F401
from app.conversation_frame import build_query_plan
from app.semantic_slot_contract import reconcile_semantic_slots


_CASES = json.loads(
    (Path(__file__).parents[1] / "eval" / "golden_conversation_contracts.json")
    .read_text(encoding="utf-8")
)


@pytest.fixture(autouse=True)
def _restore_name_vocabulary_after_test():
    previous = name_vocabulary.installed()
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _install_case_programs():
    records = []
    for case in _CASES["study_plan_turns"]:
        program = case.get("program")
        if not program:
            continue
        records.append({
            "scope": {
                "faculty": "كلية اختبار العقود",
                "program": program,
                "degree_level": "bachelor",
            },
            "data": {"program_name": program},
            "retrieval": {"aliases": list(case.get("aliases") or [])},
        })
    name_vocabulary.install(name_vocabulary.build(records))


def _misclassified_resource_decision(question, program):
    entity = {"program": program} if program else {}
    return {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "lookup",
        "reference_target": "none",
        "reference_confidence": 0.0,
        "program_granularity": "specific" if program else "unspecified",
        "domains": ["programs"],
        # Deliberately wrong: the semantic invariant must keep the resource
        # field separate from the programme noun in the same sentence.
        "requested_fields": ["programs"],
        "entities": entity,
        "context_only_entities": {},
        "comparison_entities": [],
        "claims": [{
            "claim_id": "resource_claim",
            "surface_text": question,
            "canonical_field": "programs",
            "entity": program,
            "scope": {"degree_level": "bachelor"},
            "answer_type": "entity_record",
            "time_state": "indexed",
            "retrieval_query": program or question,
            "resolution_source": "explicit",
            "confidence": 0.99,
        }],
        "standalone_query": program or question,
        "metadata_filters": entity,
        "preferred_collections": [],
        "preferred_record_types": [],
        "expected_answer_type": "entity_record",
        "needs_clarification": False,
        "unresolved_clauses": [],
        "clarification_question": "",
        "confidence": 0.99,
    }


@pytest.mark.parametrize(
    "case", _CASES["study_plan_turns"], ids=lambda item: item["id"],
)
def test_study_plan_resource_intent_survives_semantic_and_projection(case):
    _install_case_programs()
    question = case["question"]
    program = case.get("program")
    frame, plan = build_query_plan(question, [])
    raw = _misclassified_resource_decision(question, program)
    semantic = chatbot_module.run_semantic_planner(
        question=question,
        deterministic_plan=plan.as_metadata(),
        recent_user_turns=[],
        recent_dialogue=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            raw, ensure_ascii=False
        ),
    )

    assert semantic["requested_fields"] == ["link"]
    assert semantic["claims"][0]["canonical_field"] == "link"
    assert semantic["claims"][0].get("entity") == program
    assert semantic["final_semantic_decision"]["locked"] is True

    chatbot_module.IUGChatbot._apply_semantic_plan(plan, frame, semantic)
    assert [claim.canonical_field for claim in plan.claims] == ["link"]
    assert plan.claims[0].entity == program
    assert plan.expected_answer_type == "exact_link"


def _active_result_set():
    members = [
        {"faculty": "كلية الآداب", "program": "اللغة العربية"},
        {"faculty": "كلية الاقتصاد", "program": "إدارة الأعمال"},
    ]
    return {
        "field": "programs",
        "kind": "eligible_programs",
        "state_authority": "canonical_structured_evaluator",
        "filters": {
            "rate": 75.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
        "members": members,
        "unique_count": len(members),
        "completeness_verified": True,
        "collection_semantics": "filtered_complete_set",
        "source": "shared_eligibility_evaluator",
        "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
        "index_version": "golden-index",
        "access_scope_hash": "golden-scope",
        "indeterminate_program_count": 0,
        "unevaluated_program_count": 0,
    }


def _result_set_semantic(operation):
    return {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": operation,
        "reference_target": "result_set",
        "reference_confidence": 0.99,
        "confidence": 0.99,
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
            "confidence": 0.99,
        }],
        "needs_clarification": False,
    }


@pytest.mark.parametrize(
    "case", _CASES["result_set_followups"], ids=lambda item: item["id"],
)
def test_result_set_followups_bind_structured_state_not_assistant_prose(case):
    active = _active_result_set()
    dialogue = [{
        "role": "user",
        "text": "معدلي 75 وفرعي علمي، شو التخصصات المناسبة؟",
        "planning_summary": {"active_result_set": active},
    }, {
        "role": "assistant",
        "text": "نص غير موثوق يزعم أن العدد 99.",
    }]
    semantic = reconcile_semantic_slots(
        _result_set_semantic(case["operation"]),
        question=case["question"],
        recent_dialogue=dialogue,
    )

    contract = semantic["semantic_slot_contract"]
    referenced = contract["referenced_result_set"]
    assert semantic["operation"] == case["operation"]
    assert semantic["expected_answer_type"] == case["expected_answer_type"]
    assert contract["result_set_binding"]["reference_binding_applied"] is True

    changed = case.get("changed_constraint")
    if changed:
        assert referenced["requires_recompute"] is True
        assert referenced["filters"] | changed == referenced["filters"]
        assert set(referenced["invalidated_by_current_constraints"]) >= set(changed)
        assert "members" not in referenced
    else:
        assert referenced["unique_count"] == active["unique_count"]
        assert referenced["members"] == active["members"]
