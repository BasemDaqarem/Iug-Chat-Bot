import copy
import json
from types import SimpleNamespace

import pytest

from app import name_vocabulary
from app.semantic_contract import _augment_completion
from app.semantic_plan_bridge import install_semantic_plan_bridge
from app.semantic_slot_contract import install_semantic_slot_contract


@pytest.fixture(autouse=True)
def _comparison_vocabulary():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية العلوم", "program": "علوم البحار"},
            "data": {"program_name": "علوم البحار"},
        },
        {
            "scope": {"faculty": "كلية العلوم", "program": "علوم الأرض"},
            "data": {"program_name": "علوم الأرض"},
        },
    ]))
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _semantic_followup_compare():
    return {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": "compare",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "comparison_entities": ["علوم البحار", "علوم الأرض"],
        "standalone_query": "الفرق العام بين علوم البحار وعلوم الأرض",
        "needs_clarification": False,
        "confidence": 0.96,
        "confidence_by_dimension": {
            "scope": 0.99,
            "context": 0.97,
            "domain": 0.96,
            "entity": 0.95,
            "request": 0.96,
        },
        # Provider returned one generic comparison claim. The bridge must
        # complete the entity matrix before semantic_slot_contract closes it.
        "claims": [{
            "surface_text": "طيب اعطيني عنهم فرق عام",
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "comparison",
            "refined_query": "الفرق العام بين علوم البحار وعلوم الأرض",
            "confidence": 0.96,
        }],
        "unresolved_clauses": [],
    }


def test_compare_matrix_is_completed_before_slot_closure():
    question = "طيب اعطيني عنهم فرق عام بحيث شو هدف كل تخصص وعن اي بحكي"
    raw = _semantic_followup_compare()

    def base_planner(*, completion, **_kwargs):
        completion("system", "{}", max_tokens=1000)
        return copy.deepcopy(raw)

    class FakeBot:
        @staticmethod
        def _apply_semantic_plan(plan, frame, semantic, *, min_confidence=0.82):
            return True

    module = SimpleNamespace(
        IUGChatbot=FakeBot,
        run_semantic_planner=base_planner,
    )
    install_semantic_plan_bridge(module)
    install_semantic_slot_contract(module)

    result = module.run_semantic_planner(
        question=question,
        deterministic_plan={
            "context_mode": "followup",
            "claims": [{"canonical_field": "programs"}],
            "domains": ["programs"],
        },
        recent_user_turns=[],
        recent_dialogue=[],
        completion=lambda *_args, **_kwargs: json.dumps(raw, ensure_ascii=False),
    )

    assert result["decision"] == "planned"
    assert result["needs_clarification"] is False
    assert result["context_mode"] == "followup"
    assert result["comparison_entities"] == ["علوم البحار", "علوم الأرض"]
    assert [claim["entity"] for claim in result["claims"]] == [
        "علوم البحار", "علوم الأرض"
    ]
    diagnostics = result["comparison_projection_diagnostics"]
    assert diagnostics["prepared_before_semantic_closure"] is True
    assert diagnostics["semantic_claim_count_before"] == 1
    assert diagnostics["semantic_claim_count_after"] == 2
    authority = result["semantic_slot_contract"]["field_authority"]
    assert authority["closure_applied"] is True


def test_semantic_contract_teaches_short_assistant_reply_continuation():
    captured = {}

    def completion(system, user_message, *args, **kwargs):
        captured["system"] = system
        captured["payload"] = json.loads(user_message)
        return "{}"

    wrapped = _augment_completion(
        completion,
        question="نعم",
        recent_dialogue=[
            {
                "role": "assistant",
                "text": "هل تريد مقارنة عامة بين التخصصين من حيث الهدف والمجال؟",
            }
        ],
        raw_holder={},
    )
    wrapped("base", "{}")

    system = captured["system"]
    assert "context_mode=assistant_reference" in system
    assert "فلا تعامله كسؤال independent" in system
    assert "الموافقة مثل «نعم/أيوه/تمام»" in system
    assert "لا يثبت أي حقيقة" in system


def test_genuine_semantic_clarification_is_not_force_completed():
    semantic = _semantic_followup_compare()
    semantic.update({
        "decision": "clarify",
        "answer_mode": "clarify",
        "needs_clarification": True,
        "claims": semantic["claims"][:1],
    })

    def base_planner(**_kwargs):
        return copy.deepcopy(semantic)

    class FakeBot:
        @staticmethod
        def _apply_semantic_plan(plan, frame, semantic, *, min_confidence=0.82):
            return True

    module = SimpleNamespace(IUGChatbot=FakeBot, run_semantic_planner=base_planner)
    install_semantic_plan_bridge(module)

    result = module.run_semantic_planner(
        question="سؤال غير محسوم",
        deterministic_plan={},
        recent_user_turns=[],
        recent_dialogue=[],
        completion=lambda *_args, **_kwargs: "{}",
    )

    assert result["decision"] == "clarify"
    assert result["needs_clarification"] is True
    assert len(result["claims"]) == 1
    assert "comparison_projection_diagnostics" not in result
