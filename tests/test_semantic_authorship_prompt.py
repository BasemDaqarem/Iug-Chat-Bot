import json

from app.prompts import PROJECT_AUTHORSHIP_SUMMARY
from app.semantic_rag import direct_answer_decision, run_semantic_planner


EXPECTED_AUTHORSHIP_ANSWER = PROJECT_AUTHORSHIP_SUMMARY


def _decision_fields(decision: dict) -> dict:
    """قرار المسار المباشر وحده، بلا حقول تشخيص فحص المدونة المضافة."""
    return {
        key: decision[key] for key in ("eligible", "reason", "answer")
    }


def test_semantic_prompt_pins_project_authorship_instead_of_model_provider():
    seen = {}

    def completion(system: str, _user: str, max_tokens: int | None = None) -> str:
        seen["system"] = system
        return json.dumps({
            "decision": "planned",
            "scope": "outside_university",
            "answer_mode": "direct",
            "direct_answer_safety": "benign_general",
            "direct_answer": EXPECTED_AUTHORSHIP_ANSWER,
            "confidence": 0.99,
            "confidence_by_dimension": {
                "scope": 0.99,
                "context": 0.99,
                "domain": 0.99,
                "entity": 0.99,
                "request": 0.99,
            },
            "context_mode": "independent",
            "operation": "conversation",
            "domains": ["general"],
            "requested_fields": ["general"],
            "entities": {},
            "claims": [],
            "needs_clarification": False,
            "unresolved_clauses": [],
        }, ensure_ascii=False)

    result = run_semantic_planner(
        question="مين طوّرك؟",
        deterministic_plan={"context_mode": "independent"},
        recent_user_turns=[],
        completion=completion,
    )

    assert f"«{EXPECTED_AUTHORSHIP_ANSWER}»" in seen["system"]
    assert "لا تذكر\nOpenAI" in seen["system"]
    assert result["direct_answer"] == EXPECTED_AUTHORSHIP_ANSWER

    decision = direct_answer_decision(
        question="مين طوّرك؟",
        semantic=result,
        enabled=True,
        min_confidence=0.92,
    )
    assert _decision_fields(decision) == {
        "eligible": True,
        "reason": "eligible",
        "answer": EXPECTED_AUTHORSHIP_ANSWER,
    }


def test_authorship_pronoun_followup_keeps_semantic_identity_policy():
    seen = {}

    def completion(system: str, _user: str, max_tokens: int | None = None) -> str:
        seen["system"] = system
        return json.dumps({
            "decision": "planned",
            "scope": "outside_university",
            "answer_mode": "direct",
            "direct_answer_safety": "benign_general",
            "direct_answer": EXPECTED_AUTHORSHIP_ANSWER,
            "confidence": 0.99,
            "confidence_by_dimension": {
                "scope": 0.99,
                "context": 0.99,
                "domain": 0.99,
                "entity": 0.99,
                "request": 0.99,
            },
            "context_mode": "followup",
            "operation": "conversation",
            "domains": ["general"],
            "requested_fields": ["general"],
            "entities": {},
            "claims": [],
            "needs_clarification": False,
            "unresolved_clauses": [],
        }, ensure_ascii=False)

    result = run_semantic_planner(
        question="مين هم؟",
        deterministic_plan={"context_mode": "followup"},
        recent_user_turns=["مين طورك؟"],
        recent_dialogue=[
            {"role": "user", "text": "مين طورك؟"},
            {"role": "assistant", "text": EXPECTED_AUTHORSHIP_ANSWER},
        ],
        completion=completion,
    )

    assert "«مين هم؟»" in seen["system"]
    assert "«مين طورك من الجامعة؟»" in seen["system"]
    assert result["direct_answer"] == EXPECTED_AUTHORSHIP_ANSWER

    generic_followup = direct_answer_decision(
        question="مين هم؟",
        semantic=result,
        enabled=True,
        min_confidence=0.92,
        university_context=True,
    )
    assert _decision_fields(generic_followup) == {
        "eligible": True,
        "reason": "eligible",
        "answer": EXPECTED_AUTHORSHIP_ANSWER,
    }

    university_detail = direct_answer_decision(
        question="مين طورك من الجامعة؟",
        semantic=result,
        enabled=True,
        min_confidence=0.92,
        university_context=True,
    )
    assert _decision_fields(university_detail) == {
        "eligible": False,
        "reason": "university_context",
        "answer": None,
    }
