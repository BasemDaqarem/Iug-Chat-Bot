import json

from app.semantic_rag import direct_answer_decision, run_semantic_planner


EXPECTED_AUTHORSHIP_ANSWER = "فريق تقني من مهندسي الجامعة الإسلامية"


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
    assert decision == {
        "eligible": True,
        "reason": "eligible",
        "answer": EXPECTED_AUTHORSHIP_ANSWER,
    }
