import json
from types import SimpleNamespace

from app.semantic_diagnostics import (
    _authority_diagnostics,
    _effective_reading,
    install_semantic_planner_diagnostics,
)


def test_diagnostics_preserve_raw_model_vs_deterministic_authority():
    raw_model_json = """{
      \"decision\": \"planned\",
      \"scope\": \"university\",
      \"answer_mode\": \"rag\",
      \"context_mode\": \"assistant_reference\",
      \"operation\": \"explain\",
      \"domains\": [\"admissions\"],
      \"requested_fields\": [\"requirements\"],
      \"entities\": {\"program\": \"هندسة الحاسوب\"},
      \"standalone_query\": \"اشرح شروط هندسة الحاسوب\",
      \"needs_clarification\": false,
      \"confidence\": 0.97,
      \"confidence_by_dimension\": {\"context\": 0.99},
      \"claims\": [{
        \"canonical_field\": \"requirements\",
        \"entity\": \"هندسة الحاسوب\",
        \"refined_query\": \"شروط هندسة الحاسوب\",
        \"confidence\": 0.96
      }]
    }"""

    def fake_run_semantic_planner(*, deterministic_plan, completion, **kwargs):
        completion("system", "payload", max_tokens=100)
        return {
            "called": True,
            "status": "applied",
            "decision": "planned",
            "scope": "university",
            "answer_mode": "rag",
            # Simulates the current code-owned override.
            "context_mode": deterministic_plan["context_mode"],
            "operation": "explain",
            "domains": ["admissions"],
            "requested_fields": ["requirements"],
            "entities": {},
            "standalone_query": deterministic_plan["standalone_query"],
            "needs_clarification": False,
            "claims": [],
            "unresolved_clauses": [],
        }

    module = SimpleNamespace(run_semantic_planner=fake_run_semantic_planner)
    install_semantic_planner_diagnostics(module)

    deterministic_plan = {
        "context_mode": "independent",
        "intent": "general",
        "domains": ["general"],
        "standalone_query": "وضح",
        "claims": [],
        "entities": {},
        "requires_clarification": False,
        "unresolved_clauses": [],
    }

    result = module.run_semantic_planner(
        question="وضح",
        deterministic_plan=deterministic_plan,
        recent_user_turns=[],
        completion=lambda *args, **kwargs: raw_model_json,
    )

    assert result["model_reading"]["context_mode"] == "assistant_reference"
    assert result["deterministic_reading"]["context_mode"] == "independent"
    assert result["effective_reading"]["context_mode"] == "independent"

    context_diag = result["authority_diagnostics"]["context_mode"]
    assert context_diag["model_vs_deterministic_disagree"] is True
    assert context_diag["model_overridden"] is True
    assert context_diag["deterministic_won"] is True

    query_diag = result["authority_diagnostics"]["standalone_query"]
    assert query_diag["model_vs_deterministic_disagree"] is True
    assert query_diag["deterministic_won"] is True

    # Raw conversation/entity text must not be copied to diagnostics.
    diagnostic_text = repr({
        "model": result["model_reading"],
        "deterministic": result["deterministic_reading"],
        "effective": result["effective_reading"],
    })
    assert "هندسة الحاسوب" not in diagnostic_text
    assert "اشرح شروط هندسة الحاسوب" not in diagnostic_text


def test_semantic_input_context_is_counted_and_redacted():
    def fake_planner(*, deterministic_plan, completion, **kwargs):
        completion("system", "payload")
        return {
            "status": "applied",
            "context_mode": deterministic_plan["context_mode"],
            "requested_fields": [],
            "domains": [],
            "claims": [],
        }

    module = SimpleNamespace(run_semantic_planner=fake_planner)
    install_semantic_planner_diagnostics(module)

    result = module.run_semantic_planner(
        question="وضح",
        deterministic_plan={"context_mode": "independent", "claims": []},
        recent_user_turns=["ما شروط التحويل الداخلي؟"],
        recent_dialogue=[
            {"role": "user", "text": "ما شروط التحويل الداخلي؟"},
            {"role": "assistant", "text": "الحد الأقصى للتحويل مرتان..."},
        ],
        completion=lambda *args, **kwargs: '{"context_mode":"ambiguous"}',
    )

    input_context = result["semantic_input_context"]
    assert input_context["recent_dialogue_count"] == 2
    assert input_context["recent_user_turn_count"] == 1
    assert input_context["dialogue_roles"] == ["user", "assistant"]
    assert input_context["latest_user"]["chars"] > 0
    assert input_context["latest_assistant"]["chars"] > 0

    serialized = repr(input_context)
    assert "ما شروط التحويل الداخلي" not in serialized
    assert "الحد الأقصى للتحويل" not in serialized


def test_install_is_idempotent():
    calls = {"planner": 0}

    def fake_planner(*, deterministic_plan, completion, **kwargs):
        calls["planner"] += 1
        completion("system", "payload")
        return {
            "status": "applied",
            "context_mode": deterministic_plan["context_mode"],
            "requested_fields": [],
            "domains": [],
            "claims": [],
        }

    module = SimpleNamespace(run_semantic_planner=fake_planner)
    install_semantic_planner_diagnostics(module)
    first = module.run_semantic_planner
    install_semantic_planner_diagnostics(module)

    assert module.run_semantic_planner is first

    module.run_semantic_planner(
        deterministic_plan={"context_mode": "independent", "claims": []},
        completion=lambda *args, **kwargs: '{"context_mode":"independent"}',
    )
    assert calls["planner"] == 1


def test_override_and_scalar_provenance_are_visible_but_values_are_redacted():
    effective = _effective_reading({
        "status": "applied",
        "context_mode": "followup",
        "semantic_overrides": [
            {
                "field": "context_mode",
                "from": "followup",
                "to": "correction",
                "source": "legacy_deterministic_guess",
                "reason": "blocked_query_plan_context_reinterpretation",
                "allowed": False,
                "applied": False,
            },
            {
                "field": "standalone_query",
                "from": "استعلام دلالي حساس",
                "to": "استعلام قديم حساس",
                "source": "old_standalone_query",
                "reason": "blocked_query_plan_reinterpretation",
                "allowed": False,
                "applied": False,
            },
        ],
        "semantic_slot_contract": {
            "scalar_provenance": {
                "rate": {
                    "value": 91.0,
                    "source": "current_explicit",
                    "source_turn": "current",
                },
                "branch": {
                    "value": "علمي",
                    "source": "current_explicit",
                    "source_turn": "current",
                },
            },
        },
    })

    assert effective["semantic_overrides"][0]["from"] == "followup"
    assert effective["semantic_overrides"][0]["allowed"] is False
    assert effective["semantic_overrides"][1]["from"]["fingerprint_scheme"] == (
        "hmac-sha256-v1"
    )
    assert effective["scalar_provenance"]["rate"]["source"] == (
        "current_explicit"
    )
    serialized = json.dumps(effective, ensure_ascii=False)
    assert "استعلام دلالي حساس" not in serialized
    assert "استعلام قديم حساس" not in serialized
    assert "علمي" not in serialized
    assert "91.0" not in serialized


def test_validated_active_state_is_not_reported_as_deterministic_victory():
    model = {
        "context_mode": "independent",
        "operation": "list",
        "requested_fields": ["programs"],
    }
    deterministic = {
        "context_mode": "followup",
        "operation": "exhaustiveness",
        "requested_fields_from_claims": ["programs"],
    }
    effective = {
        "context_mode": "followup",
        "operation": "exhaustiveness",
        "requested_fields": ["programs"],
        "semantic_overrides": [
            {
                "field": "context_mode",
                "source": "validated_active_reference",
                "reason": "explicit_reference_to_active_result_set",
                "applied": True,
            },
            {
                "field": "operation",
                "source": "validated_active_reference",
                "reason": "explicit_reference_to_active_result_set",
                "applied": True,
            },
        ],
    }

    authority = _authority_diagnostics(model, deterministic, effective)

    for dimension in ("context_mode", "operation"):
        diagnostic = authority[dimension]
        assert diagnostic["effective_source"] == "validated_active_reference"
        assert diagnostic["override_source"] == "validated_active_reference"
        assert diagnostic["override_reason"] == (
            "explicit_reference_to_active_result_set"
        )
        assert diagnostic["validated_state_won"] is True
        assert diagnostic["deterministic_won"] is False
