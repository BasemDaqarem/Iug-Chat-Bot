"""Guardrails for the explicit, single-owner RAG architecture.

These tests intentionally fail if production returns to method replacement,
mutable registries, or import-order installers. New behavior belongs in a named
pipeline stage or policy.
"""

import inspect

import pytest

from app import chatbot as chatbot_module
from app.api import deps
from app.conversation_history_contract import postprocess_prepared
from app.rag_architecture import DEFAULT_RAG_ARCHITECTURE
from app.semantic_pipeline import _decision_snapshot, final_semantic_view


def _wrapper_depth(callable_object):
    depth = 0
    seen = set()
    current = callable_object
    while hasattr(current, "__wrapped__") and id(current) not in seen:
        seen.add(id(current))
        current = current.__wrapped__
        depth += 1
    return depth


def test_semantic_lifecycle_uses_direct_composition_without_wrappers():
    assert _wrapper_depth(chatbot_module.run_semantic_planner) == 0
    assert _wrapper_depth(chatbot_module.IUGChatbot._apply_semantic_plan) == 0
    assert _wrapper_depth(chatbot_module.semantic_planning_summary) == 0
    assert _wrapper_depth(chatbot_module.merge_planning_summary) == 0


def test_rag_lifecycle_uses_direct_composition_without_wrappers():
    chatbot_class = chatbot_module.IUGChatbot
    assert _wrapper_depth(chatbot_class._prepare_all_files) == 0
    assert _wrapper_depth(chatbot_class._search_claims_for_plan) == 0
    assert _wrapper_depth(chatbot_class._generate_validated_answer) == 0
    assert _wrapper_depth(chatbot_class._build_trace_summary) == 0


def test_production_composition_is_complete_immutable_and_declarative():
    architecture = DEFAULT_RAG_ARCHITECTURE
    assert architecture.semantic.components == {
        "contract",
        "set",
        "clarification_continuity",
        "clarification_calibration",
        "comparison",
        "slot",
        "runtime",
        "advantage",
        "diagnostics",
    }
    assert architecture.lifecycle.components == {
        "set",
        "runtime",
        "conversation_history",
        "stage3",
        "clarification_continuity",
        "advantage",
        "conversation_state",
        "diagnostics",
    }
    assert not hasattr(chatbot_module, "_semantic_pipeline_registry")
    assert not hasattr(chatbot_module, "_rag_lifecycle_registry")
    assert chatbot_module.IUGChatbot._rag_architecture is architecture


def test_api_dependencies_do_not_install_or_patch_rag_behavior():
    source = inspect.getsource(deps)
    assert "install_semantic" not in source
    assert "install_rag" not in source
    assert "register_rag_component" not in source
    assert "register_semantic_component" not in source


def test_locked_semantic_decision_rejects_later_mutation():
    semantic = {
        "status": "applied",
        "scope": "this_university",
        "entities": {"program": "برنامج تجريبي"},
    }
    semantic["final_semantic_decision"] = _decision_snapshot(semantic)
    semantic["final_semantic_decision"]["decision"]["scope"] = (
        "outside_university"
    )

    with pytest.raises(
        ValueError, match="final_semantic_decision was modified"
    ):
        final_semantic_view(semantic)


def test_conversation_recall_projects_state_for_answer_llm():
    class Bot:
        @staticmethod
        def get_history(_session_id):
            return [{"user": "سؤال سابق", "assistant": "جواب سابق"}]

    prepared = {
        "kind": "llm",
        "system": "تعليمات",
        "source": "uploaded_files_all_llm",
        "retrieval_metadata": {
            "semantic_planner": {
                "status": "applied",
                "operation": "conversation",
            },
        },
    }

    result = postprocess_prepared(
        Bot(),
        prepared,
        question="هات السؤال والجواب السابق",
        session_id="session-test",
        kwargs={},
    )

    recall = result["retrieval_metadata"]["conversation_history_recall"]
    assert recall["exact_recall_applied"] is True
    assert recall["answer_llm_required"] is True
    assert result["source"] == "conversation_history_state_llm"
    assert "جواب سابق" in result["system"]
    assert "answer" not in result


def test_low_risk_general_direct_route_keeps_single_semantic_call(monkeypatch):
    bot = chatbot_module.IUGChatbot.__new__(chatbot_module.IUGChatbot)
    monkeypatch.setattr(
        chatbot_module.embeddings, "embed_query", lambda _question: None
    )
    prepared = {
        "answer": "جواب عام من المخطط",
        "retrieval_metadata": {"semantic_planner_call_count": 1},
    }

    answer, _vector, metadata = bot._accept_direct_planner_answer(
        prepared, "سؤال عام منخفض المخاطر"
    )

    assert answer == "جواب عام من المخطط"
    assert metadata["final_answer_origin"] == "semantic_planner_direct"
    assert metadata["llm_call_count"] == 1
    assert metadata["generation_latency_ms"] == 0
