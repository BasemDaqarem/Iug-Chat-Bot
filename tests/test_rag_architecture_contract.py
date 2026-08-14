"""Guardrails for the explicit, single-owner RAG architecture.

These tests intentionally fail if production returns to method replacement,
mutable registries, or import-order installers. New behavior belongs in a named
pipeline stage or policy.
"""

from app import chatbot as chatbot_module
from app.rag_architecture import DEFAULT_RAG_ARCHITECTURE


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
        "diagnostics",
    }
    assert not hasattr(chatbot_module, "_semantic_pipeline_registry")
    assert not hasattr(chatbot_module, "_rag_lifecycle_registry")
    assert chatbot_module.IUGChatbot._rag_architecture is architecture
