"""Guardrails for the single-owner RAG architecture.

These tests intentionally fail if a future feature returns to stacking wrappers
on shared lifecycle methods.  New behavior belongs in a named pipeline stage or
hook, not in installer order.
"""

from app import chatbot as chatbot_module
from app.api import deps as _production_installers  # noqa: F401


def _wrapper_depth(callable_object):
    depth = 0
    seen = set()
    current = callable_object
    while hasattr(current, "__wrapped__") and id(current) not in seen:
        seen.add(id(current))
        current = current.__wrapped__
        depth += 1
    return depth


def test_semantic_lifecycle_has_one_wrapper_owner_per_method():
    assert _wrapper_depth(chatbot_module.run_semantic_planner) == 1
    assert _wrapper_depth(chatbot_module.IUGChatbot._apply_semantic_plan) == 1
    assert _wrapper_depth(chatbot_module.semantic_planning_summary) == 1
    assert _wrapper_depth(chatbot_module.merge_planning_summary) == 1


def test_rag_lifecycle_has_one_wrapper_owner_per_method():
    chatbot_class = chatbot_module.IUGChatbot
    assert _wrapper_depth(chatbot_class._prepare_all_files) == 1
    assert _wrapper_depth(chatbot_class._search_claims_for_plan) == 1
    assert _wrapper_depth(chatbot_class._generate_validated_answer) == 1
    assert _wrapper_depth(chatbot_class._build_trace_summary) == 1


def test_production_registries_are_complete_and_declarative():
    semantic = chatbot_module._semantic_pipeline_registry
    lifecycle = chatbot_module._rag_lifecycle_registry

    assert semantic["components"] == {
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
    assert lifecycle["components"] == {
        "set",
        "runtime",
        "conversation_history",
        "stage3",
        "clarification_continuity",
        "advantage",
        "diagnostics",
    }
    assert all(
        lifecycle.get(flag) is True
        for flag in (
            "prepare_installed",
            "search_installed",
            "generate_installed",
            "trace_installed",
        )
    )
