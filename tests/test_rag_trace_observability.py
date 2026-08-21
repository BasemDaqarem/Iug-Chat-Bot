from types import SimpleNamespace

from app.rag_trace import build_trace_summary, timing_breakdown


def test_llm_timing_preserves_safe_error_type_for_each_component():
    result = timing_breakdown(
        [{
            "scope": "llm_completion",
            "component": "semantic_planner",
            "phase": "retrieval",
            "status": "error",
            "latency_ms": 7312,
            "model": "planner-model",
            "error_type": "UpstreamServiceError",
            "error_cause_type": "ReadTimeout",
            "upstream_status": 504,
            "upstream_error_category": "timeout",
        }],
        retrieval_latency_ms=8000,
        total_latency_ms=9000,
    )

    component = result["llm"]["components"]["semantic_planner"]
    assert component["error_count"] == 1
    assert component["error_type"] == "UpstreamServiceError"
    assert component["error_types"] == ["UpstreamServiceError"]
    assert component["error_cause_type"] == "ReadTimeout"
    assert component["error_cause_types"] == ["ReadTimeout"]
    assert component["upstream_status"] == 504
    assert component["upstream_statuses"] == [504]
    assert component["upstream_error_category"] == "timeout"
    assert component["upstream_error_categories"] == ["timeout"]


def test_trace_summary_exposes_planner_error_type_without_prompt_text():
    owner = SimpleNamespace(
        index_version="index-v1",
        _timing_breakdown=timing_breakdown,
    )
    result = build_trace_summary(
        owner,
        trace_id="trace-1",
        question="سؤال خاص لا يجب تسجيل نصه",
        session_id="session-1",
        allowed_collections={"public"},
        prepared={
            "chunks": [],
            "retrieval_metadata": {
                "query_plan": {
                    "context_mode": "followup",
                    "standalone_query": "نص حساس",
                },
                "semantic_planner": {
                    "model": "planner-model",
                    "error_type": "ReadTimeout",
                },
                "semantic_planner_mode": "assist",
            },
        },
        validation_metadata={},
        events=[],
        retrieval_latency_ms=50,
        total_latency_ms=80,
    )

    assert result["semantic_planner_error_type"] == "ReadTimeout"
    assert result["standalone_query"] != "نص حساس"
