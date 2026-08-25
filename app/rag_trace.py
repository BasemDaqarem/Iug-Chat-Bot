"""Pure trace projection and redaction.

Trace construction consumes completed pipeline state and never mutates a plan,
evidence map, answer, or conversation state.
"""

from __future__ import annotations

import hashlib
import hmac

from app import config


_TRACE_FREE_TEXT_KEYS = {
    "question", "original_question", "standalone_query",
    "retrieval_question", "retrieval_query", "refined_query",
    "surface_text", "entity", "reference", "active_topic", "subject",
    "observed_current_subject", "resolved_entity", "clarification_question",
    "context_used", "direct_answer",
}
_TRACE_FREE_TEXT_COLLECTION_KEYS = {
    "comparison_entities", "entity_candidates", "unresolved_clauses",
    "rejected_history_academic_anchor", "entity_terms",
    "unevaluated_programs", "indeterminate_programs", "members",
}
_TRACE_SENSITIVE_MAPPING_KEYS = {
    "entities", "metadata_filters", "filters", "current_explicit_slots",
    "active_academic_constraints", "semantic_metadata_filters",
    "context_only_entities",
}


def _trace_pseudonym(value: object, *, purpose: str, length: int = 64) -> str:
    digest = hmac.new(
        config.JWT_SECRET.encode("utf-8"),
        f"rag-trace:{purpose}\x00{value}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:length]


def _redact_trace_payload(value, replacement: str):
    """Recursively redact free text while retaining diagnostic structure."""
    if isinstance(value, dict):
        result = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key in _TRACE_FREE_TEXT_KEYS:
                result[raw_key] = (
                    replacement if item not in (None, "", [], {}) else item
                )
            elif key in _TRACE_FREE_TEXT_COLLECTION_KEYS:
                result[raw_key] = (
                    [replacement] if item else item
                )
            elif key in _TRACE_SENSITIVE_MAPPING_KEYS and isinstance(item, dict):
                result[raw_key] = {
                    child_key: replacement
                    for child_key, child_value in item.items()
                    if child_value not in (None, "")
                }
            else:
                result[raw_key] = _redact_trace_payload(item, replacement)
        return result
    if isinstance(value, list):
        return [_redact_trace_payload(item, replacement) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_trace_payload(item, replacement) for item in value)
    return value

def timing_breakdown(
    events: list[dict],
    *,
    retrieval_latency_ms: int,
    total_latency_ms: int,
) -> dict:
    """Aggregate non-overlapping provider timings from trace events."""
    external_scopes = {
        "query_embeddings", "reranker", "llm_completion"
    }
    external_events = [
        event for event in events
        if event.get("scope") in external_scopes
    ]

    def event_ms(event: dict) -> int:
        value = event.get("latency_ms")
        return int(value) if isinstance(value, (int, float)) else 0

    def by_phase(values: list[dict]) -> dict[str, int]:
        result: dict[str, int] = {}
        for event in values:
            phase = str(event.get("phase") or "unattributed")
            result[phase] = result.get(phase, 0) + event_ms(event)
        return result

    embedding_events = [
        event for event in events
        if event.get("scope") == "query_embeddings"
    ]
    reranker_events = [
        event for event in events
        if event.get("scope") == "reranker"
    ]
    llm_events = [
        event for event in events
        if event.get("scope") == "llm_completion"
    ]
    mongo_events = [
        event for event in events
        if event.get("scope") == "mongo_governance_cache"
    ]
    llm_components: dict[str, dict] = {}
    for event in llm_events:
        component = str(event.get("component") or "unspecified")
        item = llm_components.setdefault(component, {
            "calls": 0,
            "total_ms": 0,
            "error_count": 0,
            "statuses": [],
            "models": [],
            "error_types": [],
            "error_cause_types": [],
            "upstream_statuses": [],
            "upstream_error_categories": [],
        })
        item["calls"] += 1
        item["total_ms"] += event_ms(event)
        item["error_count"] += int(event.get("status") == "error")
        if event.get("status") not in item["statuses"]:
            item["statuses"].append(event.get("status"))
        if event.get("model") not in item["models"]:
            item["models"].append(event.get("model"))
        if (
            event.get("error_type")
            and event.get("error_type") not in item["error_types"]
        ):
            item["error_types"].append(event.get("error_type"))
        if (
            event.get("error_cause_type")
            and event.get("error_cause_type")
            not in item["error_cause_types"]
        ):
            item["error_cause_types"].append(
                event.get("error_cause_type")
            )
        if (
            isinstance(event.get("upstream_status"), int)
            and event.get("upstream_status")
            not in item["upstream_statuses"]
        ):
            item["upstream_statuses"].append(event.get("upstream_status"))
        if (
            event.get("upstream_error_category")
            and event.get("upstream_error_category")
            not in item["upstream_error_categories"]
        ):
            item["upstream_error_categories"].append(
                event.get("upstream_error_category")
            )
    for item in llm_components.values():
        item["status"] = (
            item["statuses"][0] if len(item["statuses"]) == 1 else "mixed"
        )
        item["model"] = (
            item["models"][0] if len(item["models"]) == 1 else "mixed"
        )
        item["error_type"] = (
            item["error_types"][0]
            if len(item["error_types"]) == 1
            else "mixed" if item["error_types"] else None
        )
        item["error_cause_type"] = (
            item["error_cause_types"][0]
            if len(item["error_cause_types"]) == 1
            else "mixed" if item["error_cause_types"] else None
        )
        item["upstream_status"] = (
            item["upstream_statuses"][0]
            if len(item["upstream_statuses"]) == 1
            else "mixed" if item["upstream_statuses"] else None
        )
        item["upstream_error_category"] = (
            item["upstream_error_categories"][0]
            if len(item["upstream_error_categories"]) == 1
            else "mixed" if item["upstream_error_categories"] else None
        )

    phase_external = by_phase(external_events)
    retrieval_external_ms = phase_external.get("retrieval", 0)
    answer_external_ms = phase_external.get("answer_pipeline", 0)
    answer_pipeline_ms = max(0, total_latency_ms - retrieval_latency_ms)
    external_total_ms = sum(event_ms(event) for event in external_events)
    embedding_provider_calls = sum(
        int(event.get("provider_call_count") or 0)
        for event in embedding_events
    )
    embedding_query_count = sum(
        int(event.get("query_count") or 0)
        for event in embedding_events
    )
    embedding_cache_hits = sum(
        int(event.get("cache_hit_count") or 0)
        for event in embedding_events
    )
    embedding_cache_misses = sum(
        int(event.get("cache_miss_count") or 0)
        for event in embedding_events
    )
    embedding_error_count = sum(
        int(event.get("status") == "error")
        for event in embedding_events
    )
    embedding_by_phase = by_phase(embedding_events)
    return {
        "total_ms": total_latency_ms,
        # Flat compatibility fields make the trace directly consumable by
        # the failure-triage timing schema; the richer nested form remains
        # below for dashboards.
        "embeddingprovider_calls": embedding_provider_calls,
        "query_count": embedding_query_count,
        "cache_hits": embedding_cache_hits,
        "cache_misses": embedding_cache_misses,
        "by_phase_ms": embedding_by_phase,
        "error_count": embedding_error_count,
        "phases": {
            "retrieval": {
                "wall_ms": retrieval_latency_ms,
                "external_services_ms": retrieval_external_ms,
                "local_and_uninstrumented_ms": max(
                    0, retrieval_latency_ms - retrieval_external_ms
                ),
            },
            "answer_pipeline": {
                "wall_ms": answer_pipeline_ms,
                "external_services_ms": answer_external_ms,
                "local_and_uninstrumented_ms": max(
                    0, answer_pipeline_ms - answer_external_ms
                ),
            },
        },
        "embedding": {
            "events": len(embedding_events),
            "provider_calls": embedding_provider_calls,
            "query_count": embedding_query_count,
            "cache_hits": embedding_cache_hits,
            "cache_misses": embedding_cache_misses,
            "total_ms": sum(event_ms(event) for event in embedding_events),
            "by_phase_ms": embedding_by_phase,
            "error_count": embedding_error_count,
        },
        "reranker": {
            "calls": sum(
                int(isinstance(event.get("latency_ms"), (int, float)))
                for event in reranker_events
            ),
            "total_ms": sum(event_ms(event) for event in reranker_events),
            "by_phase_ms": by_phase(reranker_events),
            "error_count": sum(
                int(event.get("status") in {
                    "error_fallback", "empty_fallback"
                })
                for event in reranker_events
            ),
        },
        "llm": {
            "calls": len(llm_events),
            "total_ms": sum(event_ms(event) for event in llm_events),
            "by_phase_ms": by_phase(llm_events),
            "components": llm_components,
            "error_count": sum(
                int(event.get("status") == "error")
                for event in llm_events
            ),
        },
        "mongo_governance": {
            "lookups": len(mongo_events),
            "lookup_total_ms": sum(
                event_ms(event) for event in mongo_events
            ),
            "by_phase_ms": by_phase(mongo_events),
            "cache_hits": sum(
                int(bool(event.get("cache_hit")))
                for event in mongo_events
            ),
            "statuses": [
                event.get("status") for event in mongo_events
            ],
            "last_refresh_ms": max(
                (
                    int(event.get("last_refresh_ms") or 0)
                    for event in mongo_events
                ),
                default=0,
            ),
            "last_error": next(
                (
                    event.get("last_error")
                    for event in reversed(mongo_events)
                    if event.get("last_error")
                ),
                None,
            ),
        },
        "external_services_total_ms": external_total_ms,
        "local_and_uninstrumented_total_ms": max(
            0, total_latency_ms - external_total_ms
        ),
        "trace_event_count": len(events),
    }

def build_trace_summary(
    self,
    *,
    trace_id: str,
    question: str,
    session_id: str,
    allowed_collections: set[str] | None,
    prepared: dict | None,
    validation_metadata: dict | None,
    events: list[dict],
    retrieval_latency_ms: int,
    total_latency_ms: int,
    error_type: str | None = None,
) -> dict:
    """Collapse detailed request-local events into one safe audit record."""
    prepared_metadata = (prepared or {}).get("retrieval_metadata", {})
    query_plan = dict(prepared_metadata.get("query_plan", {}))
    contract = (
        prepared_metadata.get("evidence_map")
        or prepared_metadata.get("evidence_contract", {})
    )
    validation = validation_metadata or {}

    before_rerank: list[str] = []
    after_rerank: list[str] = []
    reranker_events = []
    for event in events:
        for candidate in event.get("candidates", []):
            candidate_id = candidate.get("candidate_id") or candidate.get(
                "chunk_sha256"
            )
            if candidate_id and candidate_id not in before_rerank:
                before_rerank.append(candidate_id)
        if event.get("scope") == "reranker":
            reranker_events.append({
                "status": event.get("status"),
                "latency_ms": event.get("latency_ms"),
                "error_type": event.get("error_type"),
            })
            for candidate in event.get("selected", []):
                candidate_id = candidate.get("chunk_sha256")
                if candidate_id and candidate_id not in after_rerank:
                    after_rerank.append(candidate_id)

    evidence_ids = [
        hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        for chunk in (prepared or {}).get("chunks", [])
    ]
    retry_reasons = []
    if prepared_metadata.get("coverage_retry_query"):
        retry_reasons.append("evidence_coverage")
    if validation.get("answer_check_retry"):
        retry_reasons.append("answer_validation")
    if any(
        item.get("status") not in {None, "applied"}
        for item in reranker_events
    ):
        retry_reasons.append("reranker_fallback")

    privacy_trace = query_plan.get("intent") == "privacy"
    standalone_query = query_plan.get("standalone_query")
    standalone_query_hash = (
        _trace_pseudonym(standalone_query, purpose="standalone-query")
        if standalone_query else None
    )
    if standalone_query and (
        privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT
    ):
        standalone_query = (
            "[redacted:privacy]" if privacy_trace else "[redacted:config]"
        )
        for key in (
            "original_question", "standalone_query", "retrieval_question"
        ):
            if key in query_plan:
                query_plan[key] = standalone_query
        if privacy_trace:
            query_plan["entities"] = {}
    if privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT:
        query_plan = _redact_trace_payload(
            query_plan,
            "[redacted:privacy]" if privacy_trace else "[redacted:config]",
        )
    scope_value = (
        "*" if allowed_collections is None
        else "\x00".join(sorted(allowed_collections))
    )
    timing_breakdown = self._timing_breakdown(
        events,
        retrieval_latency_ms=retrieval_latency_ms,
        total_latency_ms=total_latency_ms,
    )
    return {
        "trace_id": trace_id,
        "pipeline_version": config.RAG_PIPELINE_VERSION,
        "index_version": prepared_metadata.get(
            "index_version", self.index_version
        ),
        "session_id_hash": _trace_pseudonym(
            session_id, purpose="session", length=16
        ),
        "question_hash": _trace_pseudonym(
            question, purpose="question"
        ),
        "access_scope_hash": _trace_pseudonym(
            scope_value, purpose="access-scope", length=16
        ),
        "context_mode": query_plan.get("context_mode"),
        "standalone_query": standalone_query,
        "standalone_query_hash": standalone_query_hash,
        "query_plan": query_plan,
        "retrieval_cache_hit": False,
        "candidate_ids_before_rerank": before_rerank,
        "candidate_ids_after_rerank": after_rerank,
        "selected_evidence_ids": evidence_ids,
        "structured_fields": contract.get("resolved_fields", []),
        "eligibility_evaluation": _redact_trace_payload(
            prepared_metadata.get("eligibility_evaluation"),
            "[redacted:privacy]" if privacy_trace else "[redacted:config]",
        ) if prepared_metadata.get("eligibility_evaluation") else None,
        "claim_coverage": _redact_trace_payload(
            contract.get("claim_coverage", {}),
            "[redacted:privacy]" if privacy_trace else "[redacted:config]",
        ) if (privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT) else contract.get(
            "claim_coverage", {}
        ),
        "evidence_coverage_complete": contract.get(
            "coverage_complete", contract.get("sufficient", False)
        ),
        # Legacy alias; coverage is advisory in v6.
        "evidence_sufficient": contract.get(
            "coverage_complete", contract.get("sufficient", False)
        ),
        "reranker_status": prepared_metadata.get("rerank_status"),
        "reranker_events": reranker_events,
        "history_turn_ids_used": validation.get(
            "history_turn_ids_used", []
        ),
        "prompt_sha256": validation.get("prompt_sha256"),
        "llm_model": (
            config.SEMANTIC_PLANNER_MODEL
            if validation.get("final_answer_origin")
            == "semantic_planner_direct"
            else config.CHAT_API_MODEL
        ),
        "semantic_planner_model": prepared_metadata.get(
            "semantic_planner", {}
        ).get("model"),
        "semantic_planner_error_type": prepared_metadata.get(
            "semantic_planner", {}
        ).get("error_type"),
        "semantic_planner_mode": prepared_metadata.get(
            "semantic_planner_mode"
        ),
        "semantic_planner_comparison": _redact_trace_payload(
            prepared_metadata.get("semantic_planner_comparison", {}),
            "[redacted:privacy]" if privacy_trace else "[redacted:config]",
        ) if (privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT) else prepared_metadata.get(
            "semantic_planner_comparison", {}
        ),
        "direct_answer_route": _redact_trace_payload(
            prepared_metadata.get("direct_answer", {}),
            "[redacted:privacy]" if privacy_trace else "[redacted:config]",
        ) if (privacy_trace or not config.TRACE_INCLUDE_QUERY_TEXT) else prepared_metadata.get(
            "direct_answer", {}
        ),
        "answer_validation": {
            # «initial» = اكتشافات المرور الأول قبل التصحيح، و«final» =
            # اكتشافات الجواب المُسلَّم فعلاً (فارغة = نظيف حقاً، لا فارغة
            # لأن إعادة التوليد لم تجري).
            "initial_issues": validation.get(
                "answer_check_initial_issues",
                validation.get("answer_check_issues", []),
            ),
            "final_issues": validation.get("answer_check_issues", []),
            "turn_status": validation.get("turn_status"),
            "generation_outcome": validation.get("generation_outcome"),
            "generation_count": validation.get("llm_generation_count", 0),
            "llm_call_count": validation.get("llm_call_count", 0),
            "final_answer_origin": validation.get("final_answer_origin"),
            "semantic_verifier": validation.get("semantic_verifier"),
            "verification_outcome": validation.get(
                "verification_outcome"
            ),
            "integrity_findings": validation.get(
                "answer_integrity_findings", []
            ),
            "advisory_only": validation.get(
                "answer_integrity_advisory_only", True
            ),
            "structured_answer_integrity": validation.get(
                "structured_answer_integrity"
            ),
        },
        "retry_reason": retry_reasons or None,
        "latency_ms": {
            "retrieval": retrieval_latency_ms,
            "generation": validation.get("generation_latency_ms", 0),
            "total": total_latency_ms,
        },
        "timing_breakdown": timing_breakdown,
        "error_type": error_type,
    }

redact_trace_payload = _redact_trace_payload

__all__ = [
    "build_trace_summary",
    "timing_breakdown",
    "redact_trace_payload",
]
