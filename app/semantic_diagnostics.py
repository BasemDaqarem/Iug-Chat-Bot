"""Non-invasive diagnostics for semantic-vs-deterministic planner authority.

This module deliberately does NOT change retrieval or planning decisions.  It
wraps the semantic planner call used by ``app.chatbot`` and records three safe
views in the returned metadata:

* ``model_reading``: what the semantic LLM returned before post-processing.
* ``deterministic_reading``: the plan that existed before the semantic call.
* ``effective_reading``: the semantic planner result after code-owned guards.

It also mirrors those safe diagnostics into the final ``RAG_TRACE`` summary so
production logs expose the model/deterministic/effective authority decision
without changing retrieval, planning, or answer behavior.

Free-text queries and entity values are never copied into diagnostics.  They
are represented by length + SHA-256 fingerprints so production traces remain
useful for disagreement analysis without leaking conversation text.
"""

from __future__ import annotations

from functools import wraps
import hashlib
import json
from typing import Any


_TEXT_LIMIT = 4000
_TRACE_DIAGNOSTIC_KEYS = (
    "model_reading",
    "deterministic_reading",
    "effective_reading",
    "authority_diagnostics",
)


def _text_fingerprint(value: Any) -> dict[str, Any] | None:
    text = str(value or "").strip()
    if not text:
        return None
    bounded = text[:_TEXT_LIMIT]
    return {
        "chars": len(text),
        "sha256": hashlib.sha256(bounded.encode("utf-8")).hexdigest(),
        "truncated_for_hash": len(text) > len(bounded),
    }


def _entity_fingerprints(values: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(values, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for key, value in values.items():
        fingerprint = _text_fingerprint(value)
        if fingerprint:
            result[str(key)] = fingerprint
    return result


def _claim_summary(values: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(values, list):
        return result
    for item in values[:24]:
        if not isinstance(item, dict):
            continue
        result.append({
            "canonical_field": item.get("canonical_field"),
            "answer_type": item.get("answer_type"),
            "confidence": item.get("confidence"),
            "entity": _text_fingerprint(item.get("entity")),
            "refined_query": _text_fingerprint(item.get("refined_query")),
        })
    return result


def _extract_json(text: str) -> dict[str, Any]:
    value = str(text or "").strip()
    if value.startswith("```"):
        first_newline = value.find("\n")
        if first_newline >= 0:
            value = value[first_newline + 1:]
        if value.rstrip().endswith("```"):
            value = value.rstrip()[:-3].rstrip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(value):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(value[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("semantic diagnostic capture did not contain JSON")


def _model_reading(parsed: dict[str, Any]) -> dict[str, Any]:
    confidence = parsed.get("confidence_by_dimension")
    if not isinstance(confidence, dict):
        confidence = {}
    direct_answer = str(parsed.get("direct_answer") or "").strip()
    return {
        "decision": parsed.get("decision"),
        "scope": parsed.get("scope"),
        "answer_mode": parsed.get("answer_mode"),
        "context_mode": parsed.get("context_mode"),
        "operation": parsed.get("operation"),
        "program_granularity": parsed.get("program_granularity"),
        "domains": list(parsed.get("domains") or [])[:24],
        "requested_fields": list(parsed.get("requested_fields") or [])[:24],
        "needs_clarification": bool(parsed.get("needs_clarification")),
        "confidence": parsed.get("confidence"),
        "confidence_by_dimension": {
            str(key): value for key, value in confidence.items()
        },
        "entities": _entity_fingerprints(parsed.get("entities")),
        "standalone_query": _text_fingerprint(parsed.get("standalone_query")),
        "claims": _claim_summary(parsed.get("claims")),
        "unresolved_clause_count": len(parsed.get("unresolved_clauses") or []),
        "direct_answer_available": bool(direct_answer),
        "direct_answer": _text_fingerprint(direct_answer),
    }


def _deterministic_reading(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, dict):
        return {}
    claims = plan.get("claims") or []
    fields = list(dict.fromkeys(
        str(item.get("canonical_field"))
        for item in claims
        if isinstance(item, dict) and item.get("canonical_field")
    ))
    return {
        "context_mode": plan.get("context_mode"),
        "intent": plan.get("intent"),
        "domains": list(plan.get("domains") or [])[:24],
        "requested_fields_from_claims": fields[:24],
        "requires_clarification": bool(plan.get("requires_clarification")),
        "entities": _entity_fingerprints(plan.get("entities")),
        "standalone_query": _text_fingerprint(plan.get("standalone_query")),
        "claims": _claim_summary(claims),
        "unresolved_clause_count": len(plan.get("unresolved_clauses") or []),
    }


def _effective_reading(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    return {
        "status": result.get("status"),
        "decision": result.get("decision"),
        "scope": result.get("scope"),
        "answer_mode": result.get("answer_mode"),
        "context_mode": result.get("context_mode"),
        "operation": result.get("operation"),
        "program_granularity": result.get("program_granularity"),
        "domains": list(result.get("domains") or [])[:24],
        "requested_fields": list(result.get("requested_fields") or [])[:24],
        "needs_clarification": bool(result.get("needs_clarification")),
        "entities": _entity_fingerprints(result.get("entities")),
        "standalone_query": _text_fingerprint(result.get("standalone_query")),
        "claims": _claim_summary(result.get("claims")),
        "unresolved_clause_count": len(result.get("unresolved_clauses") or []),
    }


def _authority_diagnostics(
    model: dict[str, Any],
    deterministic: dict[str, Any],
    effective: dict[str, Any],
) -> dict[str, Any]:
    model_context = model.get("context_mode")
    deterministic_context = deterministic.get("context_mode")
    effective_context = effective.get("context_mode")

    model_fields = sorted(str(v) for v in model.get("requested_fields") or [])
    deterministic_fields = sorted(
        str(v) for v in deterministic.get("requested_fields_from_claims") or []
    )
    effective_fields = sorted(
        str(v) for v in effective.get("requested_fields") or []
    )

    model_query = model.get("standalone_query") or {}
    deterministic_query = deterministic.get("standalone_query") or {}
    effective_query = effective.get("standalone_query") or {}
    model_query_hash = model_query.get("sha256")
    deterministic_query_hash = deterministic_query.get("sha256")
    effective_query_hash = effective_query.get("sha256")

    return {
        "context_mode": {
            "model": model_context,
            "deterministic": deterministic_context,
            "effective": effective_context,
            "model_vs_deterministic_disagree": bool(
                model_context and deterministic_context
                and model_context != deterministic_context
            ),
            "model_overridden": bool(
                model_context and effective_context
                and model_context != effective_context
            ),
            "deterministic_won": bool(
                model_context and deterministic_context and effective_context
                and model_context != deterministic_context
                and effective_context == deterministic_context
            ),
        },
        "requested_fields": {
            "model": model_fields,
            "deterministic": deterministic_fields,
            "effective": effective_fields,
            "model_vs_deterministic_disagree": model_fields != deterministic_fields,
            "model_overridden": bool(model_fields and model_fields != effective_fields),
        },
        "standalone_query": {
            "model_sha256": model_query_hash,
            "deterministic_sha256": deterministic_query_hash,
            "effective_sha256": effective_query_hash,
            "model_vs_deterministic_disagree": bool(
                model_query_hash and deterministic_query_hash
                and model_query_hash != deterministic_query_hash
            ),
            "model_overridden": bool(
                model_query_hash and effective_query_hash
                and model_query_hash != effective_query_hash
            ),
            "deterministic_won": bool(
                model_query_hash and deterministic_query_hash and effective_query_hash
                and model_query_hash != deterministic_query_hash
                and effective_query_hash == deterministic_query_hash
            ),
        },
    }


def _semantic_trace_metadata(prepared: Any) -> dict[str, Any]:
    """Return the already-redacted semantic planner metadata used by tracing."""
    if not isinstance(prepared, dict):
        return {}
    retrieval_metadata = prepared.get("retrieval_metadata")
    if not isinstance(retrieval_metadata, dict):
        return {}
    semantic = retrieval_metadata.get("semantic_planner")
    return semantic if isinstance(semantic, dict) else {}


def _install_trace_summary_diagnostics(chatbot_module: Any) -> None:
    """Mirror authority diagnostics into the top-level RAG_TRACE summary."""
    chatbot_class = getattr(chatbot_module, "IUGChatbot", None)
    if chatbot_class is None:
        return
    if getattr(chatbot_class, "_semantic_trace_diagnostics_installed", False):
        return
    original = getattr(chatbot_class, "_build_trace_summary", None)
    if not callable(original):
        return

    @wraps(original)
    def wrapped_build_trace_summary(self, *args, **kwargs):
        summary = original(self, *args, **kwargs)
        if not isinstance(summary, dict):
            return summary

        semantic = _semantic_trace_metadata(kwargs.get("prepared"))
        for key in _TRACE_DIAGNOSTIC_KEYS:
            if key in semantic:
                summary[key] = semantic[key]
        if "model_reading_error" in semantic:
            summary["model_reading_error"] = semantic["model_reading_error"]
        return summary

    chatbot_class._build_trace_summary = wrapped_build_trace_summary
    chatbot_class._semantic_trace_diagnostics_installed = True


def install_semantic_planner_diagnostics(chatbot_module: Any) -> None:
    """Install diagnostic-only planner capture and RAG_TRACE projection."""
    if getattr(chatbot_module, "_semantic_authority_diagnostics_installed", False):
        _install_trace_summary_diagnostics(chatbot_module)
        return
    original = getattr(chatbot_module, "run_semantic_planner", None)
    if original is None:
        _install_trace_summary_diagnostics(chatbot_module)
        return

    @wraps(original)
    def wrapped(*args, **kwargs):
        deterministic_plan = kwargs.get("deterministic_plan")
        raw_holder: dict[str, str] = {}
        completion = kwargs.get("completion")

        if callable(completion):
            @wraps(completion)
            def capture_completion(*completion_args, **completion_kwargs):
                raw = completion(*completion_args, **completion_kwargs)
                raw_holder["raw"] = raw
                return raw

            kwargs = dict(kwargs)
            kwargs["completion"] = capture_completion

        result = original(*args, **kwargs)
        if not isinstance(result, dict):
            return result

        deterministic = _deterministic_reading(deterministic_plan)
        effective = _effective_reading(result)
        try:
            parsed = _extract_json(raw_holder.get("raw", ""))
            model = _model_reading(parsed)
            parse_error = None
        except Exception as exc:
            model = {}
            parse_error = type(exc).__name__

        result["model_reading"] = model
        result["deterministic_reading"] = deterministic
        result["effective_reading"] = effective
        result["authority_diagnostics"] = _authority_diagnostics(
            model, deterministic, effective
        )
        if parse_error:
            result["model_reading_error"] = parse_error
        return result

    chatbot_module.run_semantic_planner = wrapped
    chatbot_module._semantic_authority_diagnostics_installed = True
    _install_trace_summary_diagnostics(chatbot_module)


__all__ = ["install_semantic_planner_diagnostics"]
