from __future__ import annotations

import time

from app.advantage_continuity_contract import (
    _commit_advantage_state,
    _prepare_advantage_batch,
)


class _UploadedStub:
    pass


class _BotStub:
    def __init__(self, history=None):
        self._history = list(history or [])
        self._uploaded = _UploadedStub()

    def get_history(self, _session_id):
        return list(self._history)


def _prepared(chunks, *, operation="list", fields=None):
    fields = list(fields or ["general"])
    return {
        "kind": "llm",
        "system": "\n".join(chunks),
        "chunks": list(chunks),
        "validation_chunks": list(chunks),
        "planning_summary": {
            "operation": operation,
            "requested_fields": fields,
            "active_concept": {
                "concept": "advantages",
                "subject": "الجامعة الإسلامية بغزة",
                "source": "validated_active_reference",
            },
        },
        "retrieval_metadata": {
            # QueryPlan metadata intentionally has no operation/requested_fields.
            # Those fields belong to the final semantic planning summary.
            "query_plan": {
                "intent": "general",
                "domains": ["general"],
                "claims": [
                    {"canonical_field": field} for field in fields
                ],
            },
            "authoritative_evidence_count": 0,
        },
    }


def test_advantage_followup_uses_semantic_summary_and_selects_unseen_evidence():
    initial_question = "ليش اختار الجامعة الإسلامية وما اختار جامعة ثانية؟"
    initial_chunks = [f"ميزة موثقة {index}" for index in range(10)]
    initial = _prepared(initial_chunks, operation="explain")
    bot = _BotStub()

    initial = _prepare_advantage_batch(
        bot,
        initial,
        question=initial_question,
        session_id="guest-chain:test",
        client_history=None,
        allowed_collections=None,
        private_context=False,
    )
    assert initial["chunks"] == initial_chunks[:8]
    assert initial["retrieval_metadata"]["concept_result_set"][
        "current_batch_count"
    ] == 8

    _commit_advantage_state(initial, {})
    bot._history = [{
        "user": initial_question,
        "assistant": "جواب سابق لا يُستخدم كدليل",
        "at": time.time(),
        "planning": initial["planning_summary"],
    }]

    followup_chunks = [f"ميزة موثقة {index}" for index in range(12)]
    followup = _prepare_advantage_batch(
        bot,
        _prepared(followup_chunks),
        question="ايش في مميزات ثانية؟",
        session_id="guest-chain:test",
        client_history=None,
        allowed_collections=None,
        private_context=False,
    )

    assert followup["chunks"] == followup_chunks[8:]
    state = followup["retrieval_metadata"]["concept_result_set"]
    assert state["current_batch_count"] == 4
    assert state["presented_count"] == 8
    assert state["assistant_prose_used"] is False


def test_advantage_contract_does_not_capture_an_exact_link_request():
    prepared = _prepared(
        ["دليل رابط"], operation="lookup", fields=["link"]
    )
    # Even an older summary without requested_fields remains protected by the
    # canonical fields already carried in QueryPlan claims.
    prepared["planning_summary"]["requested_fields"] = []

    result = _prepare_advantage_batch(
        _BotStub(),
        prepared,
        question="أعطني الرابط",
        session_id="guest-chain:test",
        client_history=None,
        allowed_collections=None,
        private_context=False,
    )

    assert result["chunks"] == ["دليل رابط"]
    assert "concept_result_set" not in result["retrieval_metadata"]
