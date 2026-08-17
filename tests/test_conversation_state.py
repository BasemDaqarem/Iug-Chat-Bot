from __future__ import annotations

import time

from app.conversation_state import (
    finalize_turn_state,
    postprocess_prepared,
)
from app.semantic_rag import recall_turn_plan, turn_plan_key


class _Bot:
    def __init__(self, history=None):
        self.history = list(history or [])

    def get_history(self, _session_id):
        return list(self.history)


def test_final_state_overwrites_preliminary_cache_and_records_rendered_list():
    question = "ايش في مميزات ثانية؟"
    session_id = "guest-chain:state-test"
    prepared = {
        "kind": "llm",
        "system": "تعليمات",
        "planning_summary": {
            "operation": "list",
            "requested_fields": ["general"],
            "active_concept": {
                "concept": "advantages",
                "subject": "الجامعة الإسلامية بغزة",
            },
            "active_result_set": {
                "field": "programs",
                "kind": "eligible_programs",
                "members": [{"program": "أ"}, {"program": "ب"}],
                "unique_count": 2,
                "state_authority": "canonical_structured_evaluator",
            },
        },
        "retrieval_metadata": {},
    }
    postprocess_prepared(
        _Bot(),
        prepared,
        question=question,
        session_id=session_id,
        kwargs={"client_history": []},
    )

    metadata = finalize_turn_state(
        prepared,
        "- ميزة موثقة أولى\n- ميزة موثقة ثانية\n- ميزة موثقة ثالثة",
        {},
    )

    key = turn_plan_key(
        "", question, "*\x00conversation-chain:" + session_id
    )
    cached = recall_turn_plan(key, now=time.time(), ttl_seconds=3600)
    assert cached["active_result_set"]["kind"] == "eligible_programs"
    assert cached["active_result_set"]["unique_count"] == 2
    assert cached["presented_list_state"]["item_count"] == 3
    assert "ميزة موثقة" not in repr(cached["presented_list_state"])
    assert metadata["presented_list_state"]["item_count"] == 3


def test_presented_list_count_becomes_authoritative_context_for_answer_llm():
    state = {
        "version": "presented-list-state-v1",
        "kind": "presented_items",
        "field": "general",
        "concept": "advantages",
        "subject": "الجامعة الإسلامية بغزة",
        "item_count": 4,
        "item_fingerprints": [str(index) * 64 for index in range(1, 5)],
        "answer_sha256": "a" * 64,
        "collection_semantics": "rendered_complete_top_level_list",
        "state_authority": "rendered_answer_structure",
        "assistant_prose_used_for_university_facts": False,
    }
    prepared = {
        "kind": "llm",
        "system": "تعليمات",
        "planning_summary": {
            "operation": "count",
            "requested_fields": ["general"],
            "referenced_presented_list": state,
        },
        "retrieval_metadata": {},
    }

    result = postprocess_prepared(
        _Bot(),
        prepared,
        question="كم عددهم؟",
        session_id="guest-chain:state-count",
        kwargs={"client_history": []},
    )

    contract = result["structured_answer"]
    assert contract["authoritative"] is True
    assert contract["source"] == "presented_list_state"
    assert contract["operation"] == "count"
    assert contract["value"] == 4
    reference = result["retrieval_metadata"]["presented_list_reference"]
    assert reference["answer_llm_required"] is True
    assert reference["assistant_prose_used_for_university_facts"] is False
