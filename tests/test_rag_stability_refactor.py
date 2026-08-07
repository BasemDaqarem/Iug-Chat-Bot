import json
import time

from app import query_rewrite
from app.chatbot import IUGChatbot
from app.conversation_frame import (
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    build_query_plan,
)
from app.data_quality import deduplicate_evidence
from app.evidence_contract import build_evidence_map
from app.semantic_rag import run_semantic_planner
from app.text_norm import normalize_arabic


SCHOLARSHIP_QUESTION = (
    "انا طالب امتياز وابن شهيد بدرس في كلية الهندسة لذا سؤالي "
    "شو المنح الي بحصل عليها؟"
)


def _fresh_turn(user: str) -> dict:
    return {
        "user": user,
        "assistant": "إجابة سابقة لا يجوز اعتمادها كدليل",
        "at": time.time(),
    }


def test_local_relative_pronoun_does_not_open_unrelated_history():
    history = [
        _fresh_turn(
            "انا امتياز ومحول من جامعة ثانية ايش بطلع الي وايش بطلع علي"
        )
    ]

    frame, plan = build_query_plan(SCHOLARSHIP_QUESTION, history)

    assert query_rewrite.has_same_turn_reference_anchor(SCHOLARSHIP_QUESTION)
    assert not query_rewrite.needs_history_context(SCHOLARSHIP_QUESTION)
    assert frame.context_mode == CONTEXT_INDEPENDENT
    assert plan.context_mode == CONTEXT_INDEPENDENT
    assert normalize_arabic(SCHOLARSHIP_QUESTION.rstrip("؟")) in normalize_arabic(
        plan.standalone_query
    )
    assert all("محول من جامعة" not in claim.retrieval_query for claim in plan.claims)
    assert [claim.canonical_field for claim in plan.claims] == ["scholarships"]


def test_genuinely_elliptical_pronoun_still_uses_fresh_history():
    frame, plan = build_query_plan(
        "شو شروطها؟",
        [_fresh_turn("احكي لي عن منحة الامتياز")],
    )

    assert frame.context_mode == CONTEXT_FOLLOWUP
    assert plan.context_mode == CONTEXT_FOLLOWUP
    assert normalize_arabic("منحة الامتياز") in normalize_arabic(
        plan.standalone_query
    )


def test_scholarship_context_is_never_a_hard_entity_filter():
    _frame, plan = build_query_plan(SCHOLARSHIP_QUESTION, [])
    claim = plan.claims[0]
    # Guard against a future parser/planner reintroducing the faculty or the
    # combined eligibility narrative as an exclusionary metadata identity.
    claim.entity = "كلية الهندسة طالب امتياز ابن شهيد"

    metadata_filter = IUGChatbot._metadata_filter_for_claim(plan, claim)

    assert metadata_filter["entity"] is None
    assert metadata_filter["record_types"] == [
        "scholarship", "scholarship_policy"
    ]


def test_semantic_planner_cannot_invent_entity_or_replace_standalone_query():
    history = [
        _fresh_turn(
            "انا امتياز ومحول من جامعة ثانية ايش بطلع الي وايش بطلع علي"
        )
    ]
    frame, plan = build_query_plan(SCHOLARSHIP_QUESTION, history)
    deterministic_query = plan.standalone_query
    semantic_json = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "direct_answer_safety": "not_eligible",
        "confidence": 0.99,
        "confidence_by_dimension": {
            "scope": 0.99,
            "context": 0.99,
            "domain": 0.99,
            "entity": 0.99,
            "request": 0.99,
        },
        "context_mode": "followup",
        "operation": "eligibility",
        "domains": ["scholarships"],
        "requested_fields": ["scholarships"],
        "entities": {"faculty": "كلية ابن شهيد بطلعلي"},
        "standalone_query": "سؤال محول قديم — كلية ابن شهيد بطلعلي",
        "preferred_collections": [],
        "preferred_record_types": [],
        "metadata_filters": {"faculty": "كلية ابن شهيد بطلعلي"},
        "needs_clarification": False,
        "claims": [{
            "surface_text": SCHOLARSHIP_QUESTION,
            "canonical_field": "scholarships",
            "entity": "كلية ابن شهيد بطلعلي",
            "answer_type": "eligibility_or_list",
            "confidence": 0.99,
            "refined_query": "منح كلية ابن شهيد بطلعلي",
        }],
        "unresolved_clauses": [],
        "concept_resolutions": [],
        "clarification_question": None,
    }

    semantic = run_semantic_planner(
        question=SCHOLARSHIP_QUESTION,
        deterministic_plan=plan.as_metadata(),
        recent_user_turns=[item["user"] for item in history],
        conversation_frame=frame.as_metadata(),
        recent_dialogue=[],
        source_catalog=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            semantic_json, ensure_ascii=False
        ),
    )

    assert semantic["context_mode"] == CONTEXT_INDEPENDENT
    assert "faculty" not in semantic["entities"]
    assert semantic["claims"][0]["entity"] is None
    assert semantic["standalone_query"] == deterministic_query
    assert IUGChatbot._apply_semantic_plan(plan, frame, semantic)
    assert plan.context_mode == CONTEXT_INDEPENDENT
    assert plan.standalone_query == deterministic_query
    assert plan.claims[0].entity is None

    # Even a correctly grounded faculty name is applicant context in this
    # intent; semantic understanding must not turn it into grant identity.
    semantic_json["entities"]["faculty"] = "كلية الهندسة"
    semantic_json["metadata_filters"]["faculty"] = "كلية الهندسة"
    semantic_json["claims"][0]["entity"] = "كلية الهندسة"
    semantic_json["claims"][0]["refined_query"] = "منح كلية الهندسة"
    contextual_semantic = run_semantic_planner(
        question=SCHOLARSHIP_QUESTION,
        deterministic_plan=plan.as_metadata(),
        recent_user_turns=[item["user"] for item in history],
        conversation_frame=frame.as_metadata(),
        recent_dialogue=[],
        source_catalog=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            semantic_json, ensure_ascii=False
        ),
    )

    assert "faculty" not in contextual_semantic["entities"]
    assert contextual_semantic["context_only_entities"] == {
        "faculty": "كلية الهندسة"
    }
    assert "faculty" not in contextual_semantic["metadata_filters"]
    assert contextual_semantic["claims"][0]["entity"] is None
    assert contextual_semantic["claims"][0]["refined_query"] == SCHOLARSHIP_QUESTION


def test_online_answer_path_is_single_pass_and_findings_are_advisory():
    bot = IUGChatbot.__new__(IUGChatbot)
    calls = []
    bot._build_user_message = lambda *_args, **_kwargs: (
        "رسالة المستخدم", None, []
    )
    bot._anchor_active_constraints = lambda message, _prepared: message

    def complete(_system, _user, *, max_tokens=None, component=None):
        calls.append((component, max_tokens))
        # This intentionally contains an unsupported exact URL.  It must be
        # observed, not used to trigger repair, rescue, or an exception.
        return "راجع https://invented.invalid/path"

    bot._complete_llm = complete
    prepared = {
        "system": "تعليمات",
        "chunks": ["منحة الامتياز موثقة هنا"],
        "validation_chunks": ["منحة الامتياز موثقة هنا"],
        "excluded": [],
        "retrieval_metadata": {
            "conversation_question": SCHOLARSHIP_QUESTION,
            "query_plan": {
                "context_mode": CONTEXT_INDEPENDENT,
                "requires_clarification": False,
            },
            "evidence_map": {
                "resolved_fields": ["scholarships"],
                "missing_fields": [],
                "coverage_complete": True,
                "entity_terms": [],
                "unresolved_clauses": [],
            },
            "semantic_planner_call_count": 1,
            "live_policy": "indexed",
        },
    }

    answer, _vector, metadata = bot._generate_validated_answer(
        prepared,
        SCHOLARSHIP_QUESTION,
        "session-test",
    )

    assert answer == "راجع https://invented.invalid/path"
    assert calls == [("answer_generation", None)]
    assert metadata["llm_generation_count"] == 1
    assert metadata["semantic_verifier_call_count"] == 0
    assert metadata["answer_check_retry"] is False
    assert metadata["answer_integrity_advisory_only"] is True
    assert metadata["answer_integrity_findings"]


def test_unresolved_conflict_detection_is_offline_only_but_dedup_stays_online():
    chunks = [
        "program_name: هندسة الحاسوب\ncredit_hour_fee: 40",
        "program_name: هندسة الحاسوب\ncredit_hour_fee: 45",
    ]
    offline = deduplicate_evidence(chunks)
    online = deduplicate_evidence(
        chunks,
        report_unresolved_conflicts=False,
    )

    assert offline.conflicts
    assert online.conflicts == []
    assert online.chunks == chunks
    assert online.duplicate_count == 0


def test_evidence_map_declares_itself_advisory():
    frame, plan = build_query_plan(SCHOLARSHIP_QUESTION, [])
    evidence_map = build_evidence_map(
        plan,
        frame,
        ["منحة الامتياز: خصم موثق"],
    )
    metadata = evidence_map.as_metadata()

    assert metadata["map_version"] == 1
    assert metadata["advisory_only"] is True
    assert metadata["coverage_complete"] == metadata["sufficient"]
    assert "ليست بوابة رفض" in evidence_map.prompt_block()
