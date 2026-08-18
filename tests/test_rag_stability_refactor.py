import json
import time
from types import SimpleNamespace

import pytest

from app import name_vocabulary, query_rewrite
from app.chatbot import IUGChatbot
from app.rag_preparation import _merge_admission_evidence
from app.conversation_frame import (
    ClaimRequirement,
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    ConversationFrame,
    QueryPlan,
    build_query_plan,
)
from app.data_quality import deduplicate_evidence
from app.evidence_contract import (
    INCOMPLETE_EVIDENCE,
    RELATIONSHIP_UNRESOLVED,
    RETRIEVAL_MISS,
    SUPPORTED,
    TRUE_NOT_FOUND,
    build_evidence_map,
)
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


def test_link_semantics_do_not_become_exclusionary_metadata_filters():
    claim = SimpleNamespace(
        canonical_field="link",
        entity="اللغة العربية",
        scope={"degree_level": "bachelor"},
    )
    plan = SimpleNamespace(entities={"degree_level": "bachelor"})

    metadata_filter = IUGChatbot._metadata_filter_for_claim(plan, claim)

    # The semantic relationship remains available to the query/evidence
    # layers; only the pre-ranking hard filters are relaxed.
    assert claim.entity == "اللغة العربية"
    assert claim.scope == {"degree_level": "bachelor"}
    assert metadata_filter["entity"] is None
    assert metadata_filter["degree_level"] is None
    assert metadata_filter["record_types"] == []

    requirements_claim = SimpleNamespace(
        canonical_field="requirements",
        entity="اللغة العربية",
        scope={"degree_level": "bachelor"},
    )
    requirements_filter = IUGChatbot._metadata_filter_for_claim(
        plan, requirements_claim
    )
    assert requirements_filter["entity"] == normalize_arabic(
        "اللغة العربية"
    )
    assert requirements_filter["degree_level"] == "bachelor"
    assert requirements_filter["strict_entity"] is True


def test_compound_admission_merge_keeps_all_semantic_claim_evidence():
    exact_set = (
        "[مجموعة قبول مهيكلة كاملة|eligible_programs]\n"
        "عدد البرامج الفريدة: 2"
    )
    link_evidence = (
        "تعبئة طلب الالتحاق للطالب الجديد\n"
        "https://eportal.iugaza.edu.ps/ords/f?p=142:LOGIN"
    )
    requirements_evidence = "الوثائق المطلوبة: شهادة الثانوية وصورة الهوية"

    merged = _merge_admission_evidence(
        [exact_set, link_evidence, requirements_evidence],
        "structured admission digest",
        ["competitive textual support"],
        ["fee evidence"],
        [],
        preserve_claim_evidence=True,
    )

    assert merged[0] == exact_set
    assert merged[1] == "structured admission digest"
    assert link_evidence in merged
    assert requirements_evidence in merged
    assert merged.count(exact_set) == 1


def test_semantic_planner_cannot_invent_entity_or_poison_semantic_query():
    history = [
        _fresh_turn(
            "انا امتياز ومحول من جامعة ثانية ايش بطلع الي وايش بطلع علي"
        )
    ]
    frame, plan = build_query_plan(SCHOLARSHIP_QUESTION, history)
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
    assert semantic["standalone_query"] == SCHOLARSHIP_QUESTION
    assert IUGChatbot._apply_semantic_plan(plan, frame, semantic)
    assert plan.context_mode == CONTEXT_INDEPENDENT
    assert normalize_arabic(
        SCHOLARSHIP_QUESTION.rstrip("؟")
    ) in normalize_arabic(plan.standalone_query)
    assert "سؤال محول قديم" not in plan.standalone_query
    assert "كلية ابن شهيد بطلعلي" not in plan.standalone_query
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
    assert contextual_semantic["standalone_query"] == SCHOLARSHIP_QUESTION


def test_semantic_compare_decision_owns_context_fields_and_retrieval_queries():
    question = "ليش أسجل في الجامعة الإسلامية وما أسجل في جامعة ثانية؟"
    frame, plan = build_query_plan(question, [])
    deterministic = plan.as_metadata()
    deterministic.update({
        "context_mode": "correction",
        "standalone_query": "خطوات التسجيل في الجامعة الإسلامية",
        "claims": [{
            "canonical_field": "procedures",
            "retrieval_query": "خطوات التسجيل في الجامعة الإسلامية",
        }],
    })
    semantic_json = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "direct_answer_safety": "not_eligible",
        "confidence": 0.98,
        "confidence_by_dimension": {
            "scope": 0.99,
            "context": 0.96,
            "domain": 0.97,
            "entity": 0.94,
            "request": 0.98,
        },
        "context_mode": "independent",
        "operation": "compare",
        "program_granularity": "unspecified",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "context_only_entities": {},
        "comparison_entities": ["الجامعة الإسلامية", "جامعة ثانية"],
        "standalone_query": "مقارنة مزايا الجامعة الإسلامية بجامعة ثانية",
        "preferred_collections": [],
        "preferred_record_types": [],
        "metadata_filters": {},
        "needs_clarification": False,
        "claims": [
            {
                "surface_text": "مزايا الجامعة الإسلامية",
                "canonical_field": "general",
                "entity": "الجامعة الإسلامية",
                "answer_type": "comparison",
                "confidence": 0.98,
                "refined_query": "مزايا الجامعة الإسلامية",
            },
            {
                "surface_text": "المقارنة بجامعة ثانية",
                "canonical_field": "general",
                "entity": "جامعة ثانية",
                "answer_type": "comparison",
                "confidence": 0.96,
                "refined_query": "معايير مقارنة الجامعة الإسلامية بجامعة ثانية",
            },
        ],
        "unresolved_clauses": [],
        "concept_resolutions": [],
        "clarification_question": None,
    }

    semantic = run_semantic_planner(
        question=question,
        deterministic_plan=deterministic,
        recent_user_turns=[],
        conversation_frame=frame.as_metadata(),
        recent_dialogue=[],
        source_catalog=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            semantic_json, ensure_ascii=False
        ),
    )

    assert semantic["context_mode"] == CONTEXT_INDEPENDENT
    assert semantic["operation"] == "compare"
    assert semantic["requested_fields"] == ["general"]
    assert semantic["standalone_query"] == semantic_json["standalone_query"]
    assert [claim["canonical_field"] for claim in semantic["claims"]] == [
        "general", "general"
    ]
    assert [claim["refined_query"] for claim in semantic["claims"]] == [
        "مزايا الجامعة الإسلامية",
        "معايير مقارنة الجامعة الإسلامية بجامعة ثانية",
    ]


def test_semantic_pipe_enum_claim_expands_valid_requested_fields():
    question = (
        "ايش بلزمني عشان اسجل هندسة معمارية من معدل وسعر وشروط "
        "ورابط التسجيل؟"
    )
    frame, plan = build_query_plan(question, [])
    semantic_json = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "direct_answer_safety": "not_eligible",
        "confidence": 0.94,
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["admissions", "fees", "procedures", "programs"],
        "requested_fields": [
            "admission_cutoff", "fee", "requirements", "link",
        ],
        "entities": {
            "program": "هندسة معمارية",
            "degree_level": "bachelor",
        },
        "standalone_query": question,
        "preferred_collections": [],
        "preferred_record_types": [],
        "metadata_filters": {},
        "needs_clarification": False,
        "claims": [{
            "surface_text": question,
            "canonical_field": "admission_cutoff|fee|requirements|link",
            "entity": "هندسة معمارية",
            "answer_type": "lookup",
            "confidence": 0.9,
            "refined_query": question,
        }],
        "unresolved_clauses": [],
        "concept_resolutions": [],
    }

    semantic = run_semantic_planner(
        question=question,
        deterministic_plan=plan.as_metadata(),
        conversation_frame=frame.as_metadata(),
        recent_user_turns=[],
        recent_dialogue=[],
        source_catalog=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            semantic_json, ensure_ascii=False
        ),
    )

    assert [claim["canonical_field"] for claim in semantic["claims"]] == [
        "admission_cutoff", "fee", "requirements", "link",
    ]
    assert all(
        claim["entity"] == "هندسة معمارية"
        for claim in semantic["claims"]
    )


def test_semantic_prompt_keeps_deterministic_plan_out_of_meaning_authority():
    captured = {}
    semantic_json = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "direct_answer_safety": "not_eligible",
        "confidence": 0.98,
        "context_mode": "independent",
        "operation": "compare",
        "program_granularity": "unspecified",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "comparison_entities": ["الخيار الأول", "الخيار الثاني"],
        "standalone_query": "مقارنة الخيار الأول بالخيار الثاني",
        "preferred_collections": [],
        "preferred_record_types": [],
        "metadata_filters": {},
        "needs_clarification": False,
        "claims": [
            {
                "surface_text": "الخيار الأول",
                "canonical_field": "general",
                "entity": "الخيار الأول",
                "answer_type": "comparison",
                "confidence": 0.98,
                "refined_query": "مزايا الخيار الأول",
            },
            {
                "surface_text": "الخيار الثاني",
                "canonical_field": "general",
                "entity": "الخيار الثاني",
                "answer_type": "comparison",
                "confidence": 0.98,
                "refined_query": "مزايا الخيار الثاني",
            },
        ],
        "unresolved_clauses": [],
        "concept_resolutions": [],
        "clarification_question": None,
    }

    def completion(system, _payload, **_kwargs):
        captured["system"] = system
        return json.dumps(semantic_json, ensure_ascii=False)

    run_semantic_planner(
        question="لماذا أختار الخيار الأول بدل الخيار الثاني؟",
        deterministic_plan={
            "context_mode": "independent",
            "standalone_query": "خطوات تنفيذ الخيار الأول",
            "claims": [{"canonical_field": "procedures"}],
        },
        recent_user_turns=[],
        completion=completion,
    )

    prompt = captured["system"]
    assert "كمدخل مساعد للحقائق الصريحة والحالة فقط" in prompt
    assert "لا كسلطة على معنى" in prompt
    assert "اختر\nprocedure فقط عندما يطلب السائل كيفية التنفيذ" in prompt
    assert "اختلاف الرسم وحده يبدّل intent أو operation" in prompt
    assert "لا تحذف ادعاءً موجوداً في الخطة الحتمية" not in prompt


def test_semantic_followup_beats_lexical_correction_without_replacement_fact():
    question = "وماذا عن شروطه؟"
    semantic_json = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "direct_answer_safety": "not_eligible",
        "confidence": 0.97,
        "context_mode": "followup",
        "operation": "lookup",
        "domains": ["admissions"],
        "requested_fields": ["requirements"],
        "entities": {"program": "برنامج ألف"},
        "comparison_entities": [],
        "standalone_query": "شروط برنامج ألف",
        "preferred_collections": [],
        "preferred_record_types": [],
        "metadata_filters": {},
        "needs_clarification": False,
        "claims": [{
            "surface_text": question,
            "canonical_field": "requirements",
            "entity": "برنامج ألف",
            "answer_type": "text",
            "confidence": 0.97,
            "refined_query": "شروط برنامج ألف",
        }],
        "unresolved_clauses": [],
        "concept_resolutions": [],
        "clarification_question": None,
    }
    dialogue = [{
        "role": "user",
        "text": "عرفني على برنامج ألف",
        "planning_summary": {
            "entity_candidates": ["برنامج ألف"],
            "claims": [{
                "canonical_field": "general", "entity": "برنامج ألف"
            }],
            "domains": ["programs"],
        },
    }]

    semantic = run_semantic_planner(
        question=question,
        deterministic_plan={
            "context_mode": "correction",
            "standalone_query": "legacy correction query",
            "claims": [{"canonical_field": "requirements"}],
            "unresolved_clauses": [],
            "requires_clarification": False,
        },
        recent_user_turns=["عرفني على برنامج ألف"],
        recent_dialogue=dialogue,
        source_catalog=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            semantic_json, ensure_ascii=False
        ),
    )

    assert semantic["context_mode"] == CONTEXT_FOLLOWUP
    assert semantic["standalone_query"] == "شروط برنامج ألف"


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


def _typed_fee_plan(entity: str, role: str) -> tuple[ConversationFrame, QueryPlan]:
    claim = ClaimRequirement(
        claim_id="claim_fee",
        surface_text="كم سعر الساعة؟",
        canonical_field="fee",
        entity=entity,
        scope={
            "degree_level": "bachelor",
            "branch": None,
            "rate": None,
            "transfer_scope": None,
        },
        answer_type="money",
        time_state="indexed",
        retrieval_query=f"سعر الساعة في {entity}",
    )
    frame = ConversationFrame(
        context_mode=CONTEXT_INDEPENDENT,
        intent="fees",
        active_topic=entity,
        reference=entity,
        requested_fields=["fee"],
        domains=["fees"],
        degree_level="bachelor",
        followup=False,
    )
    plan = QueryPlan(
        original_question="كم سعر الساعة؟",
        standalone_query=f"سعر الساعة في {entity}",
        context_mode=CONTEXT_INDEPENDENT,
        intent="fees",
        domains=["fees"],
        entities={role: entity, "degree_level": "bachelor"},
        expected_answer_type="money",
        is_followup=False,
        is_ambiguous=False,
        is_compound=False,
        is_list_question=False,
        route="fast_rag",
        needs_reranking=False,
        needs_query_expansion=False,
        claims=[claim],
    )
    return frame, plan


def test_typed_program_evidence_does_not_bind_faculty_sibling_fee():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية التمريض"},
            "data": {"faculty_name": "كلية التمريض"},
        },
        {
            "scope": {
                "faculty": "كلية التمريض",
                "program": "التمريض (عام)",
            },
            "data": {"program_name": "التمريض (عام)"},
            "retrieval": {"aliases": ["التمريض"]},
        },
        {
            "scope": {
                "faculty": "كلية التمريض",
                "program": "القبالة (طالبات فقط)",
            },
            "data": {"program_name": "القبالة (طالبات فقط)"},
        },
    ]))
    try:
        frame, plan = _typed_fee_plan("التمريض", "program")
        midwifery = (
            "doc[0].program_name: القبالة (طالبات فقط)\n"
            "doc[0].faculty_name: كلية التمريض\n"
            "doc[0].credit_hour_fee: 20\n"
            "doc[0].currency: JOD"
        )
        nursing = (
            "doc[0].program_name: التمريض (عام)\n"
            "doc[0].faculty_name: كلية التمريض\n"
            "doc[0].credit_hour_fee: 22\n"
            "doc[0].currency: JOD"
        )

        wrong = build_evidence_map(plan, frame, [midwifery])
        right = build_evidence_map(plan, frame, [nursing])

        assert wrong.claim_coverage["claim_fee"]["resolved"] is False
        assert right.claim_coverage["claim_fee"]["resolved"] is True
        assert right.resolved_fields == ["fee"]
    finally:
        name_vocabulary.install(previous)


def test_program_fee_can_bind_canonical_parent_faculty_record():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {
            "faculty": "كلية الهندسة",
            "program": "هندسة الحاسوب",
        },
        "data": {
            "faculty_name": "كلية الهندسة",
            "program_name": "هندسة الحاسوب",
        },
    }]))
    try:
        frame, plan = _typed_fee_plan("هندسة الحاسوب", "program")
        faculty_fee = (
            "doc[0].faculty_name: كلية الهندسة\n"
            "doc[0].credit_hour_fee: 28\n"
            "doc[0].currency: JOD"
        )

        evidence_map = build_evidence_map(plan, frame, [faculty_fee])
        coverage = evidence_map.claim_coverage["claim_fee"]

        assert coverage["resolved"] is True
        assert coverage["resolution_relation"] == "program_parent_faculty"
        assert coverage["matched_parent_entity"] == "كلية الهندسة"
        assert evidence_map.evidence_state == SUPPORTED
    finally:
        name_vocabulary.install(previous)


def test_parent_relation_never_turns_a_sibling_program_fee_into_support():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "هندسة الحاسوب",
            },
        },
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "الهندسة المعمارية",
            },
        },
    ]))
    try:
        frame, plan = _typed_fee_plan("هندسة الحاسوب", "program")
        sibling_fee = (
            "doc[0].program_name: الهندسة المعمارية\n"
            "doc[0].faculty_name: كلية الهندسة\n"
            "doc[0].credit_hour_fee: 30\n"
            "doc[0].currency: JOD"
        )

        evidence_map = build_evidence_map(plan, frame, [sibling_fee])

        assert evidence_map.claim_coverage["claim_fee"]["resolved"] is False
        assert evidence_map.evidence_state == RELATIONSHIP_UNRESOLVED
    finally:
        name_vocabulary.install(previous)


def test_missing_evidence_is_not_a_verified_not_found_fact():
    frame, plan = _typed_fee_plan("برنامج غير موثق", "program")

    retrieval_miss = build_evidence_map(plan, frame, [])
    verified_absence = build_evidence_map(
        plan, frame, [], evidence_state_hint=TRUE_NOT_FOUND
    )

    assert retrieval_miss.evidence_state == RETRIEVAL_MISS
    assert verified_absence.evidence_state == TRUE_NOT_FOUND


def test_partial_field_evidence_is_classified_as_incomplete_not_absent():
    frame, plan = _typed_fee_plan("هندسة الحاسوب", "program")

    evidence_map = build_evidence_map(
        plan, frame, ["رسوم برنامج هندسة الحاسوب تخضع للخطة المنشورة."]
    )

    assert evidence_map.evidence_state == INCOMPLETE_EVIDENCE
    assert "لا يكفي لنفي" in evidence_map.prompt_block()


@pytest.mark.parametrize(
    ("question", "evidence", "expected"),
    [
        (
            "قصدي سعر الساعة في تخصص التمريض",
            "برنامج التمريض (عام): رسوم الساعة 22 دينارًا أردنيًا.",
            "22",
        ),
        (
            "كم سعر الساعة في كلية تكنولوجيا المعلومات؟",
            "كلية تكنولوجيا المعلومات: رسوم الساعة 25 دينارًا أردنيًا.",
            "25",
        ),
        (
            "كم رسوم كلية الطب؟",
            "برنامج الطب البشري في كلية الطب: رسوم الساعة 100 دينار أردني.",
            "100",
        ),
    ],
)
def test_fee_evidence_reaches_single_answer_llm_call_when_map_is_unresolved(
    question, evidence, expected
):
    from types import SimpleNamespace

    from app.semantic_runtime_contract import install_semantic_runtime_contract

    class PipelineBot:
        _generate_validated_answer = IUGChatbot._generate_validated_answer

        def __init__(self):
            self.calls = []

        def _build_user_message(self, *_args, **_kwargs):
            return question, None, []

        def _anchor_active_constraints(self, message, _prepared):
            return message

        def _complete_llm(
            self, system, user_message, *, max_tokens=None, component=None
        ):
            self.calls.append(component)
            assert evidence in system
            assert user_message == question
            return f"رسوم الساعة هي {expected} دينارًا أردنيًا."

    module = SimpleNamespace(IUGChatbot=PipelineBot)
    install_semantic_runtime_contract(module)
    bot = module.IUGChatbot()
    prepared = {
        "system": "اعتمد الدليل التالي فقط:\n" + evidence,
        "chunks": [evidence],
        "validation_chunks": [evidence],
        "excluded": [],
        "retrieval_metadata": {
            "conversation_question": question,
            "query_plan": {
                "context_mode": CONTEXT_INDEPENDENT,
                "requires_clarification": False,
                "claims": [{"canonical_field": "fee"}],
                "expected_answer_type": "money",
            },
            "evidence_map": {
                "coverage_complete": False,
                "sufficient": False,
                "resolved_fields": [],
                "missing_fields": ["fee"],
                "entity_terms": [],
                "unresolved_clauses": [],
            },
            "semantic_planner_call_count": 1,
            "live_policy": "indexed",
        },
    }

    answer, _vector, metadata = bot._generate_validated_answer(
        prepared, question, "guest-test"
    )

    assert expected in answer
    assert bot.calls == ["answer_generation"]
    assert metadata["final_answer_origin"] == "llm"
    assert metadata["llm_generation_count"] == 1
    assert prepared["retrieval_metadata"]["evidence_gate_mode"] == "advisory"
    assert prepared["retrieval_metadata"]["answer_generation_allowed"] is True


def test_typed_faculty_and_program_fee_evidence_cover_it_and_medicine():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية تكنولوجيا المعلومات"},
            "data": {"faculty_name": "كلية تكنولوجيا المعلومات"},
        },
        {
            "scope": {
                "faculty": "كلية تكنولوجيا المعلومات",
                "program": "تكنولوجيا المعلومات",
            },
            "data": {"program_name": "تكنولوجيا المعلومات"},
        },
        {
            "scope": {
                "faculty": "كلية الطب",
                "program": "الطب البشري",
            },
            "data": {"program_name": "الطب البشري"},
        },
    ]))
    try:
        it_frame, it_plan = _typed_fee_plan(
            "كلية تكنولوجيا المعلومات", "faculty"
        )
        medicine_frame, medicine_plan = _typed_fee_plan(
            "الطب البشري", "program"
        )
        it_evidence = (
            "doc[0].program_name: تكنولوجيا المعلومات\n"
            "doc[0].faculty_name: كلية تكنولوجيا المعلومات\n"
            "doc[0].credit_hour_fee: 25\n"
            "doc[0].currency: JOD"
        )
        medicine_evidence = (
            "doc[0].program_name: الطب البشري\n"
            "doc[0].faculty_name: كلية الطب\n"
            "doc[0].credit_hour_fee: 100\n"
            "doc[0].currency: JOD"
        )

        it_map = build_evidence_map(it_plan, it_frame, [it_evidence])
        medicine_map = build_evidence_map(
            medicine_plan, medicine_frame, [medicine_evidence]
        )

        assert it_map.claim_coverage["claim_fee"]["resolved"] is True
        assert medicine_map.claim_coverage["claim_fee"]["resolved"] is True
    finally:
        name_vocabulary.install(previous)
