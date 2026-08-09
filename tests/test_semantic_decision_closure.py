import copy
import json

import pytest

from app import name_vocabulary
from app.conversation_frame import ClaimRequirement, ConversationFrame, QueryPlan
from app.evidence_contract import build_evidence_map
from app.semantic_plan_bridge import install_semantic_plan_bridge
from app.semantic_runtime_contract import (
    _propagate_clarification,
    install_semantic_runtime_contract,
)
from app.semantic_slot_contract import (
    install_semantic_slot_contract,
    reconcile_semantic_slots,
)


@pytest.fixture(autouse=True)
def _restore_name_vocabulary_after_test():
    previous = name_vocabulary.installed()
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _claim(
    field="procedures",
    *,
    entity=None,
    answer_type="ordered_steps",
    query="legacy registration procedures",
):
    return ClaimRequirement(
        claim_id="legacy_claim",
        surface_text="legacy",
        canonical_field=field,
        entity=entity,
        scope={
            "degree_level": None,
            "branch": None,
            "rate": None,
            "transfer_scope": None,
        },
        answer_type=answer_type,
        time_state="indexed",
        retrieval_query=query,
    )


def _plan(
    question,
    *,
    context_mode="independent",
    expected_answer_type="ordered_steps",
    standalone_query="legacy registration procedures",
    claims=None,
    entities=None,
):
    return QueryPlan(
        original_question=question,
        standalone_query=standalone_query,
        context_mode=context_mode,
        intent="procedures",
        domains=["procedures"],
        entities=dict(entities or {}),
        expected_answer_type=expected_answer_type,
        is_followup=context_mode != "independent",
        is_ambiguous=False,
        is_compound=False,
        is_list_question=False,
        route="advanced_rag",
        needs_reranking=False,
        needs_query_expansion=False,
        claims=list(claims or [_claim()]),
    )


def _run_pipeline(*, question, raw_model, effective, plan):
    def run_semantic_planner(*, completion, **_kwargs):
        completion("system", "payload", max_tokens=800)
        return copy.deepcopy(effective)

    class FakeBot:
        @staticmethod
        def _apply_semantic_plan(plan, frame, semantic, *, min_confidence=0.82):
            return True

    from types import SimpleNamespace

    module = SimpleNamespace(
        IUGChatbot=FakeBot,
        run_semantic_planner=run_semantic_planner,
    )
    install_semantic_plan_bridge(module)
    install_semantic_slot_contract(module)
    install_semantic_runtime_contract(module)

    semantic = module.run_semantic_planner(
        question=question,
        deterministic_plan=plan.as_metadata(),
        recent_dialogue=[],
        completion=lambda *_args, **_kwargs: json.dumps(
            raw_model, ensure_ascii=False
        ),
    )
    frame = ConversationFrame(
        context_mode=plan.context_mode,
        intent=plan.intent,
        active_topic=plan.entities.get("topic"),
        reference=None,
        requested_fields=[claim.canonical_field for claim in plan.claims],
        domains=list(plan.domains),
        followup=plan.is_followup,
    )
    applied = module.IUGChatbot._apply_semantic_plan(plan, frame, semantic)
    assert applied is True
    return semantic, plan, frame


@pytest.mark.parametrize(
    "question",
    [
        "ليش أسجل في الجامعة الإسلامية وما أسجل في جامعة ثانية؟",
        "ما الذي يميز الجامعة الإسلامية عن خيار جامعي آخر؟",
    ],
)
def test_high_confidence_compare_is_projected_as_one_closed_decision(question):
    raw = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "compare",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "comparison_entities": ["الجامعة الإسلامية", "جامعة أخرى"],
        "standalone_query": "مقارنة مزايا الجامعة الإسلامية بجامعة أخرى",
        "needs_clarification": False,
        "confidence": 0.97,
        "claims": [
            {
                "surface_text": question,
                "canonical_field": "general",
                "entity": "الجامعة الإسلامية",
                "answer_type": "comparison",
                "refined_query": "مزايا الجامعة الإسلامية",
                "confidence": 0.97,
            },
            {
                "surface_text": question,
                "canonical_field": "general",
                "entity": "جامعة أخرى",
                "answer_type": "comparison",
                "refined_query": "معايير مقارنة جامعة أخرى",
                "confidence": 0.96,
            },
        ],
        "unresolved_clauses": [],
    }
    effective = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "compare",
        "domains": ["procedures"],
        "requested_fields": ["procedures"],
        "entities": {},
        "comparison_entities": list(raw["comparison_entities"]),
        "standalone_query": "خطوات التسجيل في الجامعة الإسلامية",
        "needs_clarification": False,
        "claims": [
            {**item, "refined_query": "خطوات التسجيل في الجامعة الإسلامية"}
            for item in raw["claims"]
        ],
        "unresolved_clauses": [],
    }

    semantic, plan, frame = _run_pipeline(
        question=question,
        raw_model=raw,
        effective=effective,
        plan=_plan(question),
    )

    assert semantic["operation"] == "compare"
    assert semantic["requested_fields"] == ["general"]
    assert semantic["standalone_query"] != "خطوات التسجيل في الجامعة الإسلامية"
    assert plan.domains == ["general"]
    assert [claim.canonical_field for claim in plan.claims] == ["general", "general"]
    assert [claim.entity for claim in plan.claims] == raw["comparison_entities"]
    assert plan.expected_answer_type in {"comparison", "comparison_advice", "multipart"}
    assert plan.expected_answer_type != "ordered_steps"
    assert plan.is_list_question is False
    assert "خطوات التسجيل" not in plan.standalone_query
    assert frame.context_mode == "independent"
    assert any(
        item["field"] == "standalone_query"
        and item["source"] == "old_standalone_query"
        and item["allowed"] is False
        for item in semantic["semantic_overrides"]
    )


def test_high_confidence_followup_beats_legacy_correction_without_explicit_proof():
    question = "وماذا عن شروطه؟"
    raw = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": "lookup",
        "domains": ["admissions"],
        "requested_fields": ["requirements"],
        "entities": {"program": "Program Alpha"},
        "standalone_query": "requirements for Program Alpha",
        "needs_clarification": False,
        "confidence": 0.96,
        "claims": [{
            "surface_text": question,
            "canonical_field": "requirements",
            "entity": "Program Alpha",
            "answer_type": "text",
            "refined_query": "requirements for Program Alpha",
            "confidence": 0.96,
        }],
        "unresolved_clauses": [],
    }
    effective = {
        **raw,
        "status": "applied",
        "context_mode": "correction",
        "standalone_query": "legacy correction query",
        "semantic_contract": {
            "action": "model",
            "model_grounding_source": "history",
        },
    }
    plan = _plan(
        question,
        context_mode="correction",
        standalone_query="legacy correction query",
        claims=[_claim(
            "requirements",
            entity="Program Alpha",
            answer_type="text",
            query="legacy correction query",
        )],
        entities={"program": "Program Alpha"},
    )

    semantic, plan, frame = _run_pipeline(
        question=question, raw_model=raw, effective=effective, plan=plan
    )

    assert semantic["context_mode"] == "followup"
    assert plan.context_mode == "followup"
    assert plan.is_followup is True
    assert frame.context_mode == "followup"
    assert plan.standalone_query == "requirements for Program Alpha"
    blocked = [
        item for item in semantic["semantic_overrides"]
        if item["field"] == "context_mode"
    ]
    assert blocked[-1]["source"] == "legacy_deterministic_guess"
    assert blocked[-1]["allowed"] is False


def test_compound_projection_keeps_validated_program_on_every_claim():
    records = [{
        "scope": {"faculty": "كلية الآداب", "program": "اللغة العربية"},
        "data": {"program_name": "اللغة العربية"},
        "retrieval": {"aliases": ["عربي"]},
    }]
    name_vocabulary.install(name_vocabulary.build(records))
    question = "ماذا أحتاج لدراسة عربي من معدل ورسوم وشروط ورابط؟"
    fields = ["admission_cutoff", "fee", "requirements", "link"]
    raw_claims = [
        {
            "surface_text": question,
            "canonical_field": field,
            "entity": "عربي",
            "answer_type": "money" if field == "fee" else "text",
            "refined_query": f"{field} for Arabic Language program",
            "confidence": 0.97,
        }
        for field in fields
    ]
    raw = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["admissions", "fees", "contacts"],
        "requested_fields": fields,
        "entities": {"program": "عربي"},
        "standalone_query": "بيانات برنامج اللغة العربية المطلوبة للتسجيل",
        "needs_clarification": False,
        "confidence": 0.98,
        "claims": raw_claims,
        "unresolved_clauses": [],
    }
    effective = {
        **raw,
        "status": "applied",
        "entities": {"program": "اللغة العربية"},
        "metadata_filters": {"program": "اللغة العربية"},
        "claims": [
            {**item, "entity": "اللغة العربية", "refined_query": question}
            for item in raw_claims
        ],
        "standalone_query": question,
        "semantic_contract": {
            "action": "current_canonical",
            "subject_kind": "program",
        },
    }
    old_claims = [
        _claim(field, entity=None, answer_type="text", query=question)
        for field in fields
    ]

    semantic, plan, _frame = _run_pipeline(
        question=question,
        raw_model=raw,
        effective=effective,
        plan=_plan(
            question,
            expected_answer_type="multipart",
            standalone_query=question,
            claims=old_claims,
        ),
    )

    assert semantic["entities"] == {"program": "اللغة العربية"}
    assert [claim.canonical_field for claim in plan.claims] == fields
    assert all(claim.entity == "اللغة العربية" for claim in plan.claims)
    assert all("Arabic Language program" in claim.retrieval_query for claim in plan.claims)
    assert plan.expected_answer_type == "multipart"


def test_claim_existence_does_not_cancel_clarification_without_resolution_proof():
    claim = _claim("fee", entity="Program Alpha", answer_type="money")
    plan = _plan("ambiguous fee", claims=[claim], entities={"program": "Program Alpha"})
    plan.requires_clarification = False
    frame = ConversationFrame(reference="Program Alpha")
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "claims": [{"canonical_field": "fee", "entity": "Program Alpha"}],
        "unresolved_clauses": ["ambiguous fee"],
        "semantic_runtime_contract": {},
        "semantic_slot_contract": {},
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is True
    assert plan.is_ambiguous is True
    assert plan.claims == []
    assert semantic["semantic_runtime_contract"]["clarification_propagated"] is True


def test_explicit_resolution_proof_is_required_to_cancel_clarification():
    claim = _claim("fee", entity="Program Alpha", answer_type="money")
    plan = _plan("resolved fee", claims=[claim], entities={"program": "Program Alpha"})
    frame = ConversationFrame(reference="Program Alpha")
    proof = {
        "kind": "resolved_current_entity",
        "source": "corpus_validation",
    }
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "claims": [{"canonical_field": "fee", "entity": "Program Alpha"}],
        "unresolved_clauses": [],
        "semantic_runtime_contract": {},
        "semantic_slot_contract": {"clarification_resolution_proof": proof},
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.claims == [claim]
    assert plan.requires_clarification is False
    assert semantic["semantic_runtime_contract"]["clarification_not_propagated"] == {
        "reason": "explicit_resolution_proof",
        "proof": proof,
    }


def test_single_structured_fee_record_inherits_its_parent_identity_context():
    name_vocabulary.install(name_vocabulary.build([{
        "scope": {"faculty": "Faculty Alpha", "program": "Program Alpha (General)"},
        "data": {"program_name": "Program Alpha (General)"},
        "retrieval": {"aliases": ["Program Alpha"]},
    }]))
    claim = _claim(
        "fee",
        entity="Program Alpha (General)",
        answer_type="money",
        query="fee for Program Alpha",
    )
    plan = _plan(
        "fee for Program Alpha",
        expected_answer_type="money",
        standalone_query="fee for Program Alpha",
        claims=[claim],
        entities={"program": "Program Alpha (General)"},
    )
    frame = ConversationFrame(
        intent="fees",
        active_topic="Program Alpha (General)",
        reference="Program Alpha (General)",
        requested_fields=["fee"],
        domains=["fees"],
    )
    # This is the production shape: identity is already present in title/answer,
    # so kb_v2 de-duplicates data.program_name and retains only the exact fee
    # leaf in the structured block.
    evidence = (
        "[file: academic_programs]\n"
        "Program Alpha (General) — Faculty Alpha — Bachelor\n"
        "Program Alpha (General) belongs to Faculty Alpha. Hour fee: 22 JOD.\n"
        "structured data:\n"
        "data.credit_hour_fee: 22\n"
        "data.currency: JOD"
    )

    evidence_map = build_evidence_map(plan, frame, [evidence])

    assert evidence_map.claim_coverage["legacy_claim"]["resolved"] is True
    assert evidence_map.resolved_fields == ["fee"]


def test_structured_fee_with_different_local_identity_never_inherits_parent():
    claim = _claim(
        "fee",
        entity="Program Alpha",
        answer_type="money",
        query="fee for Program Alpha",
    )
    plan = _plan(
        "fee for Program Alpha",
        expected_answer_type="money",
        standalone_query="fee for Program Alpha",
        claims=[claim],
        entities={"program": "Program Alpha"},
    )
    frame = ConversationFrame(
        intent="fees",
        active_topic="Program Alpha",
        reference="Program Alpha",
        requested_fields=["fee"],
        domains=["fees"],
    )
    evidence = (
        "Program Alpha — requested parent context\n"
        "structured data:\n"
        "doc[0].program_name: Program Beta\n"
        "doc[0].credit_hour_fee: 20\n"
        "doc[0].currency: JOD"
    )

    evidence_map = build_evidence_map(plan, frame, [evidence])

    assert evidence_map.claim_coverage["legacy_claim"]["resolved"] is False
    assert evidence_map.resolved_fields == []


def test_explicit_scalar_values_have_current_turn_provenance():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "correction",
        "operation": "lookup",
        "domains": ["admissions"],
        "requested_fields": ["requirements"],
        "entities": {
            "rate": 75,
            "branch": "أدبي",
            "degree_level": "masters",
            "transfer_scope": "external",
        },
        "claims": [{
            "surface_text": "شروط التحويل",
            "canonical_field": "requirements",
            "entity": None,
            "answer_type": "text",
            "refined_query": "شروط التحويل",
            "confidence": 0.95,
        }],
        "needs_clarification": False,
    }

    result = reconcile_semantic_slots(
        semantic,
        question=(
            "معدلي 91 وفرعي علمي وبكالوريوس، "
            "ما شروط التحويل الداخلي؟"
        ),
    )

    provenance = result["semantic_slot_contract"]["scalar_provenance"]
    assert provenance == {
        "rate": {
            "value": 91.0,
            "source": "current_explicit",
            "source_turn": "current",
        },
        "branch": {
            "value": "علمي",
            "source": "current_explicit",
            "source_turn": "current",
        },
        "degree_level": {
            "value": "bachelor",
            "source": "current_explicit",
            "source_turn": "current",
        },
        "transfer_scope": {
            "value": "internal",
            "source": "current_explicit",
            "source_turn": "current",
        },
    }
    assert {
        item["source"] for item in result["semantic_overrides"]
        if item["applied"]
    } == {"current_explicit"}
