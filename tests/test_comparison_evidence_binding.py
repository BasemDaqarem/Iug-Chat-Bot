from app.conversation_frame import ClaimRequirement, ConversationFrame, QueryPlan
from app.evidence_contract import SUPPORTED, build_evidence_map


def _comparison_plan():
    entities = ["التمريض", "الطب البشري"]
    claims = [
        ClaimRequirement(
            claim_id=f"comparison_{index}",
            surface_text=f"الفرق في {entity}",
            canonical_field="general",
            entity=entity,
            scope={},
            answer_type="comparison",
            time_state="indexed",
            retrieval_query=f"معلومات برنامج {entity}",
        )
        for index, entity in enumerate(entities)
    ]
    plan = QueryPlan(
        original_question="شو الفرق بين التمريض والطب البشري؟",
        standalone_query="مقارنة التمريض والطب البشري",
        context_mode="independent",
        intent="programs",
        domains=["programs"],
        entities={},
        expected_answer_type="comparison",
        is_followup=False,
        is_ambiguous=False,
        is_compound=True,
        is_list_question=False,
        route="advanced_rag",
        needs_reranking=True,
        needs_query_expansion=False,
        claims=claims,
    )
    frame = ConversationFrame(
        intent="programs",
        requested_fields=["general"],
        domains=["programs"],
    )
    return frame, plan


def test_comparison_requires_evidence_for_each_named_entity():
    frame, plan = _comparison_plan()
    evidence_map = build_evidence_map(
        plan,
        frame,
        ["برنامج التمريض يركز على الرعاية الصحية والمهارات السريرية."],
    )

    assert evidence_map.claim_coverage["comparison_0"]["resolved"] is True
    assert evidence_map.claim_coverage["comparison_1"]["resolved"] is False
    assert evidence_map.evidence_state != SUPPORTED


def test_comparison_is_supported_when_both_entities_have_evidence():
    frame, plan = _comparison_plan()
    evidence_map = build_evidence_map(
        plan,
        frame,
        [
            "برنامج التمريض يركز على الرعاية الصحية والمهارات السريرية.",
            "برنامج الطب البشري يركز على التشخيص والعلاج الطبي.",
        ],
    )

    assert all(
        coverage["resolved"]
        for coverage in evidence_map.claim_coverage.values()
    )
    assert evidence_map.evidence_state == SUPPORTED
