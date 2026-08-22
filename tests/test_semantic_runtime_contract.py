from types import SimpleNamespace

import pytest

from app.admissions import AdmissionFact
from app import config, semantic_rag
from app.chatbot import IUGChatbot
from app.rag_preparation import (
    _merge_admission_evidence,
    _verified_result_set_exhaustiveness_instruction,
)
from app.conversation_frame import build_query_plan
from app.semantic_runtime_contract import (
    _access_scope_value,
    _access_scope_fingerprint,
    _enrich_prepared_active_result_set,
    _evidence_advisory,
    _eligible_fact_rows,
    _filtered_eligible_program_set,
    _parse_filtered_set,
    _prepare_set_completeness,
    _propagate_clarification,
    _verified_set,
    install_semantic_runtime_contract,
    reconcile_runtime_semantics,
)


def _fact(faculty, program, rate, branches, *, year="2026/2027"):
    return AdmissionFact(
        faculty=faculty,
        program=program,
        degree="بكالوريوس",
        branches=tuple(branches),
        min_percentage=float(rate),
        source="academic_programs",
        path=f"{program}.min_high_school_percentage",
        effective_year=year,
        doc_index=0,
    )


def _admission_facts():
    return [
        _fact("كلية التمريض", "التمريض", 80, ["علمي", "أدبي"]),
        _fact("كلية الهندسة", "الهندسة المدنية", 85, ["علمي"]),
        _fact("كلية الطب", "الطب البشري", 95, ["علمي"]),
        _fact("كلية الآداب", "اللغة العربية", 65, ["أدبي"]),
    ]


def test_eligible_rows_are_complete_structured_filter_not_top_k():
    rows = _eligible_fact_rows(
        _admission_facts(),
        rate=91,
        branch="علمي",
        degree="bachelor",
        allowed_collections=None,
    )
    programs = [row["program"] for row in rows]
    assert "التمريض" in programs
    assert "الهندسة المدنية" in programs
    assert "الطب البشري" not in programs
    assert "اللغة العربية" not in programs
    assert len(programs) == 2


def test_literary_branch_excludes_medicine_even_above_cutoff():
    rows = _eligible_fact_rows(
        _admission_facts(),
        rate=100,
        branch="أدبي",
        degree="bachelor",
        allowed_collections=None,
    )

    programs = [row["program"] for row in rows]
    assert "الطب البشري" not in programs
    assert "الهندسة المدنية" not in programs
    assert "التمريض" in programs
    assert "اللغة العربية" in programs


def test_eligibility_uses_latest_policy_before_branch_filtering():
    facts = [
        _fact(
            "كلية الأعمال", "إدارة الأعمال", 70, ["أدبي"],
            year="2025/2026",
        ),
        _fact(
            "كلية الأعمال", "إدارة الأعمال", 70, ["علمي"],
            year="2026/2027",
        ),
    ]

    rows = _eligible_fact_rows(
        facts,
        rate=91,
        branch="أدبي",
        degree="bachelor",
        allowed_collections=None,
    )

    assert rows == []


def test_filtered_eligible_program_set_contains_exact_count_and_rows():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    claim = SimpleNamespace(canonical_field="programs")
    plan = SimpleNamespace(
        claims=[claim],
        entities={
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
    )

    chunk = _filtered_eligible_program_set(bot, plan, None)

    assert chunk is not None
    assert chunk.startswith("[مجموعة أهلية مهيكلة|eligible_programs]")
    assert "عدد البرامج الفريدة: 2" in chunk
    assert "التمريض" in chunk
    assert "الهندسة المدنية" in chunk
    assert "الطب البشري" not in chunk
    assert "اللغة العربية" not in chunk


def test_cutoff_claim_with_program_list_semantics_uses_exact_enumeration():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="admission_cutoff")],
        domains=["admissions", "programs"],
        is_list_question=True,
        entities={
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
        referenced_result_set={},
    )

    chunk = _filtered_eligible_program_set(bot, plan, None)

    assert chunk is not None
    assert _parse_filtered_set([chunk])["count"] == 2


def test_named_cutoff_lookup_does_not_become_program_enumeration():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="admission_cutoff")],
        domains=["admissions", "programs"],
        is_list_question=False,
        entities={"rate": 91.0, "program": "الهندسة المدنية"},
        referenced_result_set={},
    )

    assert _filtered_eligible_program_set(bot, plan, None) is None


def test_filtered_set_exposes_verified_set_completeness():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )
    chunk = _filtered_eligible_program_set(bot, plan, None)
    parsed = _parse_filtered_set([chunk])
    assert parsed is not None
    assert parsed["count"] == 2

    prepared = {
        "chunks": ["rendered evidence may be truncated or translated"],
        "verified_result_set": plan.verified_result_set,
        "retrieval_metadata": {"query_plan": {}},
    }
    completeness = _prepare_set_completeness(prepared)
    assert completeness is not None
    assert completeness["required"] is True
    assert completeness["verified"] is True
    assert completeness["strategy"] == "shared_admission_constraint_evaluator"
    assert completeness["unique_count"] == 2
    assert completeness["kind"] == "eligible_programs"
    assert completeness["source"] == "shared_eligibility_evaluator"
    assert completeness["evaluator_version"]
    assert completeness["evaluated_program_count"] == 4
    assert completeness["indeterminate_program_count"] == 0


def test_verified_set_prefers_full_validation_evidence_over_truncated_prompt():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )
    full = _filtered_eligible_program_set(bot, plan, None)
    assert full is not None
    truncated = "\n".join(full.splitlines()[:-2])
    prepared = {
        "chunks": [truncated],
        "validation_chunks": [full],
        "retrieval_metadata": {"query_plan": {}},
    }

    exact = _verified_set(prepared)

    assert exact is not None
    assert exact["count"] == 2
    assert len(exact["members"]) == 2
    assert _prepare_set_completeness(prepared)["verified"] is True


def test_verified_eligibility_members_are_persisted_and_scope_safe_for_reuse():
    initial_bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    initial_plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )
    full = _filtered_eligible_program_set(initial_bot, initial_plan, None)
    prepared = {
        "chunks": ["corrupt/truncated Arabic rendering must not be state"],
        "verified_result_set": initial_plan.verified_result_set,
        "planning_summary": {
            "active_result_set": {
                "field": "programs",
                "filters": {
                    "rate": 91.0,
                    "branch": "علمي",
                    "degree_level": "bachelor",
                },
            },
        },
    }

    active = _enrich_prepared_active_result_set(
        prepared,
        index_version="index-v1",
        allowed_collections={"academic_programs"},
    )

    assert active is not None
    assert active["unique_count"] == 2
    assert active["completeness_verified"] is True
    assert active["source"] == "shared_eligibility_evaluator"
    assert active["evaluator_version"]
    assert [item["program"] for item in active["members"]] == [
        "التمريض", "الهندسة المدنية",
    ]
    assert active["access_scope_hash"] == _access_scope_fingerprint(
        {"academic_programs"}
    )

    followup_plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
        referenced_result_set=active,
    )
    reuse_bot = SimpleNamespace(
        index_version="index-v1",
        _uploaded=SimpleNamespace(_admissions=SimpleNamespace(facts=())),
    )
    reused = _filtered_eligible_program_set(
        reuse_bot, followup_plan, {"academic_programs"}
    )
    parsed = _parse_filtered_set([reused])
    assert parsed is not None
    assert parsed["count"] == 2
    assert parsed["strategy"] == (
        "shared_eligibility_evaluator_active_set_reuse"
    )
    assert [item["program"] for item in parsed["members"]] == [
        "التمريض", "الهندسة المدنية",
    ]
    assert _filtered_eligible_program_set(
        reuse_bot, followup_plan, {"private_admissions"}
    ) is None


def test_incomplete_structured_set_reuses_confirmed_members_without_claiming_complete():
    branch_only = AdmissionFact(
        faculty="كلية الهندسة",
        program="مسار هندسي",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=None,
        source="academic_programs",
        path="doc[0].allowed_high_school_branches",
    )
    initial_bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=(branch_only,))
        )
    )
    initial_plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
    )
    assert _filtered_eligible_program_set(initial_bot, initial_plan, None)
    prepared = {
        "chunks": ["rendering is not state"],
        "verified_result_set": initial_plan.verified_result_set,
        "planning_summary": {},
    }
    active = _enrich_prepared_active_result_set(
        prepared,
        index_version="index-v1",
        allowed_collections={"academic_programs"},
    )
    assert active is not None
    assert active["completeness_verified"] is False

    followup_plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
        referenced_result_set=active,
    )
    reuse_bot = SimpleNamespace(
        index_version="index-v1",
        _uploaded=SimpleNamespace(_admissions=SimpleNamespace(facts=())),
    )

    rendered = _filtered_eligible_program_set(
        reuse_bot, followup_plan, {"academic_programs"}
    )

    assert rendered is not None
    assert followup_plan.verified_result_set["source"] == (
        "validated_active_reference"
    )
    assert followup_plan.verified_result_set["completeness_verified"] is False
    assert "اكتمال المجموعة: غير مكتملة" in rendered


def test_verified_exhaustiveness_followup_instructs_answer_llm_not_to_relist():
    plan = SimpleNamespace(referenced_result_set={
        "field": "programs",
        "kind": "eligible_programs",
        "operation": "exhaustiveness",
    })
    exact = (
        "[مجموعة قبول مهيكلة كاملة|eligible_programs]\n"
        "اكتمال المجموعة: مكتملة ومتحقق منها؛ لا توجد نتائج مطابقة للقيود خارجها."
    )

    instruction = _verified_result_set_exhaustiveness_instruction(
        plan, [exact]
    )

    assert instruction is not None
    assert "لا توجد تخصصات أخرى مطابقة خارجها" in instruction
    assert "لا تعِد سرد القائمة" in instruction
    assert "لا تذكر حدود قبول تفصيلية" in instruction
    assert _verified_result_set_exhaustiveness_instruction(
        plan, ["مقطع سردي غير مكتمل"]
    ) is None


def test_exhaustiveness_instruction_uses_structured_state_not_rendered_arabic():
    plan = SimpleNamespace(
        referenced_result_set={
            "field": "programs",
            "kind": "eligible_programs",
            "operation": "exhaustiveness",
        },
        verified_result_set={
            "field": "programs",
            "kind": "eligible_programs",
            "members": [],
            "unique_count": 0,
            "completeness_verified": True,
        },
    )

    instruction = _verified_result_set_exhaustiveness_instruction(
        plan, ["not an eligibility rendering"]
    )

    assert instruction is not None
    assert "لا توجد تخصصات أخرى مطابقة خارجها" in instruction


def test_incomplete_structured_set_blocks_false_exhaustiveness_claim():
    plan = SimpleNamespace(
        referenced_result_set={
            "field": "programs",
            "kind": "eligible_programs",
            "operation": "exhaustiveness",
        },
        verified_result_set={
            "field": "programs",
            "kind": "eligible_programs",
            "members": [
                {"program": f"برنامج {number}"}
                for number in range(46)
            ],
            "unique_count": 46,
            "completeness_verified": False,
            "indeterminate_program_count": 4,
            "unevaluated_program_count": 2,
        },
    )

    instruction = _verified_result_set_exhaustiveness_instruction(
        plan, ["not an eligibility rendering"]
    )

    assert instruction is not None
    assert "لا يجوز الجزم بنعم أو لا" in instruction
    assert "46 تخصصًا مؤكّد الأهلية" in instruction
    assert "4 برنامجًا غير محسوم" in instruction
    assert "2 برنامجًا بلا قاعدة مهيكلة كافية" in instruction
    assert "لا تصف المجموعة بأنها كاملة" in instruction


def test_guest_conversation_namespace_is_part_of_turn_plan_cache_identity(
    monkeypatch,
):
    monkeypatch.setattr(semantic_rag, "_TURN_PLAN_CACHE", {})
    public = {"academic_programs"}
    scope_a = _access_scope_value(
        public,
        conversation_chain=True,
        session_id="guest-chain:aaaaaaaaaaaaaaaa",
    )
    scope_b = _access_scope_value(
        public,
        conversation_chain=True,
        session_id="guest-chain:bbbbbbbbbbbbbbbb",
    )
    key_a = semantic_rag.turn_plan_key("same previous", "same current", scope_a)
    key_b = semantic_rag.turn_plan_key("same previous", "same current", scope_b)

    assert key_a != key_b
    base_scope = _access_scope_value(public)
    assert scope_a.startswith(base_scope + "\x00conversation-chain:")
    assert scope_b.startswith(base_scope + "\x00conversation-chain:")
    semantic_rag.remember_turn_plan(
        key_a,
        {"active_result_set": {"unique_count": 2}},
        now=100.0,
        ttl_seconds=60.0,
    )
    assert semantic_rag.recall_turn_plan(
        key_a, now=101.0, ttl_seconds=60.0
    )["active_result_set"]["unique_count"] == 2
    assert semantic_rag.recall_turn_plan(
        key_b, now=101.0, ttl_seconds=60.0
    ) == {}


def test_validated_referenced_result_set_is_projected_into_query_plan():
    class FakeBot:
        @staticmethod
        def _apply_semantic_plan(plan, frame, semantic, *, min_confidence=0.82):
            return True

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_runtime_contract(module)
    active = {
        "field": "programs",
        "kind": "eligible_programs",
        "filters": {"rate": 91.0, "branch": "علمي"},
        "members": [],
        "unique_count": 0,
        "completeness_verified": True,
    }
    semantic = {
        "decision": "planned",
        "needs_clarification": False,
        "semantic_slot_contract": {"referenced_result_set": active},
    }
    plan = SimpleNamespace(referenced_result_set={})

    applied = module.IUGChatbot._apply_semantic_plan(
        plan, SimpleNamespace(), semantic
    )

    assert applied is True
    assert plan.referenced_result_set == active
    assert plan.referenced_result_set is not active


def test_semantic_clarification_is_hard_query_plan_state():
    plan = SimpleNamespace(
        requires_clarification=False,
        is_ambiguous=False,
        claims=[SimpleNamespace(canonical_field="general")],
        entities={"program": "غيرها", "rate": None},
        semantic_metadata_filters={"program": "غيرها"},
    )
    frame = SimpleNamespace(reference="غيرها", ambiguous=False)
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "claims": [],
        "unresolved_clauses": ["غيرها"],
        "semantic_runtime_contract": {
            "ambiguity_resolution": {
                "reason": "cross_scope_sense_disagreement"
            }
        },
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is True
    assert plan.is_ambiguous is True
    assert plan.claims == []
    assert "program" not in plan.entities
    assert "program" not in plan.semantic_metadata_filters
    assert frame.reference is None
    assert frame.ambiguous is True
    assert semantic["semantic_runtime_contract"]["clarification_propagated"] is True


def test_concrete_claim_without_genuine_ambiguity_is_suppressed():
    """سياسة كفّ الاستيضاح غير المبرر (قرار مالك النظام 2026-08-22):
    ادعاءٌ ملموس بكيانٍ محدد ولا جمل غير محلولة (في الخطة أو في المخطط)
    ⇒ لا توضيح؛ يُسجَّل الكفّ بمصدره ويبقى الدليل كما هو."""
    claim = SimpleNamespace(canonical_field="fee", entity="الطب البشري")
    plan = SimpleNamespace(
        requires_clarification=True,
        is_ambiguous=False,
        claims=[claim],
        entities={"program": "الطب البشري"},
        semantic_metadata_filters={"program": "الطب البشري"},
    )
    frame = SimpleNamespace(reference="الطب البشري", ambiguous=False)
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "claims": [{"canonical_field": "fee", "entity": "الطب البشري"}],
        "unresolved_clauses": [],
        "semantic_runtime_contract": {},
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is False
    assert plan.claims and plan.claims[0].entity == "الطب البشري"
    runtime = semantic["semantic_runtime_contract"]
    assert runtime["clarification_not_propagated"]["reason"] == (
        "concrete_claims_no_unresolved"
    )
    assert any(
        item.get("source") == "clarification_requires_evidence_gap"
        and item.get("field") == "requires_clarification"
        for item in semantic.get("semantic_overrides", [])
    )


def test_advantage_followup_resolves_concept_not_fake_entity():
    dialogue = [{
        "role": "user",
        "text": "ليش اختار الجامعة الاسلامية؟",
        "planning_summary": {
            "active_concept": {
                "concept": "advantages",
                "subject": "الجامعة الإسلامية بغزة",
                "collection_semantics": "open_concept_set",
                "source": "current_turn",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "clarify",
        "scope": "ambiguous",
        "answer_mode": "clarify",
        "context_mode": "ambiguous",
        "operation": "explain",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {"program": "غيرها"},
        "metadata_filters": {"program": "غيرها"},
        "claims": [],
        "needs_clarification": True,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="وغيرها؟",
        recent_dialogue=dialogue,
    )

    assert result["decision"] == "planned"
    assert result["needs_clarification"] is False
    assert result["context_mode"] == "followup"
    assert result["operation"] == "list"
    assert result["entities"] == {}
    assert result["metadata_filters"] == {}
    assert result["claims"][0]["entity"] is None
    resolution = result["semantic_runtime_contract"]["reference_resolution"]
    assert resolution["kind"] == "concept"
    assert resolution["concept"] == "advantages"


def test_advantage_reference_does_not_override_explicit_fee_field():
    dialogue = [{
        "role": "user",
        "text": "ليش اختار الجامعة الاسلامية؟",
        "planning_summary": {
            "active_concept": {
                "concept": "advantages",
                "subject": "الجامعة الإسلامية بغزة",
                "collection_semantics": "open_concept_set",
            }
        },
    }]
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["fees"],
        "requested_fields": ["fee"],
        "entities": {},
        "claims": [{"canonical_field": "fee", "entity": None}],
        "needs_clarification": False,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="في رسوم زيادة؟",
        recent_dialogue=dialogue,
    )

    assert result["requested_fields"] == ["fee"]
    assert result["operation"] == "lookup"
    assert "reference_resolution" not in result["semantic_runtime_contract"]


def test_advantage_reference_does_not_cross_substantive_topic_barrier():
    dialogue = [
        {
            "role": "user",
            "text": "ليش اختار الجامعة الاسلامية؟",
            "planning_summary": {
                "active_concept": {
                    "concept": "advantages",
                    "subject": "الجامعة الإسلامية بغزة",
                    "collection_semantics": "open_concept_set",
                }
            },
        },
        {"role": "user", "text": "كيف اعمل كبسة؟", "planning_summary": {}},
    ]
    semantic = {
        "status": "applied",
        "decision": "clarify",
        "scope": "ambiguous",
        "answer_mode": "clarify",
        "context_mode": "ambiguous",
        "operation": "clarify",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "claims": [],
        "needs_clarification": True,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="وغيرها؟",
        recent_dialogue=dialogue,
    )

    assert result["decision"] == "clarify"
    assert "reference_resolution" not in result["semantic_runtime_contract"]


def test_iug_comparison_scope_cannot_randomly_flip_outside():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "outside_university",
        "answer_mode": "direct",
        "context_mode": "independent",
        "operation": "explain",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "claims": [],
        "needs_clarification": False,
        "direct_answer": "raw direct answer",
        "direct_answer_available": True,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="ليش اختار الجامعة الاسلامية وما اختار جامعة ثانية؟",
    )

    assert result["scope"] == "university"
    assert result["answer_mode"] == "rag"
    assert result["direct_answer"] is None
    assert result["direct_answer_available"] is False
    assert result["semantic_runtime_contract"]["scope_stabilization"]["to"] == "university"


def test_host_university_choice_reason_closes_semantic_clarification():
    semantic = {
        "status": "applied",
        "decision": "clarify",
        "scope": "ambiguous",
        "answer_mode": "clarify",
        "context_mode": "ambiguous",
        "operation": "clarify",
        "domains": ["general"],
        "requested_fields": [],
        "entities": {},
        "claims": [],
        "needs_clarification": True,
        "confidence": 0.7,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="ليس اختار الجامعة الإسلامية وما اختار جامعة ثانية؟",
    )

    assert result["decision"] == "planned"
    assert result["scope"] == "university"
    assert result["answer_mode"] == "rag"
    assert result["operation"] == "explain"
    assert result["requested_fields"] == ["general"]
    assert result["claims"][0]["canonical_field"] == "general"
    assert result["claims"][0]["entity"] is None
    assert result["needs_clarification"] is False
    assert result["semantic_runtime_contract"]["active_concept"][
        "concept"
    ] == "advantages"


def test_registration_trouble_is_not_reclassified_as_advantages():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "procedure",
        "domains": ["procedures"],
        "requested_fields": ["procedures"],
        "entities": {},
        "claims": [{"canonical_field": "procedures", "entity": None}],
        "needs_clarification": False,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="ليش ما بقدر أسجل في الجامعة؟",
    )

    assert result["operation"] == "procedure"
    assert result["requested_fields"] == ["procedures"]
    assert "active_concept" not in result["semantic_runtime_contract"]


def test_count_binds_immediately_previous_rendered_general_list():
    state = {
        "version": "presented-list-state-v1",
        "kind": "presented_items",
        "field": "general",
        "concept": "advantages",
        "subject": "الجامعة الإسلامية بغزة",
        "item_count": 3,
        "item_fingerprints": ["a" * 64, "b" * 64, "c" * 64],
        "answer_sha256": "d" * 64,
        "collection_semantics": "rendered_complete_top_level_list",
        "state_authority": "rendered_answer_structure",
        "assistant_prose_used_for_university_facts": False,
    }
    semantic = {
        "status": "applied",
        "decision": "clarify",
        "scope": "ambiguous",
        "answer_mode": "clarify",
        "context_mode": "ambiguous",
        "operation": "clarify",
        "domains": ["general"],
        "requested_fields": [],
        "entities": {},
        "claims": [],
        "needs_clarification": True,
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="كم عددهم؟",
        recent_dialogue=[{
            "role": "user",
            "text": "ايش في مميزات ثانية؟",
            "planning_summary": {"presented_list_state": state},
        }],
    )

    assert result["decision"] == "planned"
    assert result["operation"] == "count"
    assert result["expected_answer_type"] == "number"
    assert result["claims"][0]["answer_type"] == "count"
    referenced = result["semantic_runtime_contract"][
        "referenced_presented_list"
    ]
    assert referenced["item_count"] == 3
    assert referenced["state_authority"] == "rendered_answer_structure"


def test_exact_contact_missing_evidence_is_advisory_not_a_generation_gate():
    prepared = {
        "chunks": [],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [{"canonical_field": "contact"}],
                "entities": {},
                "expected_answer_type": "exact_contact",
                "is_list_question": False,
            },
            "evidence_map": {
                "coverage_complete": False,
                "sufficient": False,
            },
        },
    }
    advisory = _evidence_advisory(prepared)
    assert advisory["evidence_gate_mode"] == "advisory"
    assert advisory["answer_generation_allowed"] is True
    assert advisory["coverage_complete"] is False
    assert advisory["requested_fact_fields"] == ["contact"]


def test_exact_filtered_set_is_verified_without_becoming_a_generation_gate():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    plan_obj = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )
    chunk = _filtered_eligible_program_set(bot, plan_obj, None)
    prepared = {
        "chunks": [chunk],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [{"canonical_field": "programs"}],
                "entities": {"rate": 91.0, "branch": "علمي"},
                "expected_answer_type": "list",
                "is_list_question": True,
            },
            "evidence_map": {
                "coverage_complete": False,
                "sufficient": False,
            },
        },
    }
    advisory = _evidence_advisory(prepared)
    assert advisory["answer_generation_allowed"] is True
    assert advisory["set_completeness_verified"] is True
    assert advisory["coverage_complete"] is True


def test_exact_filtered_set_does_not_hide_missing_compound_fee_advisory():
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    plan_obj = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )
    chunk = _filtered_eligible_program_set(bot, plan_obj, None)
    prepared = {
        "chunks": [chunk],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [
                    {"canonical_field": "programs"},
                    {"canonical_field": "fee"},
                ],
                "entities": {"rate": 91.0, "branch": "علمي"},
                "expected_answer_type": "compound",
                "is_list_question": True,
            },
            "evidence_map": {
                "coverage_complete": False,
                "sufficient": False,
                "resolved_fields": [],
                "missing_fields": ["programs", "fee"],
            },
        },
    }

    advisory = _evidence_advisory(prepared)
    assert advisory["answer_generation_allowed"] is True
    assert advisory["set_completeness_verified"] is True
    assert advisory["coverage_complete"] is False
    assert advisory["missing_fact_fields"] == ["fee"]


def test_advisory_checks_fact_claims_not_unrelated_general_coverage():
    prepared = {
        "chunks": ["رسوم الساعة: 20 دينارًا"],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [
                    {"claim_id": "claim_fee", "canonical_field": "fee"},
                    {"claim_id": "claim_general", "canonical_field": "general"},
                ],
                "entities": {},
                "expected_answer_type": "compound",
                "is_list_question": False,
            },
            "evidence_map": {
                "coverage_complete": False,
                "sufficient": False,
                "resolved_fields": ["fee"],
                "missing_fields": ["general"],
                "claim_coverage": {
                    "claim_fee": {
                        "canonical_field": "fee",
                        "resolved": True,
                    },
                    "claim_general": {
                        "canonical_field": "general",
                        "resolved": False,
                    },
                },
            },
        },
    }

    advisory = _evidence_advisory(prepared)
    assert advisory["answer_generation_allowed"] is True
    assert advisory["coverage_complete"] is True
    assert advisory["missing_fact_fields"] == []


def test_top_k_coverage_cannot_claim_verified_set_but_still_allows_generation():
    prepared = {
        "chunks": ["top-k programme evidence"],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [{
                    "claim_id": "claim_programs",
                    "canonical_field": "programs",
                }],
                "entities": {},
                "expected_answer_type": "list",
                "is_list_question": True,
            },
            "evidence_map": {
                "coverage_complete": True,
                "sufficient": True,
                "resolved_fields": ["programs"],
                "claim_coverage": {
                    "claim_programs": {
                        "canonical_field": "programs",
                        "resolved": True,
                    }
                },
            },
        },
    }

    advisory = _evidence_advisory(prepared)
    assert advisory["answer_generation_allowed"] is True
    assert advisory["set_completeness_verified"] is False
    assert advisory["coverage_complete"] is False


def test_filtered_set_is_not_verified_without_authorized_catalog_facts():
    empty_bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=())
        )
    )
    plan = SimpleNamespace(
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )

    assert _filtered_eligible_program_set(empty_bot, plan, None) is None

    populated_bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
        )
    )
    assert _filtered_eligible_program_set(
        populated_bot, plan, {"student_handbook"}
    ) is None


def test_runtime_wrappers_keep_compound_evidence_and_do_not_overstate_trace():
    class FakeBot:
        def __init__(self):
            self._uploaded = SimpleNamespace(
                _admissions=SimpleNamespace(facts=tuple(_admission_facts()))
            )
            self.original_search_calls = 0
            self.original_generate_calls = 0

        def _search_claims_for_plan(self, plan, top_k, allowed_collections=None):
            self.original_search_calls += 1
            return ["رسوم البرنامج: 20 دينارًا"]

        def _generate_validated_answer(
            self, prepared, question, session_id, *args, **kwargs
        ):
            self.original_generate_calls += 1
            return "جواب النموذج", None, {"final_answer_origin": "llm"}

        def _build_trace_summary(self, *args, **kwargs):
            return {
                "evidence_coverage_complete": False,
                "evidence_sufficient": False,
            }

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_runtime_contract(module)
    bot = module.IUGChatbot()
    plan = SimpleNamespace(
        claims=[
            SimpleNamespace(canonical_field="programs"),
            SimpleNamespace(canonical_field="fee"),
        ],
        entities={"rate": 91.0, "branch": "علمي", "degree_level": "bachelor"},
    )

    chunks = bot._search_claims_for_plan(plan, 8, None)
    assert chunks[0].startswith("[مجموعة أهلية مهيكلة|eligible_programs]")
    assert "رسوم البرنامج: 20 دينارًا" in chunks
    assert bot.original_search_calls == 1

    prepared = {
        "chunks": [chunks[0]],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [
                    {"canonical_field": "programs"},
                    {"canonical_field": "fee"},
                ],
                "entities": {"rate": 91.0, "branch": "علمي"},
                "expected_answer_type": "compound",
                "is_list_question": True,
            },
            "evidence_map": {
                "coverage_complete": False,
                "sufficient": False,
                "resolved_fields": [],
                "missing_fields": ["programs", "fee"],
            },
        },
    }
    answer, _q_vec, metadata = bot._generate_validated_answer(
        prepared, "شو التخصصات ورسومها؟", "guest-test"
    )
    assert answer == "جواب النموذج"
    assert metadata["final_answer_origin"] == "llm"
    assert bot.original_generate_calls == 1
    assert prepared["retrieval_metadata"]["evidence_gate_mode"] == "advisory"
    assert prepared["retrieval_metadata"]["answer_generation_allowed"] is True

    trace = bot._build_trace_summary(prepared=prepared)
    assert trace["set_completeness"]["verified"] is True
    assert trace["evidence_coverage_complete"] is False
    assert trace["evidence_sufficient"] is False
    assert trace["evidence_gate_mode"] == "advisory"
    assert trace["answer_generation_allowed"] is True


def test_legacy_admission_digest_preserves_verified_complete_set():
    exact = (
        "[مجموعة قبول مهيكلة كاملة|eligible_programs]\n"
        "عدد البرامج الفريدة: 2"
    )
    merged = _merge_admission_evidence(
        [exact, "legacy top-k chunk"],
        "structured admission digest",
        ["competitive textual support"],
        ["fee evidence"],
        [],
    )

    assert merged == [
        exact,
        "structured admission digest",
        "competitive textual support",
        "fee evidence",
    ]


def test_filtered_complete_set_reaches_answer_llm_instead_of_canned_answer():
    class FakeBot:
        def __init__(self):
            self.calls = 0

        def _generate_validated_answer(
            self, prepared, question, session_id, *args, **kwargs
        ):
            self.calls += 1
            assert prepared["chunks"][0].startswith(
                "[مجموعة قبول مهيكلة كاملة|eligible_programs]"
            )
            return "صياغة النموذج للمجموعة الكاملة", None, {
                "final_answer_origin": "llm",
                "llm_generation_count": 1,
            }

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_runtime_contract(module)
    bot = module.IUGChatbot()
    prepared = {
        "chunks": [
            "[مجموعة قبول مهيكلة كاملة|eligible_programs]\n"
            "المعدل: 91%\nالفرع: علمي\nالمرحلة: bachelor\n"
            "عدد البرامج الفريدة: 1\nالبرامج:\n"
            "- كلية التمريض | التمريض (عام) | الحد الأدنى: 80%"
        ],
        "retrieval_metadata": {
            "query_plan": {
                "claims": [{"canonical_field": "programs"}],
                "expected_answer_type": "list",
                "is_list_question": True,
            },
            "evidence_map": {"coverage_complete": False, "sufficient": False},
        },
    }

    answer, _vector, metadata = bot._generate_validated_answer(
        prepared, "شو التخصصات المناسبة؟", "guest-test"
    )

    assert answer == "صياغة النموذج للمجموعة الكاملة"
    assert metadata["final_answer_origin"] == "llm"
    assert metadata["llm_generation_count"] == 1
    assert bot.calls == 1


def test_clarification_state_reaches_answer_llm_instead_of_canned_answer():
    class FakeBot:
        def __init__(self):
            self.calls = 0

        def _generate_validated_answer(
            self, prepared, question, session_id, *args, **kwargs
        ):
            self.calls += 1
            return "هل توضح ماذا تقصد بالساعة؟", None, {
                "final_answer_origin": "llm",
                "llm_generation_count": 1,
            }

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_runtime_contract(module)
    bot = module.IUGChatbot()
    prepared = {
        "chunks": [],
        "retrieval_metadata": {
            "query_plan": {
                "requires_clarification": True,
                "claims": [],
                "expected_answer_type": "text",
            },
            "evidence_map": {"coverage_complete": False, "sufficient": False},
        },
    }

    answer, _vector, metadata = bot._generate_validated_answer(
        prepared, "كم الساعة؟", "guest-test"
    )

    assert answer == "هل توضح ماذا تقصد بالساعة؟"
    assert metadata["final_answer_origin"] == "llm"
    assert metadata["llm_generation_count"] == 1
    assert bot.calls == 1


@pytest.mark.parametrize("question", ["كم الساعة؟", "كم السعر؟"])
def test_short_unanchored_cross_scope_disagreement_becomes_semantic_ambiguity(
    question,
):
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "outside_university",
        "answer_mode": "direct",
        "context_mode": "independent",
        "operation": "explain",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "claims": [{"canonical_field": "general", "entity": None}],
        "needs_clarification": False,
        "confidence": 0.94,
        "confidence_by_dimension": {
            "scope": 0.96,
            "domain": 0.94,
            "context": 0.92,
        },
    }
    _frame, deterministic_plan = build_query_plan(question, [])
    deterministic = deterministic_plan.as_metadata()
    assert deterministic["domains"] == ["fees"]
    assert deterministic["claims"]

    result = reconcile_runtime_semantics(
        semantic,
        question=question,
        deterministic_plan=deterministic,
        recent_dialogue=[],
    )

    assert result["decision"] == "clarify"
    assert result["scope"] == "ambiguous"
    assert result["answer_mode"] == "clarify"
    assert result["context_mode"] == "ambiguous"
    assert result["needs_clarification"] is True
    assert result["direct_answer"] is None
    ambiguity = result["semantic_runtime_contract"]["ambiguity_resolution"]
    assert ambiguity["reason"] == "cross_scope_sense_disagreement"
    assert ambiguity["deterministic_fact_fields"] == ["fee"]
    assert ambiguity["current_academic_anchor"] is False
    assert ambiguity["history_dependency"] is False


def test_weak_deterministic_followup_guess_does_not_suppress_ambiguity():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "outside_university",
        "answer_mode": "direct",
        "context_mode": "independent",
        "operation": "explain",
        "domains": ["general"],
        "requested_fields": ["general"],
        "entities": {},
        "claims": [{"canonical_field": "general", "entity": None}],
        "needs_clarification": False,
        "confidence": 0.95,
        "confidence_by_dimension": {
            "scope": 0.96,
            "domain": 0.95,
            "context": 0.94,
        },
    }
    deterministic = {
        "context_mode": "followup",
        "domains": ["fees"],
        "claims": [{"canonical_field": "fee", "entity": None}],
        "entities": {},
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="كم الساعة؟",
        deterministic_plan=deterministic,
        recent_dialogue=[{"role": "user", "text": "رسالة سابقة"}],
    )

    assert result["decision"] == "clarify"
    ambiguity = result["semantic_runtime_contract"]["ambiguity_resolution"]
    assert ambiguity["history_dependency"] is False
    assert ambiguity["reason"] == "cross_scope_sense_disagreement"


def test_short_unanchored_domain_claim_disagreement_is_ambiguity_even_when_scope_is_university():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["general"],
        "requested_fields": [],
        "entities": {},
        "claims": [{"canonical_field": "general", "entity": None}],
        "needs_clarification": False,
        "confidence": 0.94,
        "confidence_by_dimension": {
            "scope": 0.96,
            "domain": 0.94,
            "context": 0.92,
        },
    }
    _frame, deterministic_plan = build_query_plan("كم الساعة؟", [])

    result = reconcile_runtime_semantics(
        semantic,
        question="كم الساعة؟",
        deterministic_plan=deterministic_plan.as_metadata(),
        recent_dialogue=[],
    )

    assert result["decision"] == "clarify"
    assert result["scope"] == "ambiguous"
    ambiguity = result["semantic_runtime_contract"]["ambiguity_resolution"]
    assert ambiguity["reason"] == (
        "deterministic_domain_claim_disagreement"
    )
    assert ambiguity["deterministic_claim_fields"] == ["general"]
    assert ambiguity["deterministic_domain_fields"] == ["fee"]


def test_explicit_high_confidence_semantic_fact_keeps_authority_over_parser_mismatch():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "independent",
        "operation": "lookup",
        "domains": ["fees"],
        "requested_fields": ["fee"],
        "entities": {},
        "claims": [{"canonical_field": "fee", "entity": None}],
        "needs_clarification": False,
        "confidence": 0.96,
        "confidence_by_dimension": {
            "scope": 0.96,
            "domain": 0.97,
            "request": 0.96,
        },
    }
    _frame, deterministic_plan = build_query_plan("كم الساعة؟", [])

    result = reconcile_runtime_semantics(
        semantic,
        question="كم الساعة؟",
        deterministic_plan=deterministic_plan.as_metadata(),
        recent_dialogue=[],
    )

    assert result["decision"] == "planned"
    assert result["requested_fields"] == ["fee"]
    assert "ambiguity_resolution" not in result[
        "semantic_runtime_contract"
    ]


def test_explicit_nursing_fee_correction_is_not_reclassified_as_ambiguity():
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "correction",
        "operation": "lookup",
        "domains": ["fees"],
        "requested_fields": ["fee"],
        "entities": {"program": "التمريض"},
        "claims": [{"canonical_field": "fee", "entity": "التمريض"}],
        "needs_clarification": False,
        "confidence": 0.96,
        "confidence_by_dimension": {
            "scope": 0.98,
            "domain": 0.98,
            "context": 0.95,
        },
    }

    result = reconcile_runtime_semantics(
        semantic,
        question="قصدي سعر الساعة في تخصص التمريض",
        deterministic_plan={
            "context_mode": "correction",
            "domains": ["fees"],
            "claims": [{"canonical_field": "fee", "entity": "التمريض"}],
        },
        recent_dialogue=[{"role": "user", "text": "كم الساعة؟"}],
    )

    assert result["decision"] == "planned"
    assert result["scope"] == "university"
    assert result["needs_clarification"] is False
    assert "ambiguity_resolution" not in result["semantic_runtime_contract"]


def test_trace_exposes_safe_ambiguity_and_entity_role_metadata():
    class FakeBot:
        def _build_trace_summary(self, *args, **kwargs):
            return {}

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_runtime_contract(module)
    prepared = {
        "chunks": [],
        "retrieval_metadata": {
            "semantic_planner": {
                "semantic_slot_contract": {
                    "entity_role_resolution": {
                        "role": "program",
                        "source": "current_program_word",
                        "typed_official_name": "اسم لا ينبغي أن يظهر",
                    }
                },
                "semantic_runtime_contract": {
                    "ambiguity_resolution": {
                        "reason": "cross_scope_sense_disagreement",
                    }
                },
            }
        },
    }

    trace = module.IUGChatbot()._build_trace_summary(prepared=prepared)

    assert trace["semantic_ambiguity_reason"] == (
        "cross_scope_sense_disagreement"
    )
    assert trace["entity_role_resolution"] == {
        "role": "program",
        "source": "current_program_word",
        "resolved": True,
    }
    assert "اسم لا ينبغي أن يظهر" not in str(trace)


def test_trace_redacts_nested_query_claim_and_coverage_text(monkeypatch):
    monkeypatch.setattr(config, "TRACE_INCLUDE_QUERY_TEXT", False)
    bot = IUGChatbot(sessions=SimpleNamespace())
    question = "كم رسوم برنامج سري للاختبار؟"
    entity = "برنامج سري للاختبار"
    prepared = {
        "chunks": ["دليل آمن"],
        "retrieval_metadata": {
            "query_plan": {
                "intent": "fees",
                "original_question": question,
                "standalone_query": question,
                "entities": {"program": entity, "rate": 91.0},
                "semantic_metadata_filters": {"program": entity},
                "context_only_entities": {"program": entity},
                "claims": [{
                    "canonical_field": "fee",
                    "surface_text": question,
                    "entity": entity,
                    "retrieval_query": question,
                }],
            },
            "evidence_map": {
                "coverage_complete": False,
                "claim_coverage": {
                    "claim_1": {
                        "canonical_field": "fee",
                        "surface_text": question,
                        "entity": entity,
                        "resolved": False,
                    }
                },
                "entity_terms": [entity],
            },
            "semantic_planner_comparison": {
                "differences": {
                    "standalone_query": {
                        "deterministic": question,
                        "semantic": question,
                    },
                    "entities": {
                        "deterministic": {"program": entity},
                        "semantic": {"program": entity},
                    },
                }
            },
        },
    }

    trace = bot._build_trace_summary(
        trace_id="trace-test",
        question=question,
        session_id="12345678",
        allowed_collections={"academic_programs"},
        prepared=prepared,
        validation_metadata={},
        events=[],
        retrieval_latency_ms=1,
        total_latency_ms=2,
    )

    import json

    serialized = json.dumps(trace, ensure_ascii=False)
    assert question not in serialized
    assert entity not in serialized
    assert "[redacted:config]" in serialized
    assert trace["query_plan"]["claims"][0]["canonical_field"] == "fee"


def test_outside_independent_direct_route_ignores_only_history_university_context():
    calls = []

    def direct_answer_decision(**kwargs):
        calls.append(dict(kwargs))
        return {"eligible": not kwargs.get("university_context"), "reason": "test"}

    module = SimpleNamespace(direct_answer_decision=direct_answer_decision)
    install_semantic_runtime_contract(module)
    semantic = {
        "status": "applied",
        "scope": "outside_university",
        "answer_mode": "direct",
        "context_mode": "independent",
        "semantic_runtime_contract": {},
    }

    result = module.direct_answer_decision(
        question="كيف اعمل كبسة",
        semantic=semantic,
        enabled=True,
        min_confidence=0.8,
        university_context=True,
        safety_blocked=False,
        max_chars=1000,
    )

    assert result["eligible"] is True
    assert calls[-1]["university_context"] is False
    assert semantic["semantic_runtime_contract"][
        "ignored_history_university_context_for_direct_route"
    ] is True


def test_hard_clarification_disables_direct_answer_route():
    calls = []

    def direct_answer_decision(**kwargs):
        calls.append(dict(kwargs))
        return {"eligible": bool(kwargs.get("enabled")), "reason": "test"}

    module = SimpleNamespace(direct_answer_decision=direct_answer_decision)
    install_semantic_runtime_contract(module)
    semantic = {
        "status": "applied",
        "decision": "clarify",
        "needs_clarification": True,
        "scope": "outside_university",
        "answer_mode": "direct",
        "context_mode": "independent",
        "semantic_runtime_contract": {},
    }

    result = module.direct_answer_decision(
        question="وغيرها؟",
        semantic=semantic,
        enabled=True,
        min_confidence=0.8,
        university_context=False,
        safety_blocked=False,
        max_chars=1000,
    )

    assert result["eligible"] is False
    assert calls[-1]["enabled"] is False
    assert semantic["semantic_runtime_contract"][
        "direct_route_blocked_by_clarification"
    ] is True
