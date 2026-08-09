from types import SimpleNamespace

from app.admissions import AdmissionFact
from app import config
from app.chatbot import IUGChatbot, _merge_admission_evidence
from app.semantic_runtime_contract import (
    _eligible_fact_rows,
    _filtered_eligible_program_set,
    _needs_hard_evidence_gate,
    _parse_filtered_set,
    _prepare_set_completeness,
    _propagate_clarification,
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
    assert chunk.startswith("[مجموعة قبول مهيكلة كاملة|eligible_programs]")
    assert "عدد البرامج الفريدة: 2" in chunk
    assert "التمريض" in chunk
    assert "الهندسة المدنية" in chunk
    assert "الطب البشري" not in chunk
    assert "اللغة العربية" not in chunk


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
        "chunks": [chunk],
        "retrieval_metadata": {"query_plan": {}},
    }
    completeness = _prepare_set_completeness(prepared)
    assert completeness == {
        "required": True,
        "verified": True,
        "strategy": "structured_admission_filtered_enumeration",
        "unique_count": 2,
        "kind": "eligible_programs",
    }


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
        "semantic_runtime_contract": {},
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


def test_exact_contact_missing_evidence_hits_hard_gate():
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
    assert _needs_hard_evidence_gate(prepared) is True


def test_exact_filtered_set_satisfies_hard_program_list_gate():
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
    assert _needs_hard_evidence_gate(prepared) is False


def test_exact_filtered_set_does_not_cover_missing_compound_fee_claim():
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

    assert _needs_hard_evidence_gate(prepared) is True


def test_hard_gate_checks_hard_claims_not_unrelated_general_coverage():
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

    assert _needs_hard_evidence_gate(prepared) is False


def test_top_k_coverage_cannot_prove_a_complete_program_set():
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

    assert _needs_hard_evidence_gate(prepared) is True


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
    assert chunks[0].startswith("[مجموعة قبول مهيكلة كاملة|eligible_programs]")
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
    assert "لن أخمّن" in answer
    assert metadata["final_answer_origin"] == "deterministic_evidence_gate"
    assert bot.original_generate_calls == 0

    trace = bot._build_trace_summary(prepared=prepared)
    assert trace["set_completeness"]["verified"] is True
    assert trace["evidence_coverage_complete"] is False
    assert trace["evidence_sufficient"] is False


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
