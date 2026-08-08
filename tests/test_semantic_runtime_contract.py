from types import SimpleNamespace

from app.admissions import AdmissionFact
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
