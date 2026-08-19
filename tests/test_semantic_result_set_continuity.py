import time
from types import SimpleNamespace

import numpy as np
import pytest

from app import chatbot as chatbot_module
from app.admissions import (
    ELIGIBILITY_EVALUATOR_VERSION,
    AdmissionFact,
)
from app.chatbot import IUGChatbot
from app.conversation_frame import build_query_plan
from app.rag_architecture import RAGArchitecture
from app.rag_lifecycle import DEFAULT_RAG_LIFECYCLE
from app.semantic_pipeline import SemanticPipeline
from app.semantic_rag import planner_trace_metadata
from app.semantic_runtime_contract import (
    _access_scope_fingerprint,
    _attach_structured_answer_contract,
    _enrich_prepared_active_result_set,
    _execute_bound_result_set_operation,
    _structured_answer_contract,
    install_semantic_runtime_contract,
)
from app.semantic_slot_contract import (
    _is_result_set_reference,
    reconcile_semantic_slots,
)
from app.structured_answer_integrity import (
    enforce_structured_answer_integrity as _enforce_structured_answer_integrity,
)


def _member(faculty: str, program: str) -> dict:
    return {
        "faculty": faculty,
        "program": program,
        "min_percentage": 80.0,
        "branches": ["علمي"],
        "sources": ["academic_programs"],
    }


def _active_set(*, operation: str | None = None) -> dict:
    state = {
        "field": "programs",
        "kind": "eligible_programs",
        "state_authority": "canonical_structured_evaluator",
        "filters": {
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
        "members": [
            _member("كلية التمريض", "التمريض"),
            _member("كلية الهندسة", "الهندسة المدنية"),
        ],
        "unique_count": 2,
        "completeness_verified": True,
        "collection_semantics": "filtered_complete_set",
        "source": "shared_eligibility_evaluator",
        "strategy": "shared_admission_constraint_evaluator",
        "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
        "index_version": "index-v1",
        "access_scope_hash": _access_scope_fingerprint(None),
        "source_turn": "previous_user_turn",
        "indeterminate_program_count": 0,
        "unevaluated_program_count": 0,
    }
    if operation:
        state["operation"] = operation
    return state


def _semantic_reference(operation: str) -> dict:
    return {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "context_mode": "followup",
        "operation": operation,
        "reference_target": "result_set",
        "reference_confidence": 0.98,
        "confidence": 0.98,
        "confidence_by_dimension": {
            "context": 0.98,
            "request": 0.98,
        },
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": (
                "number" if operation == "count"
                else "boolean" if operation == "exhaustiveness"
                else "list"
            ),
            "confidence": 0.98,
        }],
        "needs_clarification": False,
    }


@pytest.mark.parametrize(
    ("question", "operation"),
    [
        ("اعطني أسماء المجموعة التي عرضتها قبل قليل", "list"),
        ("ما مقدار حجم المجموعة الناتجة في الدور السابق؟", "count"),
        ("هل تغطي المجموعة الناتجة كل المطابقات؟", "exhaustiveness"),
    ],
)
def test_semantic_operation_binds_validated_set_without_phrase_gate(
    question, operation,
):
    dialogue = [{
        "role": "user",
        "text": "معدلي 91 وفرعي علمي، ما البرامج المناسبة؟",
        "planning_summary": {"active_result_set": _active_set()},
    }]
    if operation == "list":
        assert _is_result_set_reference(question) is False

    result = reconcile_semantic_slots(
        _semantic_reference(operation),
        question=question,
        recent_dialogue=dialogue,
    )

    referenced = result["semantic_slot_contract"]["referenced_result_set"]
    binding = result["semantic_slot_contract"]["result_set_binding"]
    assert referenced["operation"] == operation
    assert referenced["unique_count"] == 2
    assert [item["program"] for item in referenced["members"]] == [
        "التمريض", "الهندسة المدنية",
    ]
    assert binding["semantic_result_set_reference"] is True
    assert binding["reference_binding_applied"] is True
    assert binding["reference_binding_reason"] == (
        "high_confidence_semantic_result_set_reference"
    )


def test_semantic_set_reference_without_valid_referent_clarifies():
    result = reconcile_semantic_slots(
        _semantic_reference("count"),
        question="ما مقدار حجم المجموعة السابقة؟",
        recent_dialogue=[],
    )

    contract = result["semantic_slot_contract"]
    assert result["decision"] == "clarify"
    assert result["needs_clarification"] is True
    assert "referenced_result_set" not in contract
    assert contract["result_set_binding"][
        "reference_binding_rejected_reason"
    ] == "no_active_result_set"


def test_noncanonical_result_set_cannot_become_answer_authority():
    untrusted = _active_set()
    untrusted.pop("state_authority")
    dialogue = [{
        "role": "user",
        "text": "ما البرامج المناسبة؟",
        "planning_summary": {"active_result_set": untrusted},
    }]

    result = reconcile_semantic_slots(
        _semantic_reference("list"),
        question="اعرض عناصر المجموعة السابقة",
        recent_dialogue=dialogue,
    )

    contract = result["semantic_slot_contract"]
    assert result["needs_clarification"] is True
    assert "referenced_result_set" not in contract
    assert contract["result_set_binding"][
        "reference_binding_rejected_reason"
    ] == "noncanonical_result_set_authority"


def _fact(faculty, program, rate, branches):
    return AdmissionFact(
        faculty=faculty,
        program=program,
        degree="بكالوريوس",
        branches=tuple(branches),
        min_percentage=float(rate),
        source="academic_programs",
        path=f"{program}.min_high_school_percentage",
        effective_year="2026/2027",
        doc_index=0,
    )


def test_constraint_change_recomputes_then_count_and_list_share_new_set():
    dialogue = [{
        "role": "user",
        "text": "معدلي 91 وفرعي علمي، ما البرامج المناسبة؟",
        "planning_summary": {"active_result_set": _active_set()},
    }]
    semantic = _semantic_reference("list")
    question = "ولو صار معدلي 75 وفرعي أدبي، اعرض نفس المجموعة بقيودي الجديدة"

    reconciled = reconcile_semantic_slots(
        semantic,
        question=question,
        recent_dialogue=dialogue,
    )
    reference = reconciled["semantic_slot_contract"][
        "referenced_result_set"
    ]
    diagnostics = reconciled["semantic_slot_contract"]["result_set_binding"]
    assert reference["requires_recompute"] is True
    assert set(reference["invalidated_by_current_constraints"]) == {
        "rate", "branch",
    }
    assert "members" not in reference

    facts = (
        _fact("كلية التمريض", "التمريض", 80, ["علمي", "أدبي"]),
        _fact("كلية الهندسة", "الهندسة المدنية", 85, ["علمي"]),
        _fact("كلية الطب", "الطب البشري", 95, ["علمي"]),
        _fact("كلية الآداب", "اللغة العربية", 65, ["أدبي"]),
    )
    plan = SimpleNamespace(
        original_question=question,
        claims=[SimpleNamespace(canonical_field="programs")],
        domains=["programs", "admissions"],
        is_list_question=True,
        entities=dict(reconciled["entities"]),
        referenced_result_set=reference,
        result_set_diagnostics=dict(diagnostics),
        verified_result_set={},
    )
    bot = SimpleNamespace(
        index_version="index-v2",
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=facts)
        ),
    )

    resolution = _execute_bound_result_set_operation(bot, plan, None)

    assert resolution["satisfied"] is True
    assert plan.result_set_diagnostics["result_set_recomputed"] is True
    assert plan.verified_result_set["unique_count"] == 1
    assert plan.verified_result_set["members"][0]["program"] == "اللغة العربية"
    assert plan.verified_result_set["filters"]["rate"] == 75.0
    assert plan.verified_result_set["filters"]["branch"] == "أدبي"

    list_prepared = {
        "verified_result_set": dict(plan.verified_result_set),
        "planning_summary": {},
        "retrieval_metadata": {
            "query_plan": {
                "referenced_result_set": {
                    **reference,
                    "operation": "list",
                },
                "result_set_diagnostics": dict(
                    plan.result_set_diagnostics
                ),
            }
        },
    }
    list_contract = _structured_answer_contract(list_prepared)
    assert list_contract["values"] == ["اللغة العربية"]

    active = _enrich_prepared_active_result_set(
        list_prepared,
        index_version="index-v2",
        allowed_collections=None,
    )
    evaluator_calls = 0

    def forbidden_evaluator(**_kwargs):
        nonlocal evaluator_calls
        evaluator_calls += 1
        raise AssertionError("validated state should be reused")

    followup_plan = SimpleNamespace(
        original_question="كم يبلغ حجم هذه المجموعة؟",
        claims=[SimpleNamespace(canonical_field="programs")],
        domains=["programs"],
        is_list_question=False,
        entities={
            "rate": 75.0,
            "branch": "أدبي",
            "degree_level": "bachelor",
        },
        referenced_result_set={**active, "operation": "count"},
        result_set_diagnostics={},
        verified_result_set={},
    )
    reuse_bot = SimpleNamespace(
        index_version="index-v2",
        _uploaded=SimpleNamespace(
            evaluate_admission_discovery=forbidden_evaluator
        ),
    )
    count_resolution = _execute_bound_result_set_operation(
        reuse_bot, followup_plan, None
    )
    count_prepared = {
        "verified_result_set": dict(followup_plan.verified_result_set),
        "retrieval_metadata": {
            "query_plan": {
                "referenced_result_set": {
                    **active,
                    "operation": "count",
                },
                "result_set_diagnostics": dict(
                    followup_plan.result_set_diagnostics
                ),
            }
        },
    }
    count_contract = _structured_answer_contract(count_prepared)

    assert count_resolution["satisfied"] is True
    assert evaluator_calls == 0
    assert followup_plan.result_set_diagnostics["result_set_reused"] is True
    assert count_contract["value"] == 1
    assert count_contract["values"] == list_contract["values"]


def test_generic_program_catalog_uses_same_direct_set_protocol():
    state = {
        "field": "programs",
        "kind": "program_catalog",
        "state_authority": "validated_structured_result_set",
        "entity": "كلية الهندسة",
        "entity_kind": "faculty",
        "filters": {
            "faculty": "كلية الهندسة",
            "degree_level": "bachelor",
        },
        "members": [
            {"faculty": "كلية الهندسة", "program": "هندسة الحاسوب"},
            {"faculty": "كلية الهندسة", "program": "الهندسة المدنية"},
        ],
        "unique_count": 2,
        "completeness_verified": True,
        "collection_semantics": "complete_set",
        "strategy": "structured_metadata_enumeration",
        "source": "structured_metadata_catalog",
        "index_version": "index-v1",
        "access_scope_hash": _access_scope_fingerprint(None),
        "operation": "count",
    }
    plan = SimpleNamespace(
        original_question="كم عددها؟",
        claims=[SimpleNamespace(canonical_field="programs")],
        entities={
            "faculty": "كلية الهندسة",
            "degree_level": "bachelor",
        },
        referenced_result_set=state,
        result_set_diagnostics={},
        verified_result_set={},
    )

    class Store:
        def list_files(self):
            raise AssertionError("valid generic state must not be rediscovered")

    resolution = _execute_bound_result_set_operation(
        SimpleNamespace(index_version="index-v1", _uploaded=Store()),
        plan,
        None,
    )
    prepared = {
        "verified_result_set": dict(plan.verified_result_set),
        "retrieval_metadata": {
            "query_plan": {
                "referenced_result_set": state,
                "result_set_diagnostics": dict(plan.result_set_diagnostics),
            }
        },
    }
    contract = _structured_answer_contract(prepared)

    assert resolution["satisfied"] is True
    assert plan.result_set_diagnostics["result_set_reused"] is True
    assert plan.verified_result_set["kind"] == "program_catalog"
    assert contract["value"] == 2
    assert contract["values"] == ["هندسة الحاسوب", "الهندسة المدنية"]


def test_conversation_flow_keeps_one_set_across_exhaust_count_and_list():
    active = _active_set()
    dialogue = [{
        "role": "user",
        "text": "معدلي 91 وفرعي علمي، ما البرامج المناسبة؟",
        "planning_summary": {"active_result_set": active},
    }, {
        "role": "assistant",
        "text": "جواب سابق غير موثوق يدّعي أن العدد 11.",
    }]
    turns = [
        ("هل تشمل المجموعة الناتجة كل المطابقات؟", "exhaustiveness"),
        ("قديش حجم اللي تم اعتماده بالدور السابق؟", "count"),
        ("أظهر هويات المجموعة الناتجة", "list"),
    ]
    fingerprints = []
    evaluator_calls = 0

    def forbidden_evaluator(**_kwargs):
        nonlocal evaluator_calls
        evaluator_calls += 1
        raise AssertionError("unchanged set must be reused")

    bot = SimpleNamespace(
        index_version="index-v1",
        _uploaded=SimpleNamespace(
            evaluate_admission_discovery=forbidden_evaluator
        ),
    )
    for question, operation in turns:
        reconciled = reconcile_semantic_slots(
            _semantic_reference(operation),
            question=question,
            recent_dialogue=dialogue,
        )
        reference = reconciled["semantic_slot_contract"][
            "referenced_result_set"
        ]
        plan = SimpleNamespace(
            original_question=question,
            claims=[SimpleNamespace(canonical_field="programs")],
            entities=dict(reconciled["entities"]),
            referenced_result_set=reference,
            result_set_diagnostics=dict(
                reconciled["semantic_slot_contract"]["result_set_binding"]
            ),
            verified_result_set={},
        )
        resolution = _execute_bound_result_set_operation(bot, plan, None)
        prepared = {
            "verified_result_set": dict(plan.verified_result_set),
            "planning_summary": {},
            "retrieval_metadata": {
                "query_plan": {
                    "referenced_result_set": reference,
                    "result_set_diagnostics": dict(
                        plan.result_set_diagnostics
                    ),
                }
            },
        }
        contract = _structured_answer_contract(prepared)
        fingerprints.append(contract["result_set_sha256"])
        active = _enrich_prepared_active_result_set(
            prepared,
            index_version="index-v1",
            allowed_collections=None,
        )

        assert resolution["satisfied"] is True
        assert contract["unique_count"] == 2
        assert contract["completeness_verified"] is True
        if operation == "count":
            assert contract["value"] == 2
        elif operation == "list":
            assert contract["values"] == ["التمريض", "الهندسة المدنية"]
        dialogue.extend([{
            "role": "user",
            "text": question,
            "planning_summary": {
                "active_result_set": active,
                "context_mode": "followup",
                "operation": operation,
                "reference_target": "result_set",
                "requested_fields": ["programs"],
            },
        }, {
            "role": "assistant",
            "text": "نص مساعد لا يدخل في حالة المجموعة.",
        }])

    assert evaluator_calls == 0
    assert len(set(fingerprints)) == 1


def _prepared(operation: str = "count") -> dict:
    state = _active_set(operation=operation)
    return {
        "system": "استخدم الأدلة الموثقة فقط.",
        "chunks": ["دليل مهيكل"],
        "validation_chunks": ["دليل مهيكل"],
        "excluded": [],
        "verified_result_set": state,
        "retrieval_metadata": {
            "conversation_question": "كم عددها؟",
            "query_plan": {
                "context_mode": "followup",
                "requires_clarification": False,
                "claims": [{"canonical_field": "programs"}],
                "expected_answer_type": (
                    "number" if operation == "count" else operation
                ),
                "referenced_result_set": state,
                "result_set_diagnostics": {
                    "reference_binding_applied": True,
                    "result_set_reused": True,
                    "operation_on_result_set": operation,
                },
            },
            "evidence_map": {
                "coverage_complete": True,
                "sufficient": True,
                "resolved_fields": ["programs"],
                "missing_fields": [],
                "entity_terms": [],
                "unresolved_clauses": [],
            },
            "semantic_planner_call_count": 1,
            "live_policy": "indexed",
        },
    }


@pytest.mark.parametrize(
    ("model_answer", "matched", "origin"),
    [
        ("عدد البرامج في المجموعة هو 2.", True, "llm"),
        (
            "العدد غير محدد في الأدلة.",
            False,
            "llm_with_bounded_structured_repair",
        ),
    ],
)
def test_structured_count_integrity_passes_correct_answer_and_repairs_mismatch(
    model_answer, matched, origin,
):
    class FakeBot:
        def __init__(self):
            self.calls = 0

        def _generate_validated_answer(
            self, prepared, question, session_id, *args, **kwargs
        ):
            self.calls += 1
            return model_answer, None, {
                "final_answer_origin": "llm",
                "answer_check_issues": [],
                "answer_integrity_advisory_only": True,
                "llm_generation_count": 1,
            }

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_runtime_contract(module)
    bot = module.IUGChatbot()

    answer, _vector, metadata = bot._generate_validated_answer(
        _prepared("count"), "كم عددها؟", "guest-test"
    )

    assert bot.calls == 1
    assert metadata["structured_answer_integrity"]["matched"] is matched
    assert metadata["final_answer_origin"] == origin
    assert metadata["answer_integrity_advisory_only"] is False
    assert "2" in answer
    if matched:
        assert answer == model_answer
    else:
        assert "غير محدد" not in answer


def test_partial_list_answer_is_boundedly_repaired_with_missing_members():
    prepared = _prepared("list")
    contract = _attach_structured_answer_contract(prepared)

    answer, integrity = _enforce_structured_answer_integrity(
        "البرنامج هو التمريض فقط.", contract
    )

    assert integrity["matched"] is False
    assert integrity["handling"] == "bounded_structured_repair"
    assert "التمريض" in answer
    assert "الهندسة المدنية" in answer


def test_correct_count_verbalized_in_words_passes_unchanged():
    prepared = _prepared("count")
    contract = _attach_structured_answer_contract(prepared)
    model_answer = "عدد البرامج في المجموعة هو اثنان."

    answer, integrity = _enforce_structured_answer_integrity(
        model_answer, contract
    )

    assert answer == model_answer
    assert integrity["matched"] is True
    assert integrity["handling"] == "accepted_llm_verbalization"


def test_exhaustiveness_integrity_is_contradiction_based_not_overstrict():
    prepared = _prepared("exhaustiveness")
    contract = _attach_structured_answer_contract(prepared)

    correct, accepted = _enforce_structured_answer_integrity(
        "نعم، هي كلها.", contract
    )
    repaired, rejected = _enforce_structured_answer_integrity(
        "لا يمكن التحقق؛ اكتمالها غير معروف.", contract
    )

    assert correct == "نعم، هي كلها."
    assert accepted["matched"] is True
    assert rejected["matched"] is False
    assert rejected["handling"] == "bounded_structured_repair"
    assert "المجموعة مكتملة" in repaired


def test_structured_answer_ignores_prior_assistant_text_but_stores_embedding(
    monkeypatch,
):
    """المسار المهيكل يتجاهل نص المساعد السابق، لكنه **يخزّن** متجه الدور.

    كان هذا الاختبار يؤكد ``vector is None`` — وهو العطل نفسه (جولة 1، C3):
    دور بلا متجه يصير غير مرئي لانتقاء التشابه إلى الأبد
    (``sessions.py`` ``if not stored: continue``). التأكيد الأصلي كان يمرّ
    محلياً لأن ``embed_query`` كانت تفشل بلا مفتاح تضمين، لا لأن السلوك صحيح.
    """
    sentinel = np.zeros((4, 1), dtype=np.float32)
    monkeypatch.setattr(
        chatbot_module.embeddings, "embed_query", lambda _text: sentinel
    )

    class PipelineBot:
        _generate_validated_answer = IUGChatbot._generate_validated_answer

        def __init__(self):
            self.answer_calls = 0
            self.message_build_calls = 0

        def _build_user_message(self, *_args, **_kwargs):
            self.message_build_calls += 1
            raise AssertionError("structured operation must not embed history")

        def _anchor_active_constraints(self, message, _prepared):
            return message

        def _complete_llm(
            self, system, user_message, *, max_tokens=None, component=None,
            **_kwargs,
        ):
            self.answer_calls += 1
            assert component == "answer_generation"
            assert "عقد جواب مهيكل سلطوي" in system
            assert "11" not in user_message
            return "عدد البرامج في المجموعة هو 2."

    module = SimpleNamespace(IUGChatbot=PipelineBot)
    install_semantic_runtime_contract(module)
    bot = module.IUGChatbot()
    history = [{
        "user": "كم عددها؟",
        "assistant": "عددها 11.",
        "at": time.time(),
    }]

    answer, vector, metadata = bot._generate_validated_answer(
        _prepared("count"),
        "كم يبلغ حجم المجموعة؟",
        "guest-test",
        client_history=history,
    )

    assert answer == "عدد البرامج في المجموعة هو 2."
    assert vector is sentinel, "الدور المهيكل يجب أن يحمل متجهه"
    assert bot.message_build_calls == 0
    assert bot.answer_calls == 1
    assert metadata["history_turn_ids_used"] == []
    assert metadata["llm_generation_count"] == 1
    assert metadata["structured_answer_integrity"]["matched"] is True


def test_result_set_trace_metadata_contains_diagnostics_not_members():
    state = _active_set(operation="count")
    _frame, plan = build_query_plan("كم عددها؟", [])
    plan.referenced_result_set = dict(state)
    plan.result_set_diagnostics = {
        "active_result_set_available": True,
        "active_result_set_kind": "eligible_programs",
        "semantic_result_set_reference": True,
        "semantic_reference_confidence": 0.98,
        "reference_binding_attempted": True,
        "reference_binding_applied": True,
        "reference_binding_reason": (
            "high_confidence_semantic_result_set_reference"
        ),
        "reference_binding_rejected_reason": None,
        "result_set_source_turn": "previous_user_turn",
        "result_set_reused": True,
        "result_set_recomputed": False,
        "result_set_invalidated_dimensions": [],
        "operation_on_result_set": "count",
        "runtime_result_set_validated": True,
        "runtime_result_set_source": "validated_active_reference",
        "runtime_result_set_rejected_reason": None,
    }
    metadata = plan.as_metadata()
    assert "members" not in metadata["referenced_result_set"]
    assert metadata["referenced_result_set"]["member_count"] == 2

    semantic_trace = planner_trace_metadata({
        "semantic_slot_contract": {
            "referenced_result_set": state,
            "active_result_set": state,
        }
    })
    assert "members" not in semantic_trace[
        "semantic_slot_contract"
    ]["referenced_result_set"]

    class TraceBot:
        def _build_trace_summary(self, *args, **kwargs):
            return {}

    module = SimpleNamespace(IUGChatbot=TraceBot)
    install_semantic_runtime_contract(module)
    prepared = _prepared("count")
    prepared["retrieval_metadata"]["query_plan"] = metadata
    _attach_structured_answer_contract(prepared)
    trace = module.IUGChatbot()._build_trace_summary(
        prepared=prepared,
        validation_metadata={
            "structured_answer_integrity": {
                "checked": True,
                "matched": True,
                "mismatch_reasons": [],
                "handling": "accepted_llm_verbalization",
            }
        },
    )

    assert trace["reference_binding_applied"] is True
    assert trace["result_set_reused"] is True
    assert trace["operation_on_result_set"] == "count"
    assert trace["structured_answer"]["unique_count"] == 2
    assert "التمريض" not in str(trace)
    assert "الهندسة المدنية" not in str(trace)


def test_bound_set_prepare_path_uses_zero_general_retrieval(monkeypatch):
    active = _active_set(operation="list")
    semantic = {
        **_semantic_reference("list"),
        "called": True,
        "entities": {
            "rate": 91.0,
            "branch": "علمي",
            "degree_level": "bachelor",
        },
        "claims": [{
            "surface_text": "اعطني أسماء المجموعة التي عرضتها قبل قليل",
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "list",
            "refined_query": "برامج المجموعة الموثقة",
            "confidence": 0.98,
        }],
        "semantic_slot_contract": {
            "referenced_result_set": active,
            "result_set_binding": {
                "active_result_set_available": True,
                "active_result_set_kind": "eligible_programs",
                "semantic_result_set_reference": True,
                "semantic_reference_confidence": 0.98,
                "reference_binding_attempted": True,
                "reference_binding_applied": True,
                "reference_binding_reason": (
                    "high_confidence_semantic_result_set_reference"
                ),
                "reference_binding_rejected_reason": None,
                "result_set_source_turn": "previous_user_turn",
                "result_set_reused": False,
                "result_set_recomputed": False,
                "result_set_invalidated_dimensions": [],
                "operation_on_result_set": "list",
            },
        },
    }

    class Store:
        failed_refresh_sources = []

        def planning_catalog(self, _allowed):
            return []

        def candidate_metadata_for_chunks(self, chunks):
            return [{} for _chunk in chunks]

        def degree_level_of(self, _chunk):
            return None

        def is_empty(self):
            raise AssertionError("general retrieval branch must be skipped")

        def expand_parent_chunks(self, *_args, **_kwargs):
            raise AssertionError("parent expansion must be skipped")

        def evaluate_admission_discovery(self, **_kwargs):
            raise AssertionError("validated result set should be reused")

    class PipelineBot(IUGChatbot):
        # This focused fixture supplies a post-reconciliation semantic result
        # directly, so it needs only the runtime projection stage.
        _rag_architecture = RAGArchitecture(
            semantic=SemanticPipeline(frozenset({"runtime"})),
            lifecycle=DEFAULT_RAG_LIFECYCLE,
        )

        def __init__(self):
            self._uploaded = Store()
            self.search_calls = 0

        @property
        def index_version(self):
            return "index-v1"

        def ensure_ready(self):
            return None

        def _search_claims_for_plan(self, *_args, **_kwargs):
            self.search_calls += 1
            raise AssertionError("claim retrieval must be skipped")

        def _search_all_for_question(self, *_args, **_kwargs):
            self.search_calls += 1
            raise AssertionError("general retrieval must be skipped")

    module = SimpleNamespace(IUGChatbot=PipelineBot)
    install_semantic_runtime_contract(module)
    monkeypatch.setattr(chatbot_module.config, "SEMANTIC_RAG_ENABLED", True)
    monkeypatch.setattr(
        chatbot_module,
        "planner_execution_policy",
        lambda *_args, **_kwargs: {
            "call": True,
            "apply": True,
            "allow_direct": False,
        },
    )
    monkeypatch.setattr(
        chatbot_module,
        "run_semantic_planner",
        lambda **_kwargs: dict(semantic),
    )
    history = [{
        "user": "معدلي 91 وفرعي علمي، ما البرامج المناسبة؟",
        "assistant": "عددها خطأ 11.",
        "planning": {"active_result_set": active},
        "status": "grounded",
        "at": time.time(),
    }]
    bot = module.IUGChatbot()

    prepared = bot._prepare_all_files(
        "لمعدلي 91 وفرعي علمي، اعطني أسماء المجموعة التي عرضتها قبل قليل",
        "guest-test",
        client_history=history,
    )

    metadata = prepared["retrieval_metadata"]
    assert bot.search_calls == 0
    assert metadata["retrieval_attempts"] == 0
    assert metadata["rerank_attempted"] is False
    assert metadata["coverage_retry_query"] is None
    assert metadata["structured_result_set_operation"]["satisfied"] is True
    assert metadata["query_plan"]["result_set_diagnostics"][
        "result_set_reused"
    ] is True
    assert prepared["verified_result_set"]["unique_count"] == 2
    assert prepared["structured_answer"]["operation"] == "list"
