from types import SimpleNamespace

from app.admissions import AdmissionFact
from app.conversation_frame import ClaimRequirement, ConversationFrame, QueryPlan
from app.semantic_set_contract import (
    _active_set_from_summary,
    _complete_program_set,
    _reconcile_plan,
    _repair_complete_set_answer,
    install_semantic_set_contract,
)
from app.semantic_runtime_contract import (
    _enrich_prepared_active_result_set,
    _execute_bound_result_set_operation,
    _filtered_eligible_program_set,
    _structured_answer_contract,
)
from app.semantic_slot_contract import reconcile_semantic_slots


def _claim(field="general", entity="عددهم", answer_type="text"):
    return ClaimRequirement(
        claim_id="claim_1",
        surface_text="كم عددهم",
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
        retrieval_query="كم عددهم",
    )


def _plan(*claims):
    return QueryPlan(
        original_question="كم عددهم",
        standalone_query="كم عددهم",
        context_mode="followup",
        intent="compound",
        domains=["admissions", "programs"],
        entities={"faculty": "الهندسة"},
        expected_answer_type="text",
        is_followup=True,
        is_ambiguous=False,
        is_compound=True,
        is_list_question=True,
        route="advanced_rag",
        needs_reranking=True,
        needs_query_expansion=True,
        claims=list(claims),
    )


def test_specific_semantic_count_supersedes_generic_deterministic_claim():
    plan = _plan(
        _claim(),
        _claim(field="programs", entity="الهندسة", answer_type="count"),
    )
    frame = ConversationFrame(
        context_mode="followup",
        intent="compound",
        active_topic="الهندسة",
        reference="الهندسة",
        requested_fields=["general", "programs"],
        domains=["admissions", "programs"],
        followup=True,
    )
    semantic = {
        "status": "applied",
        "operation": "count",
        "requested_fields": ["programs"],
        "entities": {"faculty": "الهندسة"},
        "claims": [{
            "canonical_field": "programs",
            "entity": "الهندسة",
            "answer_type": "count",
        }],
    }

    _reconcile_plan(plan, frame, semantic)

    assert len(plan.claims) == 1
    assert plan.claims[0].canonical_field == "programs"
    assert plan.claims[0].entity == "الهندسة"
    assert plan.claims[0].claim_id == "claim_1"
    assert plan.claims[0].scope["degree_level"] == "bachelor"
    assert plan.entities["degree_level"] == "bachelor"
    assert plan.domains == ["programs"]
    assert plan.intent == "programs"
    assert plan.is_compound is False
    assert plan.expected_answer_type == "number"
    assert plan.needs_reranking is False
    assert plan.needs_query_expansion is False


def test_requested_program_field_survives_a_cutoff_retrieval_claim():
    plan = _plan(
        _claim(
            field="admission_cutoff",
            entity=None,
            answer_type="list",
        ),
    )
    plan.original_question = "معدلي 65 شو التخصصات المتاحة الي"
    plan.entities = {"rate": 65.0, "degree_level": "bachelor"}
    frame = ConversationFrame(
        context_mode="independent",
        intent="admissions",
        requested_fields=["admission_cutoff", "programs"],
        domains=["admissions"],
    )
    semantic = {
        "status": "applied",
        "operation": "list",
        "requested_fields": ["admission_cutoff", "programs"],
        "entities": {"rate": 65.0, "degree_level": "bachelor"},
        "claims": [{
            "canonical_field": "admission_cutoff",
            "entity": None,
            "answer_type": "list",
        }],
    }

    _reconcile_plan(plan, frame, semantic)

    assert {claim.canonical_field for claim in plan.claims} == {
        "admission_cutoff",
    }
    assert set(plan.domains) == {"admissions", "programs"}
    assert set(frame.requested_fields) == {
        "admission_cutoff", "programs",
    }
    assert plan.is_list_question is True
    assert "academic_program" in plan.preferred_record_types

    fact = AdmissionFact(
        faculty="كلية الآداب",
        program="اللغة العربية",
        degree="بكالوريوس",
        branches=("أدبي",),
        min_percentage=65.0,
        source="academic_programs",
        path="language-arabic.min_high_school_percentage",
        effective_year="2026/2027",
        doc_index=0,
    )
    bot = SimpleNamespace(
        _uploaded=SimpleNamespace(
            _admissions=SimpleNamespace(facts=(fact,))
        )
    )

    evidence = _filtered_eligible_program_set(bot, plan, None)

    assert evidence is not None
    # هذا البرنامج غير محسوم في هذه المدونة (لا فرعَ في السؤال)، وسياسة
    # العرض لا تسرّد أسماء غير المحسوم: يظهر عدده للسياق فقط.
    assert "برامج غير محسومة" in evidence
    assert ": 1" in evidence
    assert "لا تسردها" in evidence
    assert plan.verified_result_set["kind"] == "eligible_programs"
    assert plan.verified_result_set["filters"]["rate"] == 65.0


def test_active_set_summary_defaults_unqualified_program_set_to_bachelor():
    summary = {
        "claims": [{
            "canonical_field": "programs",
            "entity": "الهندسة",
        }]
    }
    active = _active_set_from_summary(summary)
    assert active is not None
    assert active["field"] == "programs"
    assert active["entity"] == "الهندسة"
    assert active["degree_level"] == "bachelor"
    assert active["collection_semantics"] == "complete_set"


class _FakeStore:
    def __init__(self):
        self._chunks = [f"chunk-{index}" for index in range(15)]
        names = [
            "الهندسة البيئية",
            "الهندسة الصناعية",
            "الهندسة الكهربائية",
            "الهندسة المدنية",
            "الهندسة المعمارية (عام)",
            "الهندسة المعمارية / تخطيط عمراني",
            "الهندسة المعمارية / تصميم داخلي",
            "الهندسة المعمارية / تكنولوجيا المباني",
            "الهندسة الميكانيكية",
            "هندسة الحاسوب",
            "هندسة الذكاء الاصطناعي",
            "هندسة النظم الذكية (عام)",
            "هندسة النظم الذكية / أتمتة المدن الذكية",
            "هندسة النظم الذكية / أنظمة اتصالات المدن الذكية",
            "هندسة النظم الذكية / أنظمة الطاقة الذكية",
        ]
        self._metadata = [
            {
                "record_type": "academic_program",
                "faculty": "الهندسة",
                "program": name,
                "degree_level": "bachelor",
                "canonical_id": f"eng-{index}",
            }
            for index, name in enumerate(names)
        ]

    def list_files(self):
        return [{"collection": "academic_programs", "chunks_count": 15}]

    def chunks_of(self, collection):
        assert collection == "academic_programs"
        return list(self._chunks)

    def candidate_metadata_for_chunks(self, chunks):
        index = {chunk: pos for pos, chunk in enumerate(self._chunks)}
        return [self._metadata[index[chunk]] for chunk in chunks]


class _DegreeWideStore:
    def __init__(self):
        self._chunks = ["master-a", "master-b", "master-c", "bachelor-a"]
        self._metadata = [
            {
                "record_type": "academic_program",
                "faculty": "كلية التمريض",
                "program": "القبالة",
                "degree_level": "masters",
                "canonical_id": "masters-midwifery",
            },
            {
                "record_type": "academic_program",
                "faculty": "كلية الهندسة",
                "program": "هندسة الحاسوب",
                "degree_level": "masters",
                "canonical_id": "masters-computer-engineering",
            },
            {
                "record_type": "academic_program",
                "faculty": "كلية العلوم",
                "program": "الكيمياء",
                "degree_level": "masters",
                "canonical_id": "masters-chemistry",
            },
            {
                "record_type": "academic_program",
                "faculty": "كلية الهندسة",
                "program": "الهندسة الكهربائية",
                "degree_level": "bachelor",
                "canonical_id": "bachelor-electrical-engineering",
            },
        ]

    def list_files(self):
        return [{"collection": "academic_programs", "chunks_count": 4}]

    def chunks_of(self, collection):
        assert collection == "academic_programs"
        return list(self._chunks)

    def candidate_metadata_for_chunks(self, chunks):
        index = {chunk: pos for pos, chunk in enumerate(self._chunks)}
        return [self._metadata[index[chunk]] for chunk in chunks]


def test_complete_program_set_enumerates_all_structured_rows_not_top_k():
    plan = _plan(_claim(field="programs", entity="الهندسة", answer_type="count"))
    plan.entities["degree_level"] = "bachelor"
    plan.claims[0].scope["degree_level"] = "bachelor"
    plan.expected_answer_type = "number"
    bot = SimpleNamespace(_uploaded=_FakeStore())

    chunk = _complete_program_set(bot, plan, None)

    assert chunk is not None
    assert "عدد البرامج الفريدة: 15" in chunk
    assert "هندسة الذكاء الاصطناعي" in chunk
    assert "الهندسة المعمارية / تصميم داخلي" in chunk
    # صيغة العرض صارت مجموعةً بالكلية، فالسطر مُزاح: «\n  - ».
    # الادعاء نفسه لم يتغيّر: خمسة عشر صفاً كاملة لا عيّنة top-K.
    assert chunk.count("\n  - ") == 15
    assert plan.verified_result_set["kind"] == "program_catalog"
    assert plan.verified_result_set["state_authority"] == (
        "validated_structured_result_set"
    )
    assert plan.verified_result_set["unique_count"] == 15
    assert len(plan.verified_result_set["members"]) == 15


def test_explicit_degree_wide_program_set_is_persisted_and_reused_for_count():
    claim = _claim(field="programs", entity=None, answer_type="list")
    claim.scope["degree_level"] = "masters"
    initial_plan = SimpleNamespace(
        original_question="ما تخصصات الماجستير المتاحة؟",
        claims=[claim],
        entities={"degree_level": "masters"},
        expected_answer_type="list",
        verified_result_set={},
    )
    bot = SimpleNamespace(
        index_version="index-v1",
        _uploaded=_DegreeWideStore(),
    )

    chunk = _complete_program_set(
        bot, initial_plan, {"academic_programs"}
    )

    assert chunk is not None
    assert "عدد البرامج الفريدة: 3" in chunk
    assert "الهندسة الكهربائية" not in chunk
    state = initial_plan.verified_result_set
    assert state["kind"] == "program_catalog"
    assert state["entity"] is None
    assert state["entity_kind"] is None
    assert state["filters"] == {"degree_level": "masters"}
    assert [member["faculty"] for member in state["members"]] == [
        "كلية التمريض", "كلية الهندسة", "كلية العلوم",
    ]

    prepared = {
        "verified_result_set": dict(state),
        "planning_summary": {},
        "retrieval_metadata": {"query_plan": {}},
    }
    active = _enrich_prepared_active_result_set(
        prepared,
        index_version="index-v1",
        allowed_collections={"academic_programs"},
    )
    semantic = {
        "status": "applied",
        "decision": "planned",
        "scope": "university",
        "context_mode": "followup",
        "operation": "count",
        "reference_target": "result_set",
        "reference_confidence": 0.98,
        "confidence": 0.98,
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {},
        "claims": [{
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "number",
            "confidence": 0.98,
        }],
        "needs_clarification": False,
    }
    reconciled = reconcile_semantic_slots(
        semantic,
        question="كم عددهم؟",
        recent_dialogue=[{
            "role": "user",
            "text": "ما تخصصات الماجستير المتاحة؟",
            "planning_summary": {"active_result_set": active},
        }],
    )
    slot_contract = reconciled["semantic_slot_contract"]
    reference = slot_contract["referenced_result_set"]
    assert slot_contract["result_set_binding"][
        "reference_binding_applied"
    ] is True
    assert slot_contract["result_set_binding"][
        "reference_binding_rejected_reason"
    ] is None

    followup_plan = SimpleNamespace(
        original_question="كم عددهم؟",
        claims=[SimpleNamespace(canonical_field="programs")],
        entities=dict(reconciled["entities"]),
        referenced_result_set=reference,
        result_set_diagnostics=dict(
            slot_contract["result_set_binding"]
        ),
        verified_result_set={},
    )
    resolution = _execute_bound_result_set_operation(
        bot, followup_plan, {"academic_programs"}
    )
    count_contract = _structured_answer_contract({
        "verified_result_set": dict(followup_plan.verified_result_set),
        "retrieval_metadata": {
            "query_plan": {
                "referenced_result_set": reference,
                "result_set_diagnostics": dict(
                    followup_plan.result_set_diagnostics
                ),
            }
        },
    })

    assert resolution["satisfied"] is True
    assert followup_plan.result_set_diagnostics["result_set_reused"] is True
    assert count_contract["value"] == 3


def test_degree_scoped_program_discovery_enumerates_instead_of_top_k():
    """جولة 2 — T1.

    كان هذا الاختبار يؤكد أن الاكتشاف بلا كليةٍ مسمّاة يعود ``None``، أي
    يسقط إلى استرجاع top-K. وهذا هو العطل نفسه: «ايش في تخصصات عندكم؟»
    كانت تُجاب بعيّنةٍ مبتورةٍ (بلا كلية الهندسة ولا تكنولوجيا المعلومات
    ولا الاقتصاد) تُقدَّم كأنها القائمة الكاملة. المرحلة هنا مُصرَّح بها في
    نطاق الادعاء، فالتعداد المهيكل هو الجواب الصحيح لا الامتناع.
    """
    claim = _claim(field="programs", entity=None, answer_type="list")
    claim.scope["degree_level"] = "bachelor"
    plan = SimpleNamespace(
        original_question="ما التخصصات المتاحة؟",
        claims=[claim],
        entities={"degree_level": "bachelor"},
        expected_answer_type="list",
    )

    chunk = _complete_program_set(
        SimpleNamespace(_uploaded=_DegreeWideStore()), plan, None
    )

    assert chunk is not None
    assert "المرحلة: بكالوريوس" in chunk
    # المرحلة المطلوبة وحدها: لا تتسرب صفوف الماجستير إلى قائمة البكالوريوس.
    assert "عدد البرامج الفريدة: 1" in chunk
    assert "الهندسة الكهربائية — بكالوريوس" in chunk
    assert "القبالة" not in chunk
    assert plan.verified_result_set["unique_count"] == 1


def test_fully_unscoped_program_discovery_covers_every_degree_level():
    """جولة 2 — T1: سؤالٌ بلا كلية وبلا مرحلة يغطي المراحل كلها موسومةً."""
    claim = _claim(field="programs", entity=None, answer_type="list")
    plan = SimpleNamespace(
        original_question="ايش في تخصصات عندكم في الجامعة؟",
        claims=[claim],
        entities={},
        expected_answer_type="list",
    )

    chunk = _complete_program_set(
        SimpleNamespace(_uploaded=_DegreeWideStore()), plan, None
    )

    assert chunk is not None
    assert "المرحلة: جميع المراحل" in chunk
    assert "عدد البرامج الفريدة: 4" in chunk
    assert "عدد الكليات: 3" in chunk
    # كل عنصر موسوم بمرحلته ومجموع تحت كليته.
    assert "كلية الهندسة (2):" in chunk
    assert "هندسة الحاسوب — ماجستير" in chunk
    assert "الهندسة الكهربائية — بكالوريوس" in chunk


def test_complete_set_answer_repairs_wrong_count_and_partial_list():
    complete_chunk = """[مجموعة مهيكلة كاملة|programs]
الكلية: الهندسة
المرحلة: بكالوريوس
عدد البرامج الفريدة: 3
البرامج:
- أ
- ب
- ج
المصادر المهيكلة: academic_programs"""
    prepared = {
        "chunks": [complete_chunk],
        "retrieval_metadata": {
            "query_plan": {"expected_answer_type": "number"}
        },
    }

    repaired, changed = _repair_complete_set_answer(
        "عدد البرامج هو 13 برنامجًا:\n- أ\n- ب",
        prepared=prepared,
    )

    assert changed is True
    assert "**3**" in repaired
    assert "13" not in repaired


def test_complete_set_answer_keeps_consistent_count():
    complete_chunk = """[مجموعة مهيكلة كاملة|programs]
الكلية: الهندسة
المرحلة: بكالوريوس
عدد البرامج الفريدة: 3
البرامج:
- أ
- ب
- ج"""
    prepared = {
        "chunks": [complete_chunk],
        "retrieval_metadata": {
            "query_plan": {"expected_answer_type": "number"}
        },
    }
    answer = "عدد تخصصات بكالوريوس في كلية الهندسة هو 3 تخصصات."

    repaired, changed = _repair_complete_set_answer(answer, prepared=prepared)

    assert changed is False
    assert repaired == answer


def test_complete_set_repair_does_not_replace_compound_answer():
    complete_chunk = """[مجموعة مهيكلة كاملة|programs]
الكلية: الهندسة
المرحلة: بكالوريوس
عدد البرامج الفريدة: 3
البرامج:
- أ
- ب
- ج"""
    prepared = {
        "chunks": [complete_chunk],
        "retrieval_metadata": {
            "query_plan": {
                "expected_answer_type": "number",
                "claims": [
                    {"canonical_field": "programs"},
                    {"canonical_field": "fee"},
                ],
            }
        },
    }
    answer = "عددها 13، ورسوم الساعة 20 دينارًا."

    repaired, changed = _repair_complete_set_answer(answer, prepared=prepared)

    assert changed is False
    assert repaired == answer


def test_complete_set_search_keeps_other_compound_claim_evidence():
    class FakeBot:
        def __init__(self):
            self._uploaded = _FakeStore()
            self.original_calls = 0

        def _search_claims_for_plan(self, plan, top_k, allowed_collections=None):
            self.original_calls += 1
            return ["رسوم هندسة الحاسوب: 25 دينارًا"]

    module = SimpleNamespace(IUGChatbot=FakeBot)
    install_semantic_set_contract(module)
    bot = module.IUGChatbot()
    plan = _plan(
        _claim(field="programs", entity="الهندسة", answer_type="count"),
        _claim(field="fee", entity="هندسة الحاسوب", answer_type="money"),
    )
    plan.entities["degree_level"] = "bachelor"
    for claim in plan.claims:
        claim.scope["degree_level"] = "bachelor"

    chunks = bot._search_claims_for_plan(plan, 8, None)

    assert any(chunk.startswith("[مجموعة مهيكلة كاملة|programs]") for chunk in chunks)
    assert "رسوم هندسة الحاسوب: 25 دينارًا" in chunks
    assert bot.original_calls == 1


def test_online_complete_set_answer_remains_answer_llm_output():
    class FakeBot:
        def _generate_validated_answer(
            self, prepared, question, session_id, *args, **kwargs
        ):
            return "صياغة Answer LLM كما هي", None, {
                "final_answer_origin": "llm",
                "llm_generation_count": 1,
            }

    module = SimpleNamespace(IUGChatbot=FakeBot)
    original = FakeBot._generate_validated_answer
    install_semantic_set_contract(module)

    # Complete-set integrity remains observable offline, but the online
    # contract must not replace the model's final response after generation.
    assert module.IUGChatbot._generate_validated_answer is original
