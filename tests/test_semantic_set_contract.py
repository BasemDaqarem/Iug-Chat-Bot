from types import SimpleNamespace

from app.conversation_frame import ClaimRequirement, ConversationFrame, QueryPlan
from app.semantic_set_contract import (
    _active_set_from_summary,
    _complete_program_set,
    _reconcile_plan,
    _repair_complete_set_answer,
    install_semantic_set_contract,
)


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
    assert chunk.count("\n- ") == 15
    assert plan.verified_result_set["kind"] == "program_catalog"
    assert plan.verified_result_set["state_authority"] == (
        "validated_structured_result_set"
    )
    assert plan.verified_result_set["unique_count"] == 15
    assert len(plan.verified_result_set["members"]) == 15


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
