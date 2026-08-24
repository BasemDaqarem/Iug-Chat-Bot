# -*- coding: utf-8 -*-
"""Cluster-2 — ثبات متابعة القبول على الدرز الحقيقي بلا شبكة ولا مزوّد.

المحكّ هنا ليس حقنَ قراءةٍ دلاليةٍ مثالية في ``reconcile_semantic_slots``،
بل مسار التحضير الكامل كما يعمل حياً: خطةٌ حتمية ← مخططٌ دلالي مُحرَّض
بتحميلاتٍ ناقصة أو فاشلة ← ربطُ مجموعةِ الأهلية ← مُقيِّمٌ كانوني ← عقدُ
جوابٍ مهيكل ← سلامةُ الصياغة. المدونة قبولية صغيرة حقيقية تمرّ على
``evaluate_eligible_programs`` نفسها.
"""
import copy
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app import chatbot as chatbot_module
from app import config, embeddings
from app.admissions import (
    AdmissionFact,
    ELIGIBILITY_EVALUATOR_VERSION,
    ProgramEligibilityEvaluation,
    evaluate_eligible_programs,
)
from app.semantic_slot_contract import bind_fallback_result_set
from app.rag_preparation import (
    _verified_result_set_exhaustiveness_instruction,
)
from app.semantic_runtime_contract import (
    _answer_repair_policy,
    _render_eligibility_result_set,
    install_semantic_runtime_contract,
)
from app.structured_answer_integrity import (
    bounded_structured_repair,
    enforce_structured_answer_integrity,
    structured_answer_mismatches,
)

_DIM = 512


def _fake_vec(text):
    """متجه محلي حتمي (حقن كلمات ممهدة) بدل مزوّد التضمين."""
    from app.text_norm import tokenize

    vector = np.zeros(_DIM, dtype=np.float32)
    counts = {}
    for token in tokenize(str(text)):
        counts[token] = counts.get(token, 0) + 1
    for token, count in counts.items():
        index = int.from_bytes(
            hashlib.sha256(token.encode("utf-8")).digest()[:4], "big"
        ) % _DIM
        vector[index] += 1.0 + float(count)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


# ── مدونة قبولية حقيقية تُقيَّم بالمقيّم الكانوني نفسه ────────────────────

_FACTS = (
    AdmissionFact(
        faculty="الآداب", program="اللغة العربية", degree="bachelor",
        branches=("أدبي",), min_percentage=65.0,
        source="academic_programs", path="kb://arts/arabic",
        effective_year="2026",
    ),
    AdmissionFact(
        faculty="التجارة", program="إدارة الأعمال", degree="bachelor",
        branches=("أدبي", "علمي"), min_percentage=65.0,
        source="academic_programs", path="kb://trade/business",
        effective_year="2026",
    ),
    AdmissionFact(
        faculty="الهندسة", program="الهندسة المدنية", degree="bachelor",
        branches=("علمي",), min_percentage=70.0,
        source="academic_programs", path="kb://eng/civil",
        effective_year="2026",
    ),
)

_LITERARY_PROGRAMS = {"اللغة العربية", "إدارة الأعمال"}


class _EligibilityStore:
    """سطح المتجر: المقيّم الكانوني الحقيقي فوق مدونة الاختبار."""

    def evaluate_admission_discovery(
        self, *, rate, branch, degree, question,
        allowed_collections=None,
    ):
        return evaluate_eligible_programs(
            _FACTS, rate=rate, branch=branch, degree=degree,
            question=question, allowed_collections=allowed_collections,
        )

    def planning_catalog(self, allowed_collections=None):
        return []

    def list_files(self):
        return []

    def is_empty(self):
        return False

    def candidate_metadata_for_chunks(self, values):
        return [{} for _ in values]

    failed_refresh_sources = ()

    def degree_level_of(self, _chunk):
        return "bachelor"

    def chunks_of(self, _name):
        return []

    def search_all(self, *_args, **_kwargs):
        return []

    def search_all_candidates(self, *_args, **_kwargs):
        return []

    def expand_parent_chunks(self, values, **_kwargs):
        return list(values), 0

    def admission_context_lines(self, *_args, **_kwargs):
        return None

    def resolve_admission(self, *_args, **_kwargs):
        return None

    def admission_textual_support(self, _admission):
        return []

    def admission_eligibility_textual_support(self, _evaluation):
        return []


def _scientific_active_set():
    members = [
        {
            "faculty": "كلية الهندسة", "program": "الهندسة المدنية",
            "degree": "bachelor", "min_percentage": 70.0,
            "branches": ["علمي"], "effective_year": "2026",
            "sources": ["academic_programs"],
        },
        {
            "faculty": "كلية علوم الحاسوب", "program": "علوم الحاسوب",
            "degree": "bachelor", "min_percentage": 65.0,
            "branches": ["علمي"], "effective_year": "2026",
            "sources": ["academic_programs"],
        },
    ]
    return {
        "field": "programs",
        "kind": "eligible_programs",
        "state_authority": "canonical_structured_evaluator",
        "filters": {
            "rate": 92.0, "branch": "علمي", "degree_level": "bachelor",
        },
        "members": members,
        "unique_count": len(members),
        "completeness_verified": False,
        "collection_semantics": "filtered_partial_set",
        "source": "shared_eligibility_evaluator",
        "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
        "index_version": "test-index-v1",
        "access_scope_hash": "stale-scope-hash",
        "indeterminate_program_count": 1,
        "unevaluated_program_count": 1,
    }


_TURN1_USER = "معدلي 92 وفرعي علمي، ايش التخصصات الي بتناسبني؟"
_TURN3_QUESTION = "ولو فرعي أدبي ونفس المعدل 75؟"

_APPLIED_LOOKUP_PAYLOAD = json.dumps({
    "status": "applied",
    "decision": "planned",
    "scope": "university",
    "answer_mode": "rag",
    "context_mode": "followup",
    "operation": "lookup",
    "reference_target": "none",
    "reference_confidence": 0.0,
    "confidence": 0.93,
    "domains": ["admissions"],
    "requested_fields": ["admission_cutoff"],
    "entities": {"branch": "أدبي"},
    "claims": [{
        "canonical_field": "admission_cutoff",
        "entity": None,
        "answer_type": "scalar",
        "confidence": 0.9,
    }],
    "standalone_query": "مفتاح القبول للفرع الأدبي لمعدل 75",
    "needs_clarification": False,
    "unresolved_clauses": [],
}, ensure_ascii=False)


class _SeamBot:
    """أدنى سطح يحمل التحضيرَ الحقيقية فوق متجر الاختبار."""

    def __init__(self, planner_completions=None):
        self._uploaded = _EligibilityStore()
        self._planner_completions = dict(planner_completions or {})
        self.search_calls = 0

    @property
    def index_version(self):
        return "test-index-v1"

    def ensure_ready(self):
        return None

    def get_history(self, session_id):
        return []

    def _complete_llm(
        self, system, user_message, *, max_tokens=None,
        component="answer_generation", **kwargs,
    ):
        if component == "semantic_planner":
            for fragment, payload in self._planner_completions.items():
                if fragment in user_message:
                    return payload
            return json.dumps({"status": "error", "confidence": 0.1})
        raise AssertionError(
            "preparation-only seam must not generate answers"
        )

    def _search_claims_for_plan(self, *_args, **_kwargs):
        self.search_calls += 1
        return []

    def _search_all_for_question(self, *_args, **_kwargs):
        self.search_calls += 1
        return []


_SeamBot._prepare_all_files = (
    chatbot_module.IUGChatbot.__dict__["_prepare_all_files_base"]
)
_SeamBot._apply_semantic_plan = chatbot_module.IUGChatbot._apply_semantic_plan
_SeamBot._CHUNK_SOURCE_RE = chatbot_module.IUGChatbot.__dict__[
    "_CHUNK_SOURCE_RE"
]
_SeamBot._source_recency_note = (
    chatbot_module.IUGChatbot.__dict__["_source_recency_note"]
)
_SeamBot._source_metadata_fallback = (
    chatbot_module.IUGChatbot.__dict__["_source_metadata_fallback"]
)
_SeamBot._resolve_bound_result_set_operation = (
    chatbot_module.IUGChatbot.__dict__["_resolve_bound_result_set_operation"]
)
_SeamBot._metadata_filter_for_claim = staticmethod(
    chatbot_module.IUGChatbot.__dict__["_metadata_filter_for_claim"]
)
_SeamBot._is_generic_engineering_hourly_fee = staticmethod(
    chatbot_module.IUGChatbot.__dict__["_is_generic_engineering_hourly_fee"]
)


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch):
    def fake_embed_queries(questions):
        return [
            _fake_vec(str(question)).reshape(-1, 1) for question in questions
        ]

    def fake_embed_texts(texts, *, task=None, timeout=None):
        return np.vstack([_fake_vec(text) for text in texts])

    monkeypatch.setattr(embeddings, "embed_queries", fake_embed_queries)
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(config, "RERANK_ENABLED", False)
    monkeypatch.setattr(config, "SEMANTIC_RAG_ENABLED", True)
    monkeypatch.setattr(config, "API_ENV", "testing")
    monkeypatch.setattr(
        chatbot_module,
        "planner_execution_policy",
        lambda *_args, **_kwargs: {
            "call": True, "apply": True, "allow_direct": False,
        },
    )
    yield


@pytest.fixture
def seam_module(monkeypatch):
    module = SimpleNamespace(IUGChatbot=_SeamBot)
    install_semantic_runtime_contract(module)
    return module


def _history_turn(status="grounded"):
    return {
        "user": _TURN1_USER,
        "assistant": "من الدور الأول: قائمة علمية سابقة غير موثوقة هنا.",
        "status": status,
        "at": time.time(),
        "planning": {"active_result_set": _scientific_active_set()},
    }


def _state_sha(state):
    canonical = json.dumps(
        state, ensure_ascii=False, sort_keys=True, default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ── 1) تغيير الفرع ينجو من مخططين معيبين على الدرز الحقيقي ───────────────

@pytest.mark.parametrize(
    "completions",
    [
        pytest.param({}, id="planner_provider_failure"),
        pytest.param(
            {_TURN3_QUESTION: _APPLIED_LOOKUP_PAYLOAD},
            id="planner_misreads_as_cutoff_lookup",
        ),
    ],
)
def test_branch_change_recomputes_canonical_literary_set_despite_imperfect_planner(
    seam_module, completions,
):
    bot = seam_module.IUGChatbot(completions)
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION,
        "cluster2-seam",
        client_history=[_history_turn()],
    )

    state = prepared.get("verified_result_set") or {}
    assert state.get("kind") == "eligible_programs"
    filters = state.get("filters") or {}
    assert filters.get("branch") == "أدبي"
    assert float(filters.get("rate")) == 75.0
    assert filters.get("degree_level") == "bachelor"
    assert state.get("evaluator_version") == ELIGIBILITY_EVALUATOR_VERSION
    values = {
        str(record.get("value") or "")
        for record in (prepared.get("structured_answer") or {}).get(
            "member_records", []
        )
    }
    assert values == _LITERARY_PROGRAMS
    assert (prepared.get("structured_answer") or {}).get(
        "authoritative"
    ) is True

    set_chunks = [
        chunk for chunk in prepared.get("chunks") or []
        if str(chunk).startswith("[مجموعة أهلية مهيكلة|eligible_programs]")
    ]
    assert set_chunks, "the recomputed set evidence must reach the prompt"
    assert "الفرع: أدبي" in set_chunks[0]
    assert "الهندسة المدنية" not in set_chunks[0].split("البرامج:")[0]

    plan_metadata = prepared["retrieval_metadata"]["query_plan"]
    referenced = plan_metadata.get("referenced_result_set") or {}
    assert referenced.get("requires_recompute") is True
    diagnostics = plan_metadata.get("result_set_diagnostics") or {}
    assert diagnostics.get("reference_binding_applied") is True
    assert "branch" in (
        diagnostics.get("result_set_invalidated_dimensions") or []
    )


def test_failed_planner_binding_is_marked_as_deterministic_fallback(seam_module):
    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION, "cluster2-seam", client_history=[_history_turn()],
    )

    diagnostics = prepared["retrieval_metadata"]["query_plan"][
        "result_set_diagnostics"
    ]
    assert diagnostics.get("reference_binding_reason") == (
        "deterministic_constraint_fallback"
    )
    assert prepared["retrieval_metadata"].get(
        "structured_result_set_operation", {}
    ).get("satisfied") is True


def test_guest_text_only_history_recovers_list_intent_without_reusing_members(
    seam_module,
):
    text_only_history = [{
        "user": _TURN1_USER,
        "assistant": "الهندسة المدنية، هندسة الحاسوب، الطب.",
        "status": "grounded",
        "at": time.time(),
    }]

    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION,
        "guest-text-only",
        client_history=text_only_history,
    )

    state = prepared.get("verified_result_set") or {}
    assert state.get("kind") == "eligible_programs"
    assert state.get("filters") == {
        "rate": 75.0, "branch": "أدبي", "degree_level": "bachelor",
    }
    assert {
        member["program"] for member in state.get("members") or []
    } == _LITERARY_PROGRAMS
    plan_metadata = prepared["retrieval_metadata"]["query_plan"]
    assert not (plan_metadata.get("referenced_result_set") or {})
    assert (
        plan_metadata.get("result_set_diagnostics") or {}
    ).get("reference_binding_reason") == (
        "deterministic_dialogue_intent_fallback"
    )
    assert (prepared.get("structured_answer") or {}).get("binding") == (
        "standalone"
    )


def test_current_turn_explicit_slots_outrace_inherited_filters(seam_module):
    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION, "cluster2-seam", client_history=[_history_turn()],
    )

    slot_sources = (
        prepared["retrieval_metadata"].get("semantic_planner", {})
        .get("semantic_slot_contract", {})
        .get("slot_sources")
    ) or {}
    if slot_sources:
        assert slot_sources.get("rate") == "current_explicit"
        assert slot_sources.get("branch") == "current_explicit"
    entities = prepared["retrieval_metadata"]["query_plan"].get("entities") or {}
    assert entities.get("branch") == "أدبي"
    assert float(entities.get("rate")) == 75.0


# ── 2) ضبط النار: الربط الاحتياطي ضيقٌ لا يشتعل بلا إحالةٍ وقيدٍ معاً ────

def test_unbound_reference_phrasing_never_resurrects_stale_state(seam_module):
    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        "طيب اذكرلي التخصصات الي هتقبلني",
        "cluster2-seam",
        client_history=[_history_turn()],
    )

    plan_metadata = prepared["retrieval_metadata"]["query_plan"]
    # الربط الاحتياطي ضيقٌ عمداً: هذه الصياغة بلا نمط إحالةٍ عالي الدقة
    # فلا يرتبط بمرجع المجموعة من تلقاء نفسه.
    assert not (plan_metadata.get("referenced_result_set") or {})


def _turn4_history(literary_summary):
    return [
        _history_turn(),
        {
            "user": _TURN3_QUESTION,
            "assistant": "قائمة الأدبي المُعاد حسابها.",
            "status": "grounded",
            "at": time.time(),
            "planning": literary_summary,
        },
    ]


@pytest.mark.parametrize(
    "completions",
    [
        pytest.param({}, id="planner_provider_failure"),
        pytest.param(
            {
                "طيب اذكرلي التخصصات الي هتقبلني": json.dumps({
                    "status": "applied",
                    "decision": "planned",
                    "context_mode": "followup",
                    "operation": "list",
                    "reference_target": "result_set",
                    "reference_confidence": 0.98,
                    "confidence": 0.98,
                    "domains": ["programs", "admissions"],
                    "requested_fields": ["programs"],
                    "entities": {},
                    "claims": [{
                        "canonical_field": "programs",
                        "entity": None,
                        "answer_type": "list",
                        "confidence": 0.98,
                    }],
                    "needs_clarification": False,
                }, ensure_ascii=False),
            },
            id="planner_references_result_set",
        ),
    ],
)
def test_successful_branch_change_repairs_the_followup_chain(
    seam_module, completions,
):
    """سلسلة حقيقية: دورُ الفرع الناجح يزرع مجموعةً أدبية صالحة، فيورثها
    سؤالُ المتابعة عبر تخطيط الدور المخزَّن — لا عبر إحياء حالةٍ قديمة."""
    fixed_bot = seam_module.IUGChatbot({})
    turn3_prepared = fixed_bot._prepare_all_files(
        _TURN3_QUESTION, "cluster2-seam", client_history=[_history_turn()],
    )
    literary_summary = dict(turn3_prepared.get("planning_summary") or {})
    literary_summary["active_result_set"] = dict(
        turn3_prepared["verified_result_set"]
    )

    bot = seam_module.IUGChatbot(completions)
    prepared = bot._prepare_all_files(
        "طيب اذكرلي التخصصات الي هتقبلني",
        "cluster2-seam",
        client_history=_turn4_history(literary_summary),
    )

    state = prepared.get("verified_result_set") or {}
    assert state.get("kind") == "eligible_programs"
    filters = state.get("filters") or {}
    assert filters.get("branch") == "أدبي"
    assert float(filters.get("rate")) == 75.0
    contract = prepared.get("structured_answer") or {}
    if contract:
        values = {
            str(record.get("value") or "")
            for record in contract.get("member_records") or []
        }
        assert values == _LITERARY_PROGRAMS
        assert contract.get("authoritative") is True
    else:
        set_chunks = [
            chunk for chunk in prepared.get("chunks") or []
            if str(chunk).startswith(
                "[مجموعة أهلية مهيكلة|eligible_programs]"
            )
        ]
        assert set_chunks
        assert "الفرع: أدبي" in set_chunks[0]


def test_fallback_does_not_fire_on_invalid_active_state(seam_module):
    broken_turn = _history_turn()
    broken = broken_turn["planning"]["active_result_set"]
    broken.pop("members")
    broken.pop("unique_count")
    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION, "cluster2-seam", client_history=[broken_turn],
    )

    plan_metadata = prepared["retrieval_metadata"]["query_plan"]
    assert not (plan_metadata.get("referenced_result_set") or {})


def test_bind_fallback_helper_is_pure_and_narrow():
    plan = SimpleNamespace(referenced_result_set={}, entities={}, domains=[
        "admissions"
    ], claims=[], result_set_diagnostics={})
    dialogue = [{
        "role": "user",
        "text": _TURN1_USER,
        "planning_summary": {
            "active_result_set": _scientific_active_set(),
        },
    }]

    assert bind_fallback_result_set(
        plan, question="طيب اذكرلي التخصصات الي هتقبلني",
        recent_dialogue=dialogue,
    ) is False

    assert bind_fallback_result_set(
        plan, question=_TURN3_QUESTION,
        recent_dialogue=[{"role": "assistant", "text": "ولا شيء"}],
    ) is False

    assert bind_fallback_result_set(
        plan, question=_TURN3_QUESTION, recent_dialogue=dialogue,
    ) is True
    assert plan.referenced_result_set["requires_recompute"] is True
    assert plan.referenced_result_set["operation"] == "list"
    assert plan.entities["branch"] == "أدبي"
    assert plan.entities["rate"] == 75.0
    assert any(
        getattr(claim, "canonical_field", "") == "programs"
        for claim in plan.claims
    )


# ── 3) تكرار العضوية عند حدود المقيّم ────────────────────────────────────

def _evaluation(faculty, program, year):
    return ProgramEligibilityEvaluation(
        faculty=faculty, program=program, degree="bachelor",
        effective_year=year,
        constraints={
            "rate": {"required_value": 70.0, "comparison": ">="},
            "branch": {"accepted_values": ["علمي"]},
        },
        final_eligible=True, evidence_state="CONCLUSIVE",
        sources=("academic_programs",),
    )


def test_duplicate_canonical_members_are_collapsed_at_the_boundary():
    from app.admissions import _dedupe_eligibility_members

    duplicated = [
        _evaluation("الهندسة", "الهندسة المدنية", "2025"),
        _evaluation("الهندسة", "الهندسة المدنية", "2026"),
        _evaluation("الهندسة", "هندسة الحاسوب", "2026"),
        _evaluation("العلوم", "الهندسة المدنية", "2026"),
    ]

    members, dropped = _dedupe_eligibility_members(duplicated)

    assert dropped == 1
    assert len(members) == 3
    civil = [
        item for item in members
        if item.program == "الهندسة المدنية"
        and item.faculty == "الهندسة"
    ]
    assert len(civil) == 1
    assert civil[0].effective_year == "2026"


# ── 4) سلامة قائمة مهيكلة: طرحٌ محدود فقط ────────────────────────────────

def _list_contract():
    return {
        "authoritative": True,
        "operation": "list",
        "unique_count": 2,
        "completeness_verified": False,
        "filters": {
            "rate": 75.0, "branch": "أدبي", "degree_level": "bachelor",
        },
        "values": ["اللغة العربية", "إدارة الأعمال"],
        "member_records": [
            {"value": "اللغة العربية", "context": "كلية الآداب"},
            {"value": "إدارة الأعمال", "context": "كلية التجارة"},
        ],
    }


_VIOLATING_ANSWER = "\n".join([
    "الفرع: علمي – معدل 80%",
    "التخصصات المؤهلة:",
    "- اللغة العربية",
    "- اللغة العربية",
    "قد يتطلب القبول اختبار قدرات بنسبة 80%.",
    "غير متاحة: الهندسة المدنية، الذكاء الاصطناعي",
])


def test_list_mismatch_detection_names_every_violation_class():
    reasons = structured_answer_mismatches(
        _VIOLATING_ANSWER, _list_contract(),
    )

    assert "authoritative_member_duplicated" in reasons
    assert "stale_constraint_header" in reasons
    assert "unsolicited_exclusion_content" in reasons
    assert "unverifiable_numeric_claims" in reasons


def test_list_repair_is_subtractive_and_appends_only_missing_facts():
    answer, integrity = enforce_structured_answer_integrity(
        _VIOLATING_ANSWER, _list_contract(),
    )

    assert integrity["matched"] is False
    assert integrity["handling"] == "bounded_structured_repair"
    assert "علمي" not in answer
    assert "80" not in answer
    assert answer.count("- اللغة العربية") == 1
    assert "- إدارة الأعمال" in answer
    assert "غير متاحة" not in answer
    assert "اختبار قدرات" not in answer
    # نصُّ النموذج الباقي محفوظ لا مستبدل بقالب جاهز.
    assert "التخصصات المؤهلة:" in answer


def test_correct_structured_list_passes_through_byte_for_byte():
    good_answer = "\n".join([
        "بناءً على معدلك 75% وفرعك الأدبي، التخصصات المؤهلة:",
        "- اللغة العربية | كلية الآداب | الحد الأدنى: 65%",
        "- إدارة الأعمال | كلية التجارة | الحد الأدنى: 65%",
    ])
    contract = _list_contract()

    answer, integrity = enforce_structured_answer_integrity(
        good_answer, contract,
    )

    assert integrity["matched"] is True
    assert integrity["handling"] == "accepted_llm_verbalization"
    assert answer == good_answer


# ── 5) سلوك الموجّه: لا قسم استبعادٍ تلقائي، والصراحة عند السؤال الصريح ──

def test_shortfall_prompt_no_longer_mandates_excluded_section(seam_module):
    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION, "cluster2-seam", client_history=[_history_turn()],
    )

    system = str(prepared.get("system") or "")
    assert "أضف قسماً منفصلاً بعنوان" not in system
    assert "الاستبعاد الصامت يخفي عنه نصف الجواب" not in system


def test_structured_list_instruction_tightens_authority(seam_module):
    bot = seam_module.IUGChatbot({})
    prepared = bot._prepare_all_files(
        _TURN3_QUESTION, "cluster2-seam", client_history=[_history_turn()],
    )

    system = str(prepared.get("system") or "")
    assert "هذا العقد ناتج من حالة مجموعة مهيكلة متحققة" in system
    assert "لا تُلحق أقساماً أخرى" in system


def test_render_shows_counts_not_names_for_uncertain_programs():
    state = {
        "kind": "eligible_programs",
        "field": "programs",
        "filters": {"rate": 75.0, "branch": "أدبي", "degree_level": "bachelor"},
        "evaluator_version": ELIGIBILITY_EVALUATOR_VERSION,
        "strategy": "shared_admission_constraint_evaluator",
        "completeness_verified": False,
        "members": [{
            "faculty": "كلية الآداب", "program": "اللغة العربية",
            "min_percentage": 65.0, "branches": ["أدبي"],
            "effective_year": "2026", "sources": [],
        }],
        "indeterminate_programs": ["برنامج س", "برنامج ص"],
        "unevaluated_programs": ["برنامج ع"],
    }

    rendered = _render_eligibility_result_set(state)

    assert "اكتمال المجموعة: غير مكتملة" in rendered
    assert "برنامج س" not in rendered
    assert "برنامج ع" not in rendered
    assert ": 2" in rendered
    assert "لا تسردها" in rendered


def test_explicit_exhaustiveness_stays_truthful_about_incompleteness():
    plan = SimpleNamespace(
        referenced_result_set={
            "field": "programs",
            "kind": "eligible_programs",
            "operation": "exhaustiveness",
        },
        verified_result_set={
            "kind": "eligible_programs",
            "unique_count": 5,
            "completeness_verified": False,
            "indeterminate_program_count": 2,
            "unevaluated_program_count": 1,
        },
    )

    instruction = _verified_result_set_exhaustiveness_instruction(plan, [])

    assert instruction is not None
    assert "5" in instruction
    assert "غير محسوم" in instruction
    assert "مؤكّد الأهلية" in instruction.replace("تخصصًا مؤكد الأهلية", "")
    assert "لا يجوز الجزم" in instruction


# ── 6) سياسة التنظيف المحدود: استبعادٌ صريح ومركّب لا يُمسّا ─────────────

def _policy_contract(policy):
    contract = _list_contract()
    contract["repair_policy"] = policy
    return contract


def test_policy_flags_explicit_exclusion_request():
    prepared = {
        "retrieval_metadata": {
            "conversation_question": "شو التخصصات غير المتاحة ولماذا؟",
            "query_plan": {"claims": [{"canonical_field": "programs"}]},
        },
    }

    policy = _answer_repair_policy(prepared, "list")

    assert policy["explicit_exclusion_requested"] is True
    assert policy["member_only"] is False


def test_policy_flags_multi_part_and_foreign_fields():
    prepared = {
        "retrieval_metadata": {
            "conversation_question": "كم رسوم كلية الطب للساعة؟",
            "query_plan": {"claims": [
                {"canonical_field": "programs"},
                {"canonical_field": "fee"},
            ]},
        },
    }

    policy = _answer_repair_policy(prepared, "list")

    assert policy["multi_part"] is True
    assert policy["member_only"] is False
    assert "fee" in policy["extra_fields"]


def test_pure_membership_list_keeps_strict_default():
    prepared = {
        "retrieval_metadata": {
            "conversation_question": "ايش التخصصات الي بتناسبني؟",
            "query_plan": {"claims": [{"canonical_field": "programs"}]},
        },
    }

    policy = _answer_repair_policy(prepared, "list")

    assert policy == {
        "member_only": True,
        "explicit_exclusion_requested": False,
        "multi_part": False,
        "extra_fields": [],
    }


def test_unavailable_explanation_survives_when_user_asked_for_it():
    answer = "\n".join([
        "الفرع: علمي – معدل 75%",
        "- اللغة العربية | كلية الآداب | الحد الأدنى: 65%",
        "غير متاح عليك الهندسة المدنية لأن مفتاحها 70% وللعلمي فقط.",
    ])
    contract = _policy_contract({
        "member_only": False,
        "explicit_exclusion_requested": True,
        "multi_part": False,
    })

    repaired, integrity = enforce_structured_answer_integrity(
        answer, contract,
    )

    assert integrity["handling"] == "bounded_structured_repair"
    # رأس القيود القديم مخالفةٌ عقدية تُطرح دائماً…
    assert "الفرع: علمي" not in repaired
    # …أما شرحُ الاستبعاد المطلوب صراحةً فيُحفظ مع رقمه المُسنَد.
    assert "غير متاح عليك الهندسة المدنية" in repaired
    assert "70%" in repaired
    assert "- إدارة الأعمال" in repaired


def test_requested_unavailable_bullet_is_not_treated_as_a_list_member():
    answer = "\n".join([
        "- اللغة العربية | كلية الآداب",
        "- غير متاح: الهندسة المدنية؛ لأنها تقبل الفرع العلمي فقط.",
    ])
    contract = _policy_contract({
        "member_only": False,
        "explicit_exclusion_requested": True,
        "multi_part": False,
    })

    repaired, integrity = enforce_structured_answer_integrity(
        answer, contract,
    )

    assert "غير متاح: الهندسة المدنية" in repaired
    assert "- إدارة الأعمال" in repaired
    assert "non_authoritative_list_members_added" not in (
        integrity.get("mismatch_reasons") or []
    )


def test_unbulleted_faculty_rows_drop_near_duplicate_before_append():
    answer = "\n".join([
        "كلية الآداب – اللغة العريية",  # corrupted member spelling
        "كلية التجارة – إدارة الأعمال",
    ])
    contract = _policy_contract({
        "member_only": True,
        "explicit_exclusion_requested": False,
        "multi_part": False,
    })

    repaired, integrity = enforce_structured_answer_integrity(
        answer, contract,
    )

    assert integrity["matched"] is False
    assert "كلية الآداب – اللغة العريية" not in repaired
    assert repaired.count("اللغة العربية") == 1
    assert repaired.count("إدارة الأعمال") == 1


def test_corrupted_faculty_context_is_removed_before_member_append():
    answer = "\n".join([
        "كلية الآداب – اللغة العربية",
        "كلية trade – إدارة الأعمال",
    ])
    contract = _policy_contract({
        "member_only": True,
        "explicit_exclusion_requested": False,
        "multi_part": False,
    })

    repaired, integrity = enforce_structured_answer_integrity(
        answer, contract,
    )

    assert "authoritative_member_context_changed" in (
        integrity.get("mismatch_reasons") or []
    )
    assert "كلية trade" not in repaired
    assert repaired.count("إدارة الأعمال") == 1


def test_specialized_typo_cannot_satisfy_shorter_parent_program():
    contract = _policy_contract({
        "member_only": True,
        "explicit_exclusion_requested": False,
        "multi_part": False,
    })
    contract["values"] = ["الصحافة والإعلام", "الصحافة والإعلام / صحافة"]
    contract["member_records"] = [
        {"value": "الصحافة والإعلام", "context": "كلية الآداب"},
        {"value": "الصحافة والإعلام / صحافة", "context": "كلية الآداب"},
    ]

    repaired, integrity = enforce_structured_answer_integrity(
        "كلية الآداب – الصحافة والإعلام / صحفة", contract,
    )

    assert integrity["matched"] is False
    assert "صحفة" not in repaired
    assert repaired.count("الصحافة والإعلام") == 2


def test_unsolicited_exclusion_tail_still_removed_on_pure_member_list():
    contract = _policy_contract({
        "member_only": True,
        "explicit_exclusion_requested": False,
        "multi_part": False,
    })

    repaired, integrity = enforce_structured_answer_integrity(
        _VIOLATING_ANSWER, contract,
    )

    assert integrity["matched"] is False
    assert "unsolicited_exclusion_content" in (
        integrity.get("mismatch_reasons") or []
    )
    assert "غير متاحة" not in repaired


def test_grounded_multi_part_numbers_are_not_stripped():
    answer = "\n".join([
        "الفرع: علمي – معدل 80%",
        "- اللغة العربية | كلية الآداب | الحد الأدنى: 65%",
        "- إدارة الأعمال | كلية التجارة | الحد الأدنى: 65%",
        "للسنة 2026 رسم الساعة 250 ديناراً ومفتاح القبول 65%.",
    ])
    contract = _policy_contract({
        "member_only": False,
        "explicit_exclusion_requested": False,
        "multi_part": True,
    })

    repaired, integrity = enforce_structured_answer_integrity(
        answer, contract,
    )

    assert integrity["handling"] == "bounded_structured_repair"
    assert "2026" in repaired
    assert "250" in repaired
    assert "65%" in repaired
    # المخالفة العقدية الوحيدة هنا هي الرأس القديم.
    assert "unverifiable_numeric_claims" not in (
        integrity.get("mismatch_reasons") or []
    )
    assert "الفرع: علمي" not in repaired


def test_invented_requirement_prose_removed_only_on_pure_member_lists():
    contract = _policy_contract({
        "member_only": True,
        "explicit_exclusion_requested": False,
        "multi_part": False,
    })
    answer = "\n".join([
        "- اللغة العربية",
        "- إدارة الأعمال",
        "قد يتطلب القبول اختبار قدرات بنسبة 80%.",
    ])

    reasons = structured_answer_mismatches(answer, contract)

    assert "unverifiable_numeric_claims" in reasons


def test_correct_list_wording_with_policy_passes_byte_for_byte():
    good_answer = "\n".join([
        "بناءً على معدلك 75% وفرعك الأدبي، التخصصات المؤهلة:",
        "- اللغة العربية | كلية الآداب | الحد الأدنى: 65%",
        "- إدارة الأعمال | كلية التجارة | الحد الأدنى: 65%",
    ])
    for policy in (
        {"member_only": True, "explicit_exclusion_requested": False,
         "multi_part": False},
        {"member_only": False, "explicit_exclusion_requested": True,
         "multi_part": False},
        {"member_only": False, "explicit_exclusion_requested": False,
         "multi_part": True},
    ):
        answer, integrity = enforce_structured_answer_integrity(
            good_answer, _policy_contract(policy),
        )
        assert integrity["matched"] is True, policy
        assert answer == good_answer, policy


# ── 7) ثبات حتمي حقيقي: نفس السؤال = نفس الحالة البنيوية ─────────────────

_SELF_CONTAINED_Q = (
    "معدلي 75 وفرعي أدبي، ايش التخصصات الي بتناسبني بالبكالوريوس؟"
)
_UNRELATED_Q = "كم رسوم كلية الطب للساعة الواحدة؟"

# مخططٌ يقرأ السؤال المكتفي cutoff-only: نطاق admissions وحده وادعاء
# مفاتيحٍ بلا programs — بالضبط التذبذب الذي يجب أن يزيله الإصلاح الحتمي.
_CUTOFF_ONLY_MISREAD_PAYLOAD = json.dumps({
    "status": "applied",
    "decision": "planned",
    "scope": "university",
    "answer_mode": "rag",
    "context_mode": "independent",
    "operation": "lookup",
    "reference_target": "none",
    "reference_confidence": 0.0,
    "confidence": 0.94,
    "domains": ["admissions"],
    "requested_fields": ["admission_cutoff"],
    "entities": {"rate": 75.0, "branch": "أدبي"},
    "claims": [{
        "canonical_field": "admission_cutoff",
        "entity": None,
        "answer_type": "scalar",
        "confidence": 0.9,
    }],
    "standalone_query": "مفتاح القبول للفرع الأدبي لمعدل 75",
    "needs_clarification": False,
    "unresolved_clauses": [],
}, ensure_ascii=False)


def _structured_invariants(prepared):
    """الثوابت الخمسة بلا أي اعتمادٍ على نثر النموذج.

    ``state_sha`` يُبنى من المدخلات نفسها التي يبني بها العقد
    ``result_set_sha256`` — فيجب أن يطابقه على كل دورٍ يحمل عقداً.
    """
    state = prepared.get("verified_result_set") or {}
    members = [
        (
            str(member.get("faculty") or ""),
            str(member.get("program") or ""),
        )
        for member in state.get("members") or []
    ]
    fingerprint_payload = {
        "kind": state.get("kind"),
        "field": state.get("field"),
        "filters": dict(state.get("filters") or {}),
        "members": [
            {"value": program, "context": faculty}
            for faculty, program in members
        ],
        "index_version": state.get("index_version"),
        "access_scope_hash": state.get("access_scope_hash"),
    }
    contract = prepared.get("structured_answer") or {}
    return {
        "filters": dict(state.get("filters") or {}),
        "state_sha": hashlib.sha256(
            json.dumps(
                fingerprint_payload, ensure_ascii=False, sort_keys=True
            ).encode("utf-8")
        ).hexdigest(),
        "member_order": json.dumps(members, ensure_ascii=False),
        "unique_count": state.get("unique_count"),
        "evaluator_version": state.get("evaluator_version"),
        "contract_sha": contract.get("result_set_sha256"),
        "contract_authoritative": (
            contract.get("authoritative") is True
        ),
        "referenced_bound": bool(
            (prepared["retrieval_metadata"].get("query_plan") or {}).get(
                "referenced_result_set"
            )
        ),
    }


@pytest.mark.parametrize(
    "completions",
    [
        pytest.param({}, id="planner_provider_failure"),
        pytest.param(
            {_SELF_CONTAINED_Q: _CUTOFF_ONLY_MISREAD_PAYLOAD},
            id="planner_misreads_as_cutoff_only",
        ),
    ],
)
def test_self_contained_question_is_stable_across_fresh_bots(
    seam_module, completions,
):
    baseline = None
    for attempt in range(2):  # كل محاولة bot جديداً كلياً وبلا أي تاريخ
        bot = seam_module.IUGChatbot(dict(completions))
        prepared = bot._prepare_all_files(
            _SELF_CONTAINED_Q,
            f"fresh-{attempt}",
            client_history=[],
        )
        state = prepared.get("verified_result_set") or {}
        assert state.get("kind") == "eligible_programs"
        invariants = _structured_invariants(prepared)
        assert invariants["filters"] == {
            "rate": 75.0, "branch": "أدبي", "degree_level": "bachelor",
        }
        assert invariants["unique_count"] == len(state.get("members") or [])
        assert invariants["unique_count"] > 0
        values = {
            program for _, program in json.loads(invariants["member_order"])
        }
        assert values == _LITERARY_PROGRAMS
        assert invariants["evaluator_version"] == ELIGIBILITY_EVALUATOR_VERSION
        # عقدٌ سلطوي كامل حتى بلا أي إحالةٍ إلى مجموعةٍ سابقة.
        assert invariants["referenced_bound"] is False
        assert invariants["contract_authoritative"] is True
        assert invariants["contract_sha"]
        # بصمةُ الحالة وبصمةُ العقد من المدخلات نفسها: تطابقُهما حارسٌ
        # ضد أي انزياح بين النقل والعقد.
        assert invariants["state_sha"] == invariants["contract_sha"]
        if baseline is None:
            baseline = invariants
        else:
            assert invariants == baseline


@pytest.mark.parametrize(
    "completions",
    [
        pytest.param({}, id="planner_provider_failure"),
        pytest.param(
            {_SELF_CONTAINED_Q: _CUTOFF_ONLY_MISREAD_PAYLOAD},
            id="planner_misreads_as_cutoff_only",
        ),
    ],
)
def test_self_contained_question_wins_after_conflicting_prior_dialogue(
    seam_module, completions,
):
    conflicting_history = [
        _history_turn(),                       # مجموعة علمي/92 متعارضة
        {                                       # دور unrelated مادي
            "user": _UNRELATED_Q,
            "assistant": "رسوم الساعة لكلية الطب موثقة في أدلة الرسوم.",
            "status": "grounded",
            "at": time.time(),
            "planning": {},
        },
    ]

    fresh_bot = seam_module.IUGChatbot({})
    baseline = _structured_invariants(fresh_bot._prepare_all_files(
        _SELF_CONTAINED_Q,
        "fresh-baseline",
        client_history=[],
    ))

    bot = seam_module.IUGChatbot(dict(completions))
    prepared = bot._prepare_all_files(
        _SELF_CONTAINED_Q,
        "after-conflict",
        client_history=conflicting_history,
    )
    invariants = _structured_invariants(prepared)

    assert invariants["filters"] == {
        "rate": 75.0, "branch": "أدبي", "degree_level": "bachelor",
    }
    assert invariants["referenced_bound"] is False
    assert invariants["contract_authoritative"] is True
    assert invariants["contract_sha"]
    assert invariants["state_sha"] == baseline["state_sha"]
    assert invariants["member_order"] == baseline["member_order"]
    assert invariants["unique_count"] == baseline["unique_count"]
    assert invariants["evaluator_version"] == baseline["evaluator_version"]
    entities = (
        prepared["retrieval_metadata"]["query_plan"].get("entities") or {}
    )
    assert entities.get("branch") == "أدبي"
    assert float(entities.get("rate")) == 75.0


@pytest.mark.parametrize(
    "completions",
    [
        pytest.param({}, id="planner_provider_failure"),
        pytest.param(
            {_SELF_CONTAINED_Q: _CUTOFF_ONLY_MISREAD_PAYLOAD},
            id="planner_misreads_as_cutoff_only",
        ),
    ],
)
def test_cold_and_warm_cache_states_produce_identical_structured_state(
    seam_module, completions, monkeypatch,
):
    embed_calls = []
    fake_embed_queries = embeddings.embed_queries

    def counting_embed_queries(questions):
        embed_calls.append(len(list(questions)))
        return fake_embed_queries(questions)

    monkeypatch.setattr(embeddings, "embed_queries", counting_embed_queries)

    def run_once():
        bot = seam_module.IUGChatbot(dict(completions))
        return _structured_invariants(bot._prepare_all_files(
            _SELF_CONTAINED_Q,
            f"cache-{time.time_ns()}",
            client_history=[],
        ))

    embeddings.reset_query_cache()
    try:
        from app.semantic_rag import _TURN_PLAN_CACHE

        _TURN_PLAN_CACHE.clear()
    except Exception:
        pass
    cold = run_once()
    warm = run_once()  # بلا تصفير: خزائن الاستعلام وخطط الأدوار دافئة

    assert cold["contract_sha"], "self-contained list must carry a contract"
    assert cold == warm
    # الحقيقة المرصودة لا ادّعاء: المقيّم الكانوني يتخطى التضمين كلياً
    # في هذا المسار، فلا نزعم إصابةَ كاشٍ لم تقع؛ أي تغييرٍ مستقبليّ في
    # ذلك سيكشفه عدّاد التضمين هذا قبل أن يُفترض.
    assert sum(embed_calls) == 0


def test_imperfect_planner_followups_stay_stable_across_fresh_bots(seam_module):
    runs = []
    for completions in ({}, {_TURN3_QUESTION: _APPLIED_LOOKUP_PAYLOAD}):
        bot = seam_module.IUGChatbot(dict(completions))
        prepared = bot._prepare_all_files(
            _TURN3_QUESTION,
            f"fresh-imperfect-{time.time_ns()}",
            client_history=[copy.deepcopy(_history_turn())],
        )
        contract = prepared.get("structured_answer") or {}
        assert contract.get("authoritative") is True
        runs.append(json.dumps({
            "sha": contract.get("result_set_sha256"),
            "order": [
                record.get("value")
                for record in contract.get("member_records") or []
            ],
            "count": contract.get("unique_count"),
        }, ensure_ascii=False))

    assert len(set(runs)) == 1
