"""ثوابت cluster-2: بقاء الحقول الصريحة + بوابة المبالغ المالية.

السيناريو الإنتاجي الأصلي:
  ١. «ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وغيره؟» — القراءة الحتمية
     رصدت fee/admission_cutoff من نص الدور الحالي، ثم قراءةٌ دلالية مغلقة
     عمّمتها إلى programs/general فمحتها. الثابت: طلبٌ صريح في الدور الحالي
     لا يمحوه إغلاق دلالي.
  ٢. «كم سعر ساعته؟» — جاء الجواب بمبلغ «8 دينار» لا تسنده أدلة التحقق،
     والاكتشاف كان استشارياً فسُلِّم للمستخدم. الثابت: مبلغ مالي غير مسند
     يستحق محاولة تصحيح واحدة ووسم الدور إن بقي.

الاختبارات هنا تثبت خصائص معمارية (بصيَغٍ وأكيانٍ متبدّلة) لا أمثلة محفوظة.
"""

import pytest

from app import answer_check, config
from app.answer_generation import generate_validated_answer
from app.evidence_contract import _structured_fee_matches_entity
from app.semantic_slot_contract import (
    _apply_field_authority,
    reconcile_semantic_slots,
)
from app.sessions import TurnStatus


# ── أدوات مشتركة ─────────────────────────────────────────────────────────────

def _det_claim(field, *, answer_type="text", entity="برنامج الهندسة"):
    return {
        "claim_id": f"det_{field}",
        "surface_text": field,
        "canonical_field": field,
        "entity": entity,
        "scope": {"degree_level": None, "branch": None, "rate": None,
                  "transfer_scope": None},
        "answer_type": answer_type,
        "time_state": "indexed",
        "retrieval_query": f"{entity} {field}",
        "confidence": 1.0,
    }


def _semantic(**overrides):
    semantic = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "confidence": 0.9,
        "context_mode": "followup",
        "operation": "explain",
        "standalone_query": "برامج الكلية الهندسية",
        "needs_clarification": False,
        "unresolved_clauses": [],
        "comparison_entities": [],
        "entities": {},
        "requested_fields": ["programs"],
        "domains": ["programs"],
        "claims": [{
            "surface_text": "برامج الكلية",
            "canonical_field": "programs",
            "entity": None,
            "answer_type": "explain",
            "refined_query": "برامج الكلية الهندسية",
            "confidence": 0.99,
        }],
    }
    semantic.update(overrides)
    return semantic


def _raw_model(**overrides):
    raw = _semantic()
    raw["confidence"] = 0.99
    raw.update(overrides)
    return raw


def _close(semantic, question, det_claims=(), raw_overrides=None):
    plan = {"claims": list(det_claims)} if det_claims is not None else None
    raw = _raw_model(**(raw_overrides or {}))
    result = _apply_field_authority(
        semantic, raw_model=raw, question=question,
        deterministic_plan=plan,
    )
    return result


# ── ١) بقاء الحقول الصريحة عبر الإغلاق الدلالي ───────────────────────────────

@pytest.mark.parametrize("question,det_fields,marker_fields", [
    # الصيغة الأصلية: سعر + معدل
    ("ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وغيره؟",
     ["fee", "admission_cutoff"], ["fee", "admission_cutoff"]),
    # صياغة أخرى بكيان مختلف: شروط + رسوم
    ("شو متطلبات القبول في التمريض وشحال رسوم الساعة؟",
     ["requirements", "fee"], ["requirements", "fee"]),
    # صيغة ثالثة: معدل القبول وحده
    ("كم الحد الأدنى لمعدل قبول طب الأسنان؟",
     ["admission_cutoff"], ["admission_cutoff"]),
])
def test_explicit_current_turn_fields_survive_semantic_closure(
    question, det_fields, marker_fields,
):
    answer_types = {
        "fee": "numeric_fee",
        "admission_cutoff": "admission_threshold",
        "requirements": "ordered_steps",
    }
    det_claims = [
        _det_claim(field, answer_type=answer_types.get(field, "text"))
        for field in det_fields
    ]
    semantic = _semantic()
    result = _close(semantic, question, det_claims)

    assert result["closure_applied"] is True
    assert result["closure_reason"] == "validated_raw_semantic_decision"
    # معنى اللغة للنموذج يبقى سليماً…
    assert semantic["operation"] == "explain"
    assert "programs" in semantic["requested_fields"]
    # …لكن الطلب الصريح للدور الحالي لا يُمحى.
    for field in marker_fields:
        assert field in semantic["requested_fields"]
    claim_fields = {c["canonical_field"] for c in semantic["claims"]}
    for field in marker_fields:
        assert field in claim_fields
    # الاتساق: كل حقل مطلوب له ادعاء مسند (لا حالة هجينة).
    assert set(semantic["requested_fields"]) <= claim_fields


def test_closure_restoration_records_current_explicit_provenance():
    semantic = _semantic()
    _close(
        semantic,
        "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وغيره؟",
        [_det_claim("fee"), _det_claim("admission_cutoff")],
    )
    restored = [
        item for item in semantic.get("semantic_overrides", [])
        if item["source"] == "current_explicit" and item["applied"]
    ]
    restored_fields = {
        str(item["field"]).rsplit(".", 1)[-1] for item in restored
    }
    assert {"fee", "admission_cutoff"} <= restored_fields


def test_restored_compound_request_becomes_multipart_not_explain():
    semantic = _semantic()
    _close(
        semantic,
        "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وغيره؟",
        [_det_claim("fee"), _det_claim("admission_cutoff")],
    )
    assert semantic["expected_answer_type"] == "multipart"


def test_no_surface_markers_means_no_restoration():
    """إحالة/متابعة بلا طلب صريح جديد: لا شيء يُسترجع من التاريخ."""
    semantic = _semantic()
    _close(semantic, "وين باقي التخصصات؟", [_det_claim("fee")])
    assert semantic["requested_fields"] == ["programs"]


def test_markers_without_deterministic_claims_means_no_restoration():
    """المؤشر وحده لا يكفي — يلزم ادعاء حتمي حلّله هذا الدور نفسه."""
    semantic = _semantic()
    _close(semantic, "وكم سعر ساعتها؟", [])
    assert semantic["requested_fields"] == ["programs"]


def test_salvage_path_also_preserves_explicit_fields():
    """مسار الإنقاذ (بلا إغلاق) لا يمحو الطلب الصريح أيضاً."""
    question = "شو متطلبات القبول في التمريض وكمن سعر الساعة؟"
    semantic = _semantic()
    # إدخال بلا standalone_query يُسقط القراءة الخام والمطبَّعة معاً فيصل
    # المسار إلى الإنقاذ.
    semantic.pop("standalone_query")
    raw = {
        "decision": "planned",
        "scope": "university",
        "answer_mode": "rag",
        "confidence": 0.99,
        "context_mode": "followup",
        "operation": "lookup",
        "standalone_query": "متطلبات ورسوم التمريض",
        "needs_clarification": False,
        "unresolved_clauses": [],
        # «general» بلا ادعاء = خرق اتساق القراءة الخام.
        "requested_fields": ["programs", "general"],
        "domains": ["programs", "general"],
        "claims": [{
            "surface_text": "برامج", "canonical_field": "programs",
            "entity": None, "answer_type": "list",
            "refined_query": "برامج", "confidence": 0.99,
        }],
        "entities": {},
    }
    det_claims = [_det_claim("requirements"), _det_claim("fee")]
    _apply_field_authority(
        semantic, raw_model=raw, question=question,
        deterministic_plan={"claims": det_claims},
    )
    for field in ("requirements", "fee"):
        assert field in semantic["requested_fields"]


def test_reconcile_threads_deterministic_plan_to_field_authority():
    """التكامل: reconcile_semantic_slots يمرر الخطة الحتمية كاملة."""
    question = "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وغيره؟"
    semantic = _semantic(status="applied")
    det_claims = [_det_claim("fee"), _det_claim("admission_cutoff")]
    reconcile_semantic_slots(
        semantic,
        question=question,
        raw_model=_raw_model(),
        deterministic_plan={"claims": det_claims},
    )
    assert "fee" in semantic["requested_fields"]
    assert "admission_cutoff" in semantic["requested_fields"]


# ── ١.ب) تباين المزوّد: قراءة compare منحلة لا تعبر الحدود ─────────────────

def test_degenerate_compare_reading_is_degraded_and_deduped():
    """نفس السؤال أعاد للنموذج مرةً «compare» بادعاءين مكررين لـ general —
    التكرار خدع شرط تماسك المقارنة فسُمِّمت الإغلاق والاسترجاع."""
    question = "ايش بلزمني عشان اسجل لغة عربية من معدل وسعر وغيره؟"
    duplicated = {
        "surface_text": "عام", "canonical_field": "general",
        "entity": "اللغة العربية", "answer_type": "explanation",
        "refined_query": "عن اللغة العربية", "confidence": 1.0,
    }
    raw = _raw_model(
        operation="compare",
        requested_fields=["general"],
        domains=["general"],
        claims=[dict(duplicated), dict(duplicated)],
        comparison_entities=["اللغة العربية وآدابها", "تعليم اللغة العربية"],
    )
    semantic = _semantic()
    result = _close(semantic, question, [
        _det_claim("fee"), _det_claim("admission_cutoff"),
    ], raw_overrides=raw)

    assert result["closure_applied"] is True
    # انحلال المقارنة عولج: لا compare بلا مادّة.
    assert semantic["operation"] in {"lookup", "explain"}
    assert semantic.get("comparison_entities") in (None, [],)
    # الادعاءات بلا تكرار: نسخة general واحدة + الحقول الصريحة المسترجعة.
    pairs = [
        (c.get("canonical_field"), c.get("entity"))
        for c in semantic["claims"]
    ]
    assert len(pairs) == len(set(pairs))
    # الطلب الصريح نجا رغم الانحلال.
    assert "fee" in semantic["requested_fields"]
    assert "admission_cutoff" in semantic["requested_fields"]
    provenance = [
        o for o in semantic.get("semantic_overrides", [])
        if o.get("reason", "").startswith("degenerate_provider_compare")
    ]
    assert provenance and provenance[0]["applied"] is True
    # دلالات الجواب متماسكة مع القراءة بعد التطهير.
    assert semantic["expected_answer_type"] == "multipart"


def test_genuine_two_entity_compare_passes_untouched():
    """مقارنة حقيقية (حقل واحد وكيانان مختلفان) لا يُمسّها التطهير."""
    claim_a = {
        "surface_text": "رسوم الطب", "canonical_field": "fee",
        "entity": "الطب البشري", "answer_type": "numeric_fee",
        "refined_query": "رسوم الطب البشري", "confidence": 0.95,
    }
    claim_b = {
        "surface_text": "رسوم الهندسة", "canonical_field": "fee",
        "entity": "هندسة المعلومات", "answer_type": "numeric_fee",
        "refined_query": "رسوم هندسة المعلومات", "confidence": 0.95,
    }
    raw = _raw_model(
        operation="compare",
        requested_fields=["fee"],
        domains=["fees"],
        claims=[claim_a, claim_b],
        comparison_entities=["الطب البشري", "هندسة المعلومات"],
    )
    semantic = _semantic(
        operation="compare",
        requested_fields=["fee"],
        domains=["fees"],
        claims=[dict(claim_a), dict(claim_b)],
    )
    _close(semantic, "قارن رسوم الطب وهندسة المعلومات", [], raw_overrides=raw)
    assert semantic["operation"] == "compare"
    assert len(semantic.get("comparison_entities") or []) == 2


# ── ٢) مواءمة مدقق المبالغ مع دلالة SUPPORTED في عقد الأدلة ─────────────────

_INDEXED_MULTI_RECORD = (
    "program_name: اللغة العربية\n"
    "rec1.credit_hour_fee: 8\n"
    "rec1.program: لغة عربية وآدابها\n"
    "rec2.credit_hour_fee: 18\n"
    "rec2.program: محاسبة"
)
_BARE_LEAF_CHILD = (
    "سياق الوثيقة الأصلية:\n"
    "program_name: اللغة العربية\n"
    "المعلومة المحددة:\n"
    "credit_hour_fee: 8"
)
_FEE_QUESTION = "كم سعر ساعة اللغة العربية؟"


def test_indexed_record_bound_to_entity_accepts_its_amount():
    findings = answer_check.unsupported_money_amounts(
        "السعر هو 8 دينار للساعة",
        [_INDEXED_MULTI_RECORD],
        question=_FEE_QUESTION,
        entity_terms=["لغة", "عربية"],
    )
    assert findings == []


def test_amount_of_a_different_record_stays_unsupported():
    findings = answer_check.unsupported_money_amounts(
        "السعر هو 25 دينار للساعة",
        [_INDEXED_MULTI_RECORD],
        question=_FEE_QUESTION,
        entity_terms=["لغة", "عربية"],
    )
    assert findings == ["25 دينار"]


def test_bare_leaf_contextual_chunk_with_single_distinct_amount_accepts():
    findings = answer_check.unsupported_money_amounts(
        "السعر هو 8 دينار للساعة",
        [_BARE_LEAF_CHILD],
        question=_FEE_QUESTION,
        entity_terms=["لغة", "عربية"],
    )
    assert findings == []


def test_multi_amount_blob_without_binding_stays_unsupported():
    blob = "rec1.credit_hour_fee: 8\nrec2.credit_hour_fee: 18"
    findings = answer_check.unsupported_money_amounts(
        "السعر هو 8 دينار للساعة",
        [blob],
        question=_FEE_QUESTION,
        entity_terms=["لغة", "عربية"],
    )
    assert findings == ["8 دينار"]


def test_literal_text_and_question_gate_and_arithmetic_unchanged():
    # النص الحرفي ما زال يسند المبلغ.
    assert answer_check.unsupported_money_amounts(
        "السعر هو 8 دينار للساعة",
        ["رسوم الساعة 8 دينار حسب الدليل"],
        question=_FEE_QUESTION,
    ) == []
    # سؤال بلا مؤشرات مالية يعطّل الفحص كما هو.
    assert answer_check.unsupported_money_amounts(
        "السعر هو 8 دينار للساعة",
        [_INDEXED_MULTI_RECORD],
        question="كم عدد الكليات؟",
    ) == []
    # المجاميع الحسابية الظاهرة معفية كما هي.
    assert answer_check.unsupported_money_amounts(
        "المجموع = 8 + 15 دينار",
        [_INDEXED_MULTI_RECORD],
        question=_FEE_QUESTION,
    ) == []


def test_contract_fee_binder_remains_backward_compatible():
    # الاستدعار بالتوقيع القديم (بلا amount) يعود True/None كما كان.
    assert _structured_fee_matches_entity(
        _INDEXED_MULTI_RECORD, ["محاسبه"]
    ) is True
    assert _structured_fee_matches_entity("نص عادي بلا سجلات", ["شيء"]) is None


# ── ٣) بوابة المبلغ المالي في توليد الجواب ───────────────────────────────────

class _FakeBot:
    def __init__(self, answers):
        self.answers = list(answers)
        self.llm_calls = 0

    def _build_user_message(self, *_args, **_kwargs):
        return "السؤال الحالي:\nس", None, []

    def _anchor_active_constraints(self, user_message, _prepared):
        return user_message

    def _complete_llm(self, _system, _user, **_kwargs):
        self.llm_calls += 1
        return self.answers.pop(0)

    def get_history(self, _session_id):
        return []


def _prepared_for_money_question():
    evidence = ["رسوم الساعة المعتمدة للبرنامج العام هي 18 دينار."]
    return {
        "system": "system-prompt",
        "chunks": list(evidence),
        "validation_chunks": list(evidence),
        "excluded": [],
        "generation_max_tokens": 400,
        "asked_level": None,
        "retrieval_metadata": {
            "evidence_map": {
                "coverage_complete": True,
                "resolved_fields": ["fee"],
                "missing_fields": [],
                "entity_terms": [],
            },
            "query_plan": {"context_mode": "followup"},
        },
    }


_MONEY_QUESTION = "كم سعر ساعة اللغة العربية؟"


def test_ungrounded_money_triggers_one_corrective_regeneration():
    bot = _FakeBot([
        "السعر هو 8 دينار للساعة",          # مرور أول: رقم غير مسند
        "الرسوم المسندة هي 18 دينار للساعة.",  # بعد التصحيح
    ])
    answer, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_money_question(),
        _MONEY_QUESTION,
        "session-money-retry",
    )
    assert bot.llm_calls == 2
    assert metadata["answer_check_retry"] is True
    assert metadata["llm_generation_count"] == 2
    assert metadata["answer_unsupported_money_findings"] == []
    assert metadata["turn_status"] is TurnStatus.GROUNDED
    # «initial» يوثّق اكتشاف المرور الأول حتى بعد نجاح التصحيح.
    assert any(
        issue.startswith("unsupported_money")
        for issue in metadata["answer_check_initial_issues"]
    )


def test_persistent_ungrounded_money_marks_validation_failure():
    bot = _FakeBot([
        "السعر هو 8 دينار للساعة",
        "ما زال السعر 8 دينار للساعة",
    ])
    answer, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_money_question(),
        _MONEY_QUESTION,
        "session-money-stuck",
    )
    assert bot.llm_calls == 2
    assert metadata["answer_unsupported_money_findings"]
    assert metadata["turn_status"] is TurnStatus.VALIDATION_FAILURE
    # صدق التريس: final_issues يعكس الجواب المُسلَّم فعلاً.
    assert any(
        issue.startswith("unsupported_money")
        for issue in metadata["answer_check_issues"]
    )


def test_grounded_money_answer_never_pays_a_second_call():
    bot = _FakeBot(["الرسوم المسندة هي 18 دينار للساعة."])
    answer, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_money_question(),
        _MONEY_QUESTION,
        "session-money-clean",
    )
    assert bot.llm_calls == 1
    assert metadata["answer_check_retry"] is False
    assert metadata["answer_unsupported_money_findings"] == []
    assert metadata["turn_status"] is TurnStatus.GROUNDED


def test_money_gate_disabled_restores_advisory_only_behaviour(monkeypatch):
    monkeypatch.setattr(config, "UNSUPPORTED_MONEY_IS_GATING", False)
    bot = _FakeBot(["السعر هو 8 دينار للساعة"])
    answer, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_money_question(),
        _MONEY_QUESTION,
        "session-money-advisory",
    )
    assert bot.llm_calls == 1
    assert metadata["answer_check_retry"] is False
    # يبقى الرصد تشخيصاً صادقاً رغم عدم الإنفاذ.
    assert any(
        issue.startswith("unsupported_money")
        for issue in metadata["answer_check_initial_issues"]
    )


# ── ٣.ب) بوابة إنكار الحاضر (false_absence) — نمط assistant_reference الحي ──

_REVIEW_EVIDENCE = [
    "طلبات الطلبة: طلب مراجعة مقرر يُقدَّم عبر بوابة خدمات الطالب قبل "
    "انتهاء الأسبوع الثاني من ظهور نتيجة المساق، ثم يُراجع مدرسُ المساق "
    "العلامة.",
]


def _prepared_for_review_question():
    return {
        "system": "system-prompt",
        "chunks": list(_REVIEW_EVIDENCE),
        "validation_chunks": list(_REVIEW_EVIDENCE),
        "excluded": [],
        "generation_max_tokens": 400,
        "asked_level": None,
        "retrieval_metadata": {
            "evidence_map": {
                "coverage_complete": True,
                "resolved_fields": ["procedures"],
                "missing_fields": [],
                "entity_terms": [],
            },
            "query_plan": {"context_mode": "assistant_reference"},
        },
    }


_REVIEW_QUESTION = "كيف اعمل طلب مراجعة؟"


def test_false_absence_despite_present_evidence_triggers_regeneration():
    """الدور الحي الفاشل: الأدلة تحوي خطوات المراجعة والنموذج أنكرها."""
    bot = _FakeBot([
        "لا توجد إشارة إلى إجراء محدد لتقديم طلب مراجعة في نظام الجامعة.",
        "قدِّم طلب مراجعة المقرر من بوابة خدمات الطالب: طلبات الطلبة، "
        "قبل انتهاء الأسبوع الثاني من ظهور النتيجة.",
    ])
    answer, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_review_question(),
        _REVIEW_QUESTION,
        "session-absence-retry",
    )
    assert bot.llm_calls == 2
    assert metadata["answer_check_retry"] is True
    assert any(
        issue.startswith("false_absence")
        for issue in metadata["answer_check_initial_issues"]
    )
    assert not [
        x for x in metadata["answer_unsupported_money_findings"]
    ]
    assert metadata["turn_status"] is TurnStatus.GROUNDED


def test_persistent_false_absence_marks_validation_failure():
    bot = _FakeBot([
        "لا توجد إشارة إلى إجراء محدد لتقديم طلب مراجعة في نظام الجامعة.",
        "ما زال لا توجد إشارة إلى إجراء لتقديم طلب مراجعة.",
    ])
    _, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_review_question(),
        _REVIEW_QUESTION,
        "session-absence-stuck",
    )
    assert bot.llm_calls == 2
    assert metadata["turn_status"] is TurnStatus.VALIDATION_FAILURE
    assert any(
        issue.startswith("false_absence")
        for issue in metadata["answer_check_issues"]
    )


def test_absence_gate_disabled_restores_advisory_only(monkeypatch):
    monkeypatch.setattr(config, "FALSE_ABSENCE_IS_GATING", False)
    bot = _FakeBot([
        "لا توجد إشارة إلى إجراء محدد لتقديم طلب مراجعة في نظام الجامعة."
    ])
    _, _, metadata = generate_validated_answer(
        bot,
        _prepared_for_review_question(),
        _REVIEW_QUESTION,
        "session-absence-advisory",
    )
    assert bot.llm_calls == 1
    assert metadata["answer_check_retry"] is False
    assert any(
        issue.startswith("false_absence")
        for issue in metadata["answer_check_initial_issues"]
    )
