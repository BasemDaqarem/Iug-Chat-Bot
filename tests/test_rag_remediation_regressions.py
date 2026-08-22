"""اختبارات مركّزة على الأعطال الثلاثة التي شُخّصت من آثار الإنتاج.

كل اختبار هنا يفشل على الشيفرة قبل الإصلاح، ويوثّق العلَم الذي يعيد
السلوك القديم كما هو.
"""

from types import SimpleNamespace

from app import config
from app.rag_context import pack_claim_context
from app.rag_preparation import has_searchable_anchor
from app.semantic_runtime_contract import _propagate_clarification
from app.semantic_slot_contract import (
    _active_result_set_validation,
    _annotate_active_result_set,
    _latest_active_result_set,
)


def _units(count: int, chars: int, tag: str) -> list[str]:
    """وحدات دليل واقعية الشكل: ترويسة ملف ثم أسطر «مفتاح: قيمة»."""
    return [
        f"[ملف: {tag}-{index}]\n"
        + "\n".join(f"حقل{line}: قيمة" for line in range(chars // 14))
        for index in range(count)
    ]


# ── A1 — انهيار السياق إلى مقطع واحد ─────────────────────────────────────

def test_one_huge_authoritative_unit_no_longer_evicts_every_other_chunk():
    """كتلة إسقاط واحدة ضخمة كانت تُخرج المعبِّئ بوحدة واحدة من 15 مرشحاً.

    السبب: الوحدة الأولى تلتهم الميزانية كلها ثم `break` يُسقط الباقي.
    """
    blob = ["[ملف: إسقاط]\n" + "\n".join(f"حقل{i}: قيمة" for i in range(460))]
    body = _units(14, 900, "مقطع")
    assert len(blob[0]) > 5000

    packed = pack_claim_context([*blob, *body], blob, {}, max_chars=6000)

    assert len(packed) > 1, "الكتلة الضخمة ما زالت تبتلع الميزانية كلها"


def test_oversized_unit_does_not_end_packing_for_the_units_after_it():
    """`break` القديم كان يُسقط كل ما بعد أول وحدة لا تتسع."""
    oversized = _units(1, 5000, "ضخم")
    small = _units(6, 300, "صغير")

    packed = pack_claim_context(
        [*oversized, *small], [], {}, max_chars=4000
    )

    assert len(packed) >= 6, "الوحدات الصغيرة بعد الوحدة الكبيرة ضاعت"


def test_unit_share_zero_restores_the_pre_fix_single_chunk_behaviour(
    monkeypatch,
):
    """علَم التراجع يعيد السلوك القديم حرفياً."""
    monkeypatch.setattr(config, "CONTEXT_UNIT_MAX_SHARE", 0.0)
    blob = ["[ملف: إسقاط]\n" + "\n".join(f"حقل{i}: قيمة" for i in range(460))]
    body = _units(14, 900, "مقطع")

    packed = pack_claim_context([*blob, *body], blob, {}, max_chars=6000)

    assert len(packed) == 1


def test_a_single_authoritative_record_still_gets_the_whole_budget():
    """سجل دقيق واحد (رابط خطة في آخره) يجب ألا يُقصّ قبل قيمته."""
    record = "[ملف: خطط]\n" + "\n".join(
        f"سطر{index}: قيمة" for index in range(60)
    ) + "\nstudy_plan_url: https://example.org/plan"
    noise = _units(4, 900, "ضجيج")

    packed = pack_claim_context(
        [record, *noise], [record], {}, max_chars=1200
    )

    assert "https://example.org/plan" in "\n".join(packed)


# ── B1 — الاستيضاح يمحو مرتكزات الاسترجاع ────────────────────────────────

def _clarification_plan(with_claim: bool = True):
    """خطة استيضاح؛ with_claim=False يمثل التوضيحَ المشروعَ بالإحالة
    المرجعية وحدها (لا ادعاء ملموس) وفق سياسة كفّ الاستيضاح غير المبرر
    (قرار مالك النظام 2026-08-22)."""
    claim = SimpleNamespace(canonical_field="fee", entity="الطب البشري")
    plan = SimpleNamespace(
        requires_clarification=False,
        is_ambiguous=False,
        claims=[claim] if with_claim else [],
        entities={"program": "الطب البشري"} if with_claim else {},
        semantic_metadata_filters=(
            {"program": "الطب البشري"} if with_claim else {}
        ),
        clarification_anchors={},
    )
    frame = SimpleNamespace(reference="الطب البشري", ambiguous=False)
    return plan, frame


def test_clarification_keeps_a_searchable_anchor_so_retrieval_still_runs():
    """في التوضيح المشروع (إحالة مرجعية بلا ادعاء ملموس): مسح
    claims/entities/reference يجعل الاسترجاع فارغاً بالبناء، لذا تُحفظ
    اللقطة للبوابة وحدها ويبقى ثمة مرتكز بحثي."""
    plan, frame = _clarification_plan(with_claim=False)
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "semantic_runtime_contract": {},
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is True
    assert plan.claims == []
    assert has_searchable_anchor(plan, frame) is True
    snapshot = semantic["semantic_runtime_contract"][
        "clarification_anchor_snapshot"
    ]
    assert snapshot["preserved_for_retrieval"] is True


def test_anchor_preservation_flag_restores_the_pre_fix_empty_retrieval(
    monkeypatch,
):
    monkeypatch.setattr(config, "CLARIFICATION_KEEPS_RETRIEVAL_ANCHORS", False)
    plan, frame = _clarification_plan(with_claim=False)
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "semantic_runtime_contract": {},
    }

    _propagate_clarification(plan, frame, semantic)

    assert has_searchable_anchor(plan, frame) is False


def test_low_confidence_clarification_defers_to_the_deterministic_reading():
    """قرار «استوضح» بثقة 0.10 كان يُفرض بالقوة نفسها التي يُفرض بها 0.99."""
    plan, frame = _clarification_plan()
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "confidence": 0.10,
        "semantic_runtime_contract": {},
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is False
    runtime = semantic["semantic_runtime_contract"]
    assert runtime["clarification_not_propagated"]["reason"] == (
        "below_planner_confidence"
    )
    assert any(
        item["field"] == "requires_clarification" and item["applied"]
        for item in semantic["semantic_overrides"]
    )


def test_absent_confidence_is_not_treated_as_low_confidence():
    """غياب الرقم ليس ثقةً منخفضة: كل مسار لا يعلن ثقة يبقى كما كان."""
    plan, frame = _clarification_plan(with_claim=False)
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "semantic_runtime_contract": {},
    }

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is True


# ── C1 / C2 — هوية مجموعة النتائج واستمراريتها ───────────────────────────

def test_active_result_set_descriptor_carries_an_identity():
    """كان الوصف يخرج بلا `kind`، والتحقق يشترطه — فينتج
    `available: true` مع `missing_result_set_identity` في الأثر نفسه."""
    semantic = {
        "requested_fields": ["programs"],
        "operation": "list",
        "entities": {"faculty": "كلية الهندسة"},
    }

    active = _annotate_active_result_set(
        semantic,
        explicit_slots={},
        subject="كلية الهندسة",
        role="faculty",
    )

    assert active is not None
    assert active["field"] == "programs"
    assert active["kind"] == "program_catalog"
    assert active["state_authority"] == "planner_declared"
    ok, reason = _active_result_set_validation(active)
    # ما زالت غير مُصادَقة (لا أعضاء بعد) — لكن السبب صار دقيقاً لا متناقضاً.
    assert ok is False
    assert reason != "missing_result_set_identity"


def test_one_unrelated_turn_no_longer_severs_the_result_set_chain():
    """`break` القديم: متابعة عامة واحدة تقطع المشي للخلف نهائياً."""
    dialogue = [
        {
            "role": "user",
            "planning_summary": {
                "active_result_set": {
                    "field": "programs",
                    "kind": "program_catalog",
                    "entity": "كلية التجارة",
                },
            },
        },
        {"role": "user", "planning_summary": {"requested_fields": []}},
    ]

    active = _latest_active_result_set(dialogue)

    assert active is not None
    assert active["entity"] == "كلية التجارة"
    assert active["carried_across_turns"] == 1


def test_interposed_turn_budget_of_zero_restores_the_hard_barrier(
    monkeypatch,
):
    monkeypatch.setattr(config, "RESULT_SET_MAX_INTERPOSED_TURNS", 0)
    dialogue = [
        {
            "role": "user",
            "planning_summary": {
                "active_result_set": {
                    "field": "programs",
                    "kind": "program_catalog",
                    "entity": "كلية التجارة",
                },
            },
        },
        {"role": "user", "planning_summary": {"requested_fields": []}},
    ]

    assert _latest_active_result_set(dialogue) is None
