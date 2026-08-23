# -*- coding: utf-8 -*-
"""حدود الاعتراض على جواب المساعد مقابل المتابعة الإليبتيكية، وتوافق بوابتَي كفّ التوضيح.

السياسة:
  - دورٌ يحمل آلية إحالةٍ إلى موضوع المستخدم الطازج («شو شروطها؟»، «وش عن
    الهندسة؟») متابعةٌ لا اعتراض؛ والاعتراض الصريح («ليش؟»، «ليش 80؟»)
    يبقى إحالةً إلى جواب المساعد.
  - كفُّ الاستيضاح يشترط أن تكون كلُّ ادعاءات الخطة قابلة للبحث ولا توجد
    أي جملة غير محلولة في الخطة أو في قراءة المخطِّط: ادعاءٌ ملموسٌ واحد
    لا يكفي لكفّ استيضاح بندٍ آخر غير المحلول (البوابتان متفقتان).
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.chatbot import _clarification_lacks_anchor  # noqa: E402
from app.conversation_frame import (  # noqa: E402
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_FOLLOWUP,
    build_query_plan,
    classify_context_mode,
)
from app.query_rewrite import challenges_previous_answer  # noqa: E402
from app.semantic_runtime_contract import (  # noqa: E402
    _propagate_clarification,
)


def _turn(user, assistant):
    return {
        "user": user,
        "assistant": assistant,
        "status": "grounded",
        "at": time.time(),
        "turn_id": "t-" + str(abs(hash(user)) % 10**8),
    }


_SCHOLARSHIP_TURN = _turn(
    "احكي لي عن منحة الامتياز",
    "منحة الامتياز إعفاء من الرسوم بحسب الضوابط المنشورة.",
)
_MEDICINE_FEE_TURN = _turn(
    "كم سعر ساعة الطب؟",
    "سعر ساعة الطب البشري 100 دينار أردني.",
)


# ── المتابعة الإليبتيكية ليست اعتراضاً على الجواب ──────────────────────────

def test_elliptical_possessive_followup_is_not_a_challenge():
    history = [_SCHOLARSHIP_TURN]
    assert challenges_previous_answer("شو شروطها؟", history) is False
    frame, plan = build_query_plan("شو شروطها؟", history)
    assert frame.context_mode == CONTEXT_FOLLOWUP
    assert plan.context_mode == CONTEXT_FOLLOWUP


def test_dialect_connector_topic_probe_is_not_a_challenge():
    """«وش عن الهندسة؟» بعد سؤال رسم الطب: متابعةٌ ترث الحقل المطلوب."""
    history = [_MEDICINE_FEE_TURN]
    assert challenges_previous_answer("وش عن الهندسة؟", history) is False
    frame, plan = build_query_plan("وش عن الهندسة؟", history)
    assert frame.context_mode == CONTEXT_FOLLOWUP
    assert plan.context_mode == CONTEXT_FOLLOWUP


def test_mid_sentence_clitic_date_followup_is_not_a_challenge():
    history = [_turn(
        "متى تبدأ الدراسة للفصل الأول 2026/2027؟",
        "يبدأ الفصل الأول يوم السبت 19/9/2026.",
    )]
    question = "وإيمتى امتحاناتها النهائية؟"
    assert challenges_previous_answer(question, history) is False
    assert classify_context_mode(question, history) == CONTEXT_FOLLOWUP


# ── الاعتراض الحقيقي على جواب المساعد يبقى كما هو ─────────────────────────

def test_bare_interjection_without_user_anchor_stays_a_challenge():
    history = [_MEDICINE_FEE_TURN]
    assert challenges_previous_answer("ليش؟", history) is True
    assert classify_context_mode("ليش؟", history) == (
        CONTEXT_ASSISTANT_REFERENCE
    )


def test_short_value_echo_stays_a_challenge():
    history = [_MEDICINE_FEE_TURN]
    assert challenges_previous_answer("ليش 100؟", history) is True
    assert classify_context_mode("ليش 100؟", history) == (
        CONTEXT_ASSISTANT_REFERENCE
    )


def test_numeric_objection_with_reference_word_stays_a_challenge():
    """قيمةُ الجواب السابق معطاةً بضمير متصل: يعود الدور إلى الجواب لا إلى
    موضوع المستخدم، لأن الأرقام نفسها هي محلّ الاعتراض."""
    history = [_MEDICINE_FEE_TURN]
    question = "كيف غير متوفرة وسعرها 100؟"
    assert challenges_previous_answer(question, history) is True
    assert classify_context_mode(question, history) == (
        CONTEXT_ASSISTANT_REFERENCE
    )


# ── بوابة كفّ الاستيضاح: ادعاء ملموس وحده لا يكفي ────────────────────────

class _Claim:
    def __init__(self, entity="", rq=""):
        self.entity = entity
        self.retrieval_query = rq


def _clarify_semantic(**extra):
    semantic = {
        "decision": "clarify",
        "needs_clarification": True,
        "semantic_runtime_contract": {},
    }
    semantic.update(extra)
    return semantic


def _plan_with(claims, unresolved=()):
    return SimpleNamespace(
        requires_clarification=False,
        is_ambiguous=False,
        unresolved_clauses=list(unresolved),
        claims=list(claims),
        entities={},
        semantic_metadata_filters={},
    )


def test_mixed_compound_claims_keep_their_clarification():
    """بندٌ غير قابل للبحث وسط ادعاءات ملموسة = غموض ملموس: لا كفّ."""
    plan = _plan_with([
        _Claim(entity="الطب البشري", rq="سعر ساعة الطب"),
        _Claim(),
    ])
    frame = SimpleNamespace(reference=None, ambiguous=False)
    semantic = _clarify_semantic()

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is True
    assert "clarification_not_propagated" not in (
        semantic["semantic_runtime_contract"]
    )


def test_defense_helper_rejects_mixed_compound_claims_too():
    plan = _plan_with([
        _Claim(entity="الطب البشري", rq="سعر ساعة الطب"),
        _Claim(),
    ])
    assert _clarification_lacks_anchor(plan) is False


def test_genuine_unresolved_clause_keeps_the_clarification_authoritative():
    """جملة غير محلولة لدى المخطِّط وحده تمنع الكفّ أيضاً — البوابتان متفقتان."""
    plan = _plan_with([
        _Claim(entity="الطب البشري", rq="سعر ساعة الطب والثوابت"),
    ])
    frame = SimpleNamespace(reference=None, ambiguous=False)

    _propagate_clarification(plan, frame, _clarify_semantic(
        unresolved_clauses=["وما المقصود بالثوابت؟"],
    ))

    assert plan.requires_clarification is True


def test_fully_searchable_plan_without_any_gap_is_still_suppressed():
    """الضابط الإيجابي: سياسة كفّ الاستيضاح غير المبرر باقية كما هي."""
    plan = _plan_with([
        _Claim(entity="الطب البشري", rq="سعر ساعة الطب"),
    ])
    frame = SimpleNamespace(reference="الطب البشري", ambiguous=False)
    semantic = _clarify_semantic(unresolved_clauses=[])

    _propagate_clarification(plan, frame, semantic)

    assert plan.requires_clarification is False
    assert semantic["semantic_runtime_contract"][
        "clarification_not_propagated"
    ]["reason"] == "concrete_claims_no_unresolved"
