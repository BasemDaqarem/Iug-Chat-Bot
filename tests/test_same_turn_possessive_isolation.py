# -*- coding: utf-8 -*-
"""عزل المملوك بضميرٍ مرجعُه موضوع مسمّى في الرسالة نفسها.

السياسة:
  - ضميرُ متصلٌ يتبع موضوعاً أكاديمياً صريحاً مسمّى في السؤال نفسه
    («برنامج الطب رسومه…»، «علوم البحار مقرراتها…») محليُّ الإسناد:
    سؤالٌ مستقل معزول لا يفتح سجل حوارٍ غير ذي صلة.
  - المتابعة الإليبتيكية بلا موضوع ذاتي («شو شروطها؟»، «وش عن الهندسة؟»،
    «وإيمتى امتحاناتها النهائية؟») تبقى تابعةً ترث التاريخ الطازج.
  - المساءلة عن معنى جواب المساعد («وش قصدك؟/شو قصدك؟») إحالةٌ إلى ذلك
    الجواب لا متابعة عامة.
"""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import name_vocabulary  # noqa: E402
from app import query_rewrite  # noqa: E402
from app.conversation_frame import (  # noqa: E402
    CONTEXT_AMBIGUOUS,
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    build_query_plan,
    classify_context_mode,
)
from app.text_norm import normalize_arabic  # noqa: E402


def _turn(user, assistant):
    return {
        "user": user,
        "assistant": assistant,
        "status": "grounded",
        "at": time.time(),
        "turn_id": "t-" + str(abs(hash(user)) % 10**8),
    }


_UNRELATED_FEE_TURN = _turn(
    "كم سعر ساعة التمريض؟",
    "سعر ساعة التمريض 22 ديناراً أردنياً.",
)

_SELF_CONTAINED_QUESTIONS = [
    "برنامج الطب رسومه السنوية كم؟",
    "برنامج الطب شو شروطه بالتفصيل؟",
    "علوم البحار مقرراتها الأساسية شو؟",
    "الهندسة المعمارية خطتها الدراسية كيف؟",
]


@pytest.mark.parametrize("question", _SELF_CONTAINED_QUESTIONS)
def test_possessive_bound_by_named_subject_is_independent(question):
    frame, plan = build_query_plan(question, [_UNRELATED_FEE_TURN])

    assert frame.context_mode == CONTEXT_INDEPENDENT
    assert plan.context_mode == CONTEXT_INDEPENDENT
    assert plan.is_followup is False
    # الاستعلام المستقل نظيف: لا تحميل لموضوع الدور السابق غير ذي الصلة.
    assert normalize_arabic(_UNRELATED_FEE_TURN["user"]) not in (
        normalize_arabic(plan.standalone_query)
    )


@pytest.mark.parametrize(
    "question",
    [
        "شو شروطها؟",
        "وش عن الهندسة؟",
        "وإيمتى امتحاناتها النهائية؟",
    ],
)
def test_genuinely_elliptical_followups_still_inherit_fresh_history(question):
    frame, plan = build_query_plan(question, [_UNRELATED_FEE_TURN])

    assert frame.context_mode == CONTEXT_FOLLOWUP
    assert plan.context_mode == CONTEXT_FOLLOWUP
    assert normalize_arabic(_UNRELATED_FEE_TURN["user"]) in normalize_arabic(
        plan.standalone_query
    )


def test_comparison_followup_with_named_third_program_is_preserved():
    history = [
        _turn(
            "قارن بين هندسة الحاسوب والذكاء الاصطناعي",
            "هندسة الحاسوب تركّز على البرمجيات…",
        ),
    ]
    question = "طيب والفرق بينهم وبين الهندسة المعمارية؟"

    assert classify_context_mode(question, history) == CONTEXT_FOLLOWUP


def test_dialect_intent_probe_is_an_assistant_answer_reference():
    for question in ("وش قصدك؟", "شو قصدك؟"):
        assert classify_context_mode(
            question, [_UNRELATED_FEE_TURN]
        ) == CONTEXT_ASSISTANT_REFERENCE


def test_intent_probe_without_history_stays_ambiguous_not_independent():
    assert classify_context_mode("وش قصدك؟", []) == CONTEXT_AMBIGUOUS


# ── وحدة القرينة المحلية نفسها ──────────────────────────────────────────────

@pytest.mark.parametrize("question", _SELF_CONTAINED_QUESTIONS)
def test_named_subject_guard_closes_cross_turn_signals(question):
    """لا لصيقة عابرة للأدوار ولا إحالة قائمة حين يقيّد المسمّى الضمير."""
    assert query_rewrite.has_attached_pronominal_reference(question) is False
    assert query_rewrite.has_reference_tokens(question) is False


def test_unanchored_possessive_keeps_cross_turn_signal():
    assert query_rewrite.has_reference_tokens("شو شروطها؟") is True


def test_vocabulary_name_before_clitic_binds_it_locally():
    """اسم مدوَّن حقيقي قبل اللصيقة قرينة إسناد محلي كافية وحدها."""
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {"faculty": "كلية العلوم البحرية"},
            "data": {"program_name": "علوم البحار"},
        },
    ]))
    try:
        question = "علوم البحار رسومها كم؟"
        assert query_rewrite._same_turn_named_subject(["علوم", "البحار"])
        assert query_rewrite.has_reference_tokens(question) is False
    finally:
        name_vocabulary.install(previous)
