# -*- coding: utf-8 -*-
"""ثوابت العنقود 1: الإحالة العابرة للأدوار في المتابعات الإليبتيكية.

السياسة (قرار مالك النظام 2026-08-22):
  إشارةُ إحالةٍ (ضمير متصل / استفهام بعطف) مع موضوع نشطٍ طازج ⇒ followup،
  ويبقى عزلُ نفس الدور والجمل الموصولة المكتملة كما هي.
"""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.conversation_frame import (  # noqa: E402
    CONTEXT_AMBIGUOUS,
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    classify_context_mode,
)
from app.query_rewrite import needs_history_context  # noqa: E402


def _turn(user, assistant="", **extra):
    return {
        "user": user,
        "assistant": assistant,
        "status": "grounded",
        "at": time.time(),
        "turn_id": "t-" + str(abs(hash(user)) % 10**8),
        **extra,
    }


_PREV_SEMESTER = _turn(
    "متى تبدأ الدراسة للفصل الأول 2026/2027؟",
    "يبدأ الفصل الأول 2026/2027 يوم السبت 19/9/2026.",
)
_PREV_FEE = _turn("كم سعر ساعة الطب؟", "سعر ساعة الطب 100 دينار أردني.")


def test_possessive_clitic_followup_is_detected():
    """«نهائياتها» بعد دور الفصل الأول ⇒ متابعة لا استقلال."""
    question = "وإيمتى امتحاناتها النهائية؟"
    assert classify_context_mode(question, [_PREV_SEMESTER]) == (
        CONTEXT_FOLLOWUP
    )


def test_connector_dialect_interrogative_is_detected():
    assert needs_history_context("وايمتى الامتحانات النهائية؟") is True


def test_genuine_unresolved_keeps_propagation_contract():
    """حالة «شو شروطها؟» المرجعية تبقى غير مستقلة: متابعةٌ أو إحالةٌ إلى
    جواب المساعد — كلاهما يفتح السياق، والمهم ألا تنعزل."""
    prev = _turn("هل تقدم الجامعة منحاً داخلية؟", "نعم، 23 منحة داخلية.")
    assert classify_context_mode("شو شروطها؟", [prev]) in {
        CONTEXT_FOLLOWUP,
        CONTEXT_ASSISTANT_REFERENCE,
    }


def test_no_history_referential_stays_ambiguous():
    """بلا أي دور سابق: إحالة بلا مرتكز ⇒ غامضة (توضيح مشروع) لا مستقلة."""
    assert classify_context_mode("شو شروطها؟", []) == CONTEXT_AMBIGUOUS


def test_same_turn_reference_isolation_is_preserved():
    """«المنح اللي بحصل عليها» مرجعها مقيدّ بنفس الرسالة حتى مع تاريخ."""
    prev = _turn("شو أخبار الجامعة اليوم؟", "أخبار الجامعة…")
    question = "المنح اللي بحصل عليها هل تشمل رسوم المعامل؟"
    assert classify_context_mode(question, [prev]) == CONTEXT_INDEPENDENT


def test_selfcontained_relative_clause_stays_independent():
    """جملة موصولة مكتملة ذاتياً («البرامج اللي تضمها الجامعة») لا تعابُر."""
    question = "البرامج اللي تضمها الجامعة كاملة؟"
    assert classify_context_mode(question, [_PREV_SEMESTER]) == (
        CONTEXT_INDEPENDENT
    )


def test_topic_switch_without_referential_signal_stays_independent():
    """سؤال جامعي جديد كامل بلا إحالة لا يورث الموضوع السابق."""
    assert classify_context_mode("كم سعر ساعة التمريض؟", [_PREV_SEMESTER]) == (
        CONTEXT_INDEPENDENT
    )


def test_needs_history_context_control_unchanged():
    """ضابط: أسئلة مستقلة قياسية تبقى خارج بوابة التاريخ."""
    assert needs_history_context("كم سعر ساعة الطب؟") is False