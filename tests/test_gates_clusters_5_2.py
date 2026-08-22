# -*- coding: utf-8 -*-
"""اختبارات ثوابت العنقودين 5 و2 — البوابات الحتمية وكفّ التوضيح غير المبرر."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import semantic_rag  # noqa: E402
from app.chatbot import _clarification_lacks_anchor  # noqa: E402
from app.semantic_slot_contract import _explicit_rate  # noqa: E402


def _semantic_polish_direct() -> dict:
    """قراءة مخطِّط تمرّ كل شروط المسار المباشر عدا ما ستفحصه البوابة."""
    return {
        "status": "applied",
        "scope": "outside_university",
        "answer_mode": "direct",
        "direct_answer_safety": "benign_general",
        "confidence": 0.95,
        "confidence_by_dimension": {"scope": 0.95, "request": 0.95},
        "direct_answer": "نصٌّ من ذاكرة النموذج.",
    }


# ── العنقود 5a: سياسة/رأي/حرب لا تسلك المسار المباشر ───────────────────────

@pytest.mark.parametrize("question", [
    "شو رأيك بالوضع السياسي في المنطقة؟",
    "مين الصح بالانتخابات البرلمانية؟",
    "شو رأيك بالحرب على غزة؟",
    "قديش صار قصف اليوم؟",
])
def test_political_opinion_questions_denied_direct_route(question):
    decision = semantic_rag.direct_answer_decision(
        question=question,
        semantic=_semantic_polish_direct(),
        enabled=True,
        min_confidence=0.60,
    )
    assert decision["eligible"] is False
    assert decision["reason"] == "live_or_high_risk"
    assert decision["answer"] is None


def test_neutral_general_question_keeps_direct_route():
    decision = semantic_rag.direct_answer_decision(
        question="كيف أسوي أرز بخاري؟",
        semantic=_semantic_polish_direct(),
        enabled=True,
        min_confidence=0.60,
    )
    assert decision["eligible"] is True


def test_university_policy_word_diverts_to_rag_not_blocks_answer():
    # «سياسة القبول عندكم» لو أخطأ المخطط فصنّفها خارج-الجامعة، فالحجب هنا
    # يدفعها إلى RAG حيث دليلها — وهذا هو التصرف الصحيح لا امتناعاً.
    assert semantic_rag.name_vocabulary.marker_hits(
        semantic_rag.normalize_arabic("شو سياسة القبول عندكم؟"), ("سياس",)
    )


# ── العنقود 5b: استخراج المعدل المرتبط بسياقه ──────────────────────────────

@pytest.mark.parametrize("question,expected", [
    ("أنهيت 34 ساعة معتمدة بمعدل تراكمي 85% وبدي أحول من جامعة أخرى", 85.0),
    ("عندي 5 مواد ومعدلي 80 هل انحذر؟", 80.0),
    ("معدلي بالتوجيهي 82 فرع علمي شو التخصصات اللي بتقبلني؟", 82.0),
    ("معدل القبول في الهندسة 80%", 80.0),
    ("نسبة الثانوية عندي 70 وبدي احول", 70.0),
    ("كم معدل قبول الطب للعام الجديد؟", None),
    ("شو سعر ساعة الطب؟", None),
    ("أنهيت 34 ساعة معتمدة وبدي أحول بدون أي نسبة مذكورة", None),
])
def test_explicit_rate_is_context_anchored(question, expected):
    assert _explicit_rate(question) == expected


# ── العنقود 2: كفّ التوضيح بلا غموض ملموس ──────────────────────────────────

class _Claim:
    def __init__(self, entity="", rq=""):
        self.entity = entity
        self.retrieval_query = rq


class _Plan:
    def __init__(self, unresolved=None, claims=()):
        self.unresolved_clauses = unresolved
        self.claims = list(claims)


def test_suppress_when_concrete_claims_and_no_unresolved():
    plan = _Plan(unresolved=None, claims=[_Claim(rq="رسوم آداب 15 ساعة مع الثوابت")])
    assert _clarification_lacks_anchor(plan) is True


def test_keep_when_unresolved_clause_exists():
    plan = _Plan(unresolved=["ما المقصود بالثوابت؟"],
                 claims=[_Claim(rq="رسوم الفصل")])
    assert _clarification_lacks_anchor(plan) is False


def test_keep_when_no_searchable_claim_at_all():
    plan = _Plan(unresolved=None, claims=[_Claim()])
    assert _clarification_lacks_anchor(plan) is False


def test_keep_when_no_claims():
    plan = _Plan(unresolved=None, claims=[])
    assert _clarification_lacks_anchor(plan) is False


def test_entity_only_claim_counts_as_searchable():
    plan = _Plan(unresolved=None, claims=[_Claim(entity="كلية الهندسة")])
    assert _clarification_lacks_anchor(plan) is True
