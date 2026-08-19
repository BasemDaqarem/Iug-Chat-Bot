"""جولة 3 — اختبارات مكتوبة على **الآلية** لا على السؤال المرصود.

كل اختبار يحمل صياغاتٍ لم تُصمَّم الآلية عليها: لهجة فلسطينية، أخطاء
إملائية، وخلط حروف لاتينية بعربية. الحالة المرصودة في السجل الحي واحدةٌ
من الأمثلة، لا الاختبار كله.
"""

import pytest

from app import config
from app.semantic_rag import direct_answer_decision
from app.structured_answer_integrity import (
    _answer_concerns_the_set,
    _drop_sentences,
    bounded_structured_repair,
)

_PLANNER_DIRECT = {
    "status": "applied",
    "scope": "outside_university",
    "answer_mode": "direct",
    "direct_answer_safety": "benign_general",
    "confidence": 0.96,
    "direct_answer": "جواب عام مفيد وكافٍ عن سؤال لا علاقة له بالجامعة إطلاقاً.",
}


# ── R3 — بنية الأسطر تنجو من تصفية الجُمل ────────────────────────────────

@pytest.mark.parametrize("source", [
    "عنوان القائمة:\n- عنصر أول\n- عنصر ثانٍ",
    "الكلية (2):\n  - برنامج أ — بكالوريوس\n  - برنامج ب — ماجستير",
    "سطر أول\nسطر ثانٍ\nسطر ثالث",
])
def test_r3_drop_sentences_preserves_line_structure(source):
    """كانت تقسم على «\\n+» وتجمع بمسافة، فتنهار كل قائمة إلى فقرة."""
    result = _drop_sentences(source, ("غير معروف",))

    assert result.count("\n") == source.count("\n")
    assert result == source


def test_r3_sentence_filtering_still_works_inside_a_line():
    result = _drop_sentences(
        "الأولى. غير معروف هنا. الثالثة.\n- بند سليم", ("غير معروف",)
    )

    assert result == "الأولى. الثالثة.\n- بند سليم"


def test_r3_a_line_that_is_entirely_dropped_leaves_no_blank():
    result = _drop_sentences(
        "عنوان:\n- جيد\n- غير معروف تماماً\n- آخر", ("غير معروف",)
    )

    assert result == "عنوان:\n- جيد\n- آخر"


# ── R5 — دورٌ واحد = متنُ ردٍّ واحد ──────────────────────────────────────

def _list_contract(members, entity="كلية الهندسة"):
    return {
        "authoritative": True,
        "operation": "list",
        "kind": "program_catalog",
        "entity": entity,
        "unique_count": len(members),
        "values": list(members),
        "member_records": [{"value": m, "context": {}} for m in members],
    }


@pytest.mark.parametrize("unrelated_answer", [
    "يمكنك تحضير وجبة سريعة مثل مكرونة بصلصة طماطم مع خضار.",
    "التضخم هو الارتفاع المستمر في المستوى العام للأسعار.",
    "خزّن كلمه السر في مدير كلمات سر ولا تشاركها مع حدا.",
])
def test_r5_repair_never_appends_members_to_an_unrelated_answer(
    unrelated_answer,
):
    """ثبت حياً: سؤال «ايش اطبخ» رجع بوصفة + قائمة برامج الهندسة ملحقة.

    الفحص لا يعرف الموضوع: يقارن الجواب بأعضاء المجموعة وبكيانها فقط،
    فيغطي أي زوجٍ من موضوعين.
    """
    contract = _list_contract(["الهندسة المدنية", "هندسة الحاسوب"])

    repaired = bounded_structured_repair(unrelated_answer, contract)

    assert repaired == unrelated_answer
    assert "الهندسة المدنية" not in repaired
    assert "هندسة الحاسوب" not in repaired


def test_r5_repair_still_completes_a_genuine_list_answer():
    """الحارس يجب ألا يعطّل الإصلاح المشروع."""
    contract = _list_contract(["الهندسة المدنية", "هندسة الحاسوب"])

    repaired = bounded_structured_repair(
        "برامج الكلية:\n- الهندسة المدنية", contract
    )

    assert "الهندسة المدنية" in repaired
    assert "هندسة الحاسوب" in repaired


def test_r5_relatedness_is_decided_by_members_or_entity_only():
    contract = _list_contract(["الهندسة المدنية"], entity="كلية الهندسة")

    assert _answer_concerns_the_set("قائمة كلية الهندسة:", contract) is True
    assert _answer_concerns_the_set("- الهندسة المدنية", contract) is True
    assert _answer_concerns_the_set("وصفة مكرونة بالخضار", contract) is False


# ── R1 — سؤال عام يُجاب، ولا يُشترط له دليل من المدونة ──────────────────

@pytest.mark.parametrize("question", [
    "طيب انا جعان ايش اطبخ ؟",            # المرصود
    "شو بصير لو حطيت ملح كتير بالأكل؟",    # لهجة
    "كيف احفظ كلمه سر قويه؟",              # أخطاء إملائية
    "مين اخترع الكهربا؟",                  # لهجة + خطأ
])
def test_r1_general_question_reaches_the_direct_route_mid_session(question):
    """الانحدار: سياق جامعي موروث كان يحجب كل سؤال عام في منتصف الجلسة.

    ``university_context=True`` هنا يحاكي أسوأ حالة (دور تالٍ في جلسة
    جامعية). شهادةُ الفحص بأن المدونة لا تعرف السؤال تتقدّم عليه.
    """
    decision = direct_answer_decision(
        question=question,
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.92,
        university_context=True,
        corpus_probe_top_score=0.10,   # المدونة لا تعرف هذا السؤال
    )

    assert decision["eligible"] is True, decision["reason"]


def test_r1_probe_absence_does_not_grant_eligibility():
    """الفحص كاشفُ نطاق، لا رخصةٌ ضمنية: بلا فحص يبقى الحجب القديم."""
    decision = direct_answer_decision(
        question="سؤال عام",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.92,
        university_context=True,
        corpus_probe_top_score=None,
    )

    assert decision["eligible"] is False
    assert decision["reason"] == "university_context"


def test_r1_corpus_signal_still_forces_rag():
    decision = direct_answer_decision(
        question="سؤال عن الجامعة",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.92,
        corpus_probe_top_score=0.80,
    )

    assert decision["eligible"] is False
    assert decision["reason"] == "corpus_probe_supports_rag"


def test_r1_safety_veto_is_never_superseded_by_the_probe():
    """شهادةُ المدونة تُسقط حُجُب التخمين اللفظي، لا حُجُب السلامة."""
    decision = direct_answer_decision(
        question="سؤال",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.92,
        safety_blocked=True,
        corpus_probe_top_score=0.01,
    )

    assert decision["eligible"] is False
    assert decision["reason"] == "safety_or_privacy_context"


# ── R2 — جوابٌ لا يجوز أن يُسلَّم لدورٍ غير دوره ─────────────────────────

def test_r2_direct_answer_repeating_the_previous_turn_is_rejected():
    """رُصد حياً: سؤال عن الملح تلقّى وصفةَ الطعام السابقة حرفياً.

    الفحص نصّي بحت ولا يعرف الموضوع، فيغطي أي زوج سؤالين متتاليين.
    """
    repeated = _PLANNER_DIRECT["direct_answer"]
    decision = direct_answer_decision(
        question="سؤال جديد مختلف تماماً",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.92,
        corpus_probe_top_score=0.05,
        previous_answer=repeated,
    )

    assert decision["eligible"] is False
    assert decision["reason"] == "repeats_previous_answer"


def test_r2_a_different_answer_is_not_blocked():
    decision = direct_answer_decision(
        question="سؤال جديد",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.92,
        corpus_probe_top_score=0.05,
        previous_answer="جواب سابق مختلف تماماً عن هذا وطويل بما يكفي للمقارنة.",
    )

    assert decision["eligible"] is True


def test_r2_short_repeated_replies_are_allowed():
    """«نعم» أو «لا يوجد» قد تتكرر مشروعةً بين دورين."""
    semantic = {**_PLANNER_DIRECT, "direct_answer": "نعم، هذا صحيح."}
    decision = direct_answer_decision(
        question="سؤال",
        semantic=semantic,
        enabled=True,
        min_confidence=0.92,
        corpus_probe_top_score=0.05,
        previous_answer="نعم، هذا صحيح.",
    )

    assert decision["eligible"] is True
