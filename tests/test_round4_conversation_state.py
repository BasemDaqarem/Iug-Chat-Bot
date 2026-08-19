"""جولة 4 — سلامة حالة الحوار، مكتوبةً على الآلية لا على النصّ المرصود.

الحالة الحيّة («كيف غير متوفرة وانت تقول 80 ؟» تتلقّى جواب دورٍ سابق) هي
مثالٌ واحد بين صياغاتٍ لم تُصمَّم الآلية عليها: لهجة فلسطينية، خطأ إملائي،
وخلط لاتيني/عربي. ما يُختبر هو الشرط البنيوي نفسه.
"""

import time

import pytest

from app import config, prompts, query_rewrite, rag_preparation
from app.conversation_frame import (
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_INDEPENDENT,
    classify_context_mode,
)
from app.semantic_rag import direct_answer_decision
from app.sessions import TurnStatus

_PLANNER_DIRECT = {
    "status": "applied",
    "scope": "outside_university",
    "answer_mode": "direct",
    "direct_answer_safety": "benign_general",
    "confidence": 0.97,
    "direct_answer": "جواب عام مفيد عن سؤال لا علاقة له بالجامعة إطلاقاً.",
}


def _turn(user, assistant, status=TurnStatus.GROUNDED, **extra):
    return {
        "user": user,
        "assistant": assistant,
        "status": status,
        "at": time.time(),
        "turn_id": "t-" + str(abs(hash(user)) % 10**8),
        **extra,
    }


_ELIGIBILITY_ANSWER = (
    "لا، النسبة المطلوبة لهندسة الحاسوب هي 80% بينما معدلك 77%."
)


# ── F1 — الاعتراض على الجواب السابق يُكشف بنيوياً ────────────────────────

@pytest.mark.parametrize("question", [
    "كيف غير متوفرة وانت تقول 80 ؟",       # الحالة المرصودة
    "كيف غير متوفره وانت تقول 80؟",        # خطأ إملائي
    "ليش؟",                                  # عامية مجرّدة
    "leh 80؟",                               # خلط لاتيني/عربي على القيمة
    "مش صح هاد الكلام",                      # نفيٌ قصير بلا لفظٍ مشترك
])
def test_f1_challenge_turn_is_not_independent(question):
    """دورٌ يعيد قيمةً أو لفظاً من الجواب السابق يعود إليه، لا يبدأ سؤالاً."""
    history = [_turn("هل بقدر ادخل هندسة حاسوب؟", _ELIGIBILITY_ANSWER)]

    assert query_rewrite.challenges_previous_answer(question, history)
    assert classify_context_mode(question, history) == (
        CONTEXT_ASSISTANT_REFERENCE
    )


@pytest.mark.parametrize("question", [
    "مرحبا",                       # تحية — لها مسارها الاجتماعي
    "نعم",                         # ردّ مجرّد — له مسار فكّ الاستيضاح
    "انا جعان ايش ممكن اكل",       # معرفة عامة — يجب أن تبقى مستقلة
    "كم سعر ساعة الطب؟",           # سؤال جامعي جديد
    "لا شكرا",                     # نفيٌ داخل مجاملة — ليس اعتراضاً
    "بدي خطة الطب",                # طلبٌ جديد يسمّي كياناً
])
def test_f1_detector_leaves_other_turn_shapes_independent(question):
    """الكاشف لا يبتلع التحية ولا الردّ المجرّد ولا سؤالاً جديداً."""
    history = [_turn("هل بقدر ادخل هندسة حاسوب؟", _ELIGIBILITY_ANSWER)]

    assert not query_rewrite.challenges_previous_answer(question, history)
    assert classify_context_mode(question, history) == CONTEXT_INDEPENDENT


def test_f1_detector_needs_a_previous_assistant_answer():
    """بلا جوابٍ سابق لا يوجد ما يُعترض عليه."""
    assert not query_rewrite.challenges_previous_answer("ليش؟", [])
    assert not query_rewrite.challenges_previous_answer(
        "ليش؟", [_turn("سؤال", "")]
    )


def test_f1_detector_ignores_turns_that_name_a_new_entity():
    """اسمٌ جديد من المدونة = سؤالٌ جديد مهما تشابه اللفظ."""
    history = [_turn("هل بقدر ادخل هندسة حاسوب؟", _ELIGIBILITY_ANSWER)]

    assert classify_context_mode(
        "كم معدل كلية الطب؟", history
    ) == CONTEXT_INDEPENDENT


def test_f1_flag_off_restores_previous_behaviour(monkeypatch):
    monkeypatch.setattr(
        config, "CHALLENGE_TURN_STRUCTURAL_DETECTION", False
    )
    history = [_turn("هل بقدر ادخل هندسة حاسوب؟", _ELIGIBILITY_ANSWER)]

    assert not query_rewrite.challenges_previous_answer(
        "كيف غير متوفرة وانت تقول 80 ؟", history
    )


def test_f1_challenge_turn_never_takes_the_direct_route():
    """المسار المباشر كان يكتب تحيةً لدورٍ بلا موضوع — يُحجب الآن."""
    decision = direct_answer_decision(
        question="كيف غير متوفرة وانت تقول 80 ؟",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.9,
        corpus_probe_top_score=0.05,
        challenges_previous_answer=True,
    )

    assert decision["eligible"] is False
    assert decision["reason"] == "challenges_previous_answer"


def test_f1_veto_does_not_fire_on_ordinary_general_questions():
    decision = direct_answer_decision(
        question="انا جعان ايش ممكن اكل",
        semantic=_PLANNER_DIRECT,
        enabled=True,
        min_confidence=0.9,
        corpus_probe_top_score=0.05,
        challenges_previous_answer=False,
    )

    assert decision["eligible"] is True


# ── F2 — العزل والاحتواء ─────────────────────────────────────────────────

def test_f2_independent_turn_receives_no_history_state():
    """«مستقل» يعني مستقلاً في طبقة المخطط أيضاً، لا في الإطار وحده."""
    history = [
        _turn("احكيلي عن هندسة الحاسوب", "…"),
        _turn("والـIT؟", "…"),
    ]

    assert rag_preparation._state_seeding_history(
        history, CONTEXT_INDEPENDENT
    ) == []


@pytest.mark.parametrize("mode", ["followup", "correction", "assistant_reference"])
def test_f2_dependent_turns_keep_their_history(mode):
    history = [_turn("احكيلي عن هندسة الحاسوب", "…")]

    assert rag_preparation._state_seeding_history(history, mode) == history


def test_f2_isolation_flag_off_restores_previous_behaviour(monkeypatch):
    monkeypatch.setattr(config, "INDEPENDENT_TURN_STATE_ISOLATION", False)
    history = [_turn("احكيلي عن هندسة الحاسوب", "…")]

    assert rag_preparation._state_seeding_history(
        history, CONTEXT_INDEPENDENT
    ) == history


@pytest.mark.parametrize("status", [
    TurnStatus.NEEDS_CLARIFICATION,
    TurnStatus.RETRIEVAL_FAILURE,
    TurnStatus.VALIDATION_FAILURE,
    TurnStatus.INSUFFICIENT_EVIDENCE,
])
def test_f2_unsuccessful_turns_do_not_seed_state(status):
    """دورٌ لم ينتهِ إلى جوابٍ مُسنَد لا يزرع كياناتٍ في الدور التالي."""
    assert not rag_preparation._turn_seeds_state(_turn("س", "ج", status))


@pytest.mark.parametrize("status", [
    TurnStatus.GROUNDED,
    TurnStatus.DIRECT_GENERAL,
    # جاوب مع تحفّظ = جوابٌ قائم: إسقاطُه يقطع استمرار المجموعة بعده.
    TurnStatus.PARTIAL_GROUNDED,
    TurnStatus.LIVE_VERIFICATION_REQUIRED,
    TurnStatus.VERIFICATION_DEGRADED,
])
def test_f2_successful_turns_still_seed_state(status):
    assert rag_preparation._turn_seeds_state(_turn("س", "ج", status))


def test_f2_exclusion_flag_off_restores_previous_behaviour(monkeypatch):
    monkeypatch.setattr(config, "FAILED_TURN_STATE_EXCLUSION", False)

    assert rag_preparation._turn_seeds_state(
        _turn("س", "ج", TurnStatus.NEEDS_CLARIFICATION)
    )


# ── F3 — هندسة موضع الأدلة وميزانية المقارنة ─────────────────────────────

def _prompt(**kwargs):
    return prompts.build_system_prompt(prompts.PromptContext(
        route=prompts.PromptRoute.UPLOADED_FILES,
        evidence="سطر الدليل المطلوب: قيمة موثقة.",
        evidence_map="خريطة",
        conversation_frame="حالة",
        dynamic_instructions=["تعليمة"],
        **kwargs,
    ))


def test_f3_evidence_sits_last_and_after_its_own_map():
    """الأدلة آخر ما يقرؤه النموذج قبل السؤال، والخريطة فوقها لا تحتها."""
    system = _prompt()
    evidence_at = system.index("سطر الدليل المطلوب")
    map_at = system.index("خريطة الأدلة")

    assert map_at < evidence_at
    assert system.rstrip().endswith("─" * 40)
    assert evidence_at > len(system) * 0.5


def test_f3_placement_flag_off_restores_previous_geometry(monkeypatch):
    monkeypatch.setattr(
        config, "PROMPT_EVIDENCE_ADJACENT_TO_QUESTION", False
    )
    system = _prompt()

    assert system.index("سطر الدليل المطلوب") < system.index("خريطة الأدلة")


class _Claim:
    def __init__(self, entity):
        self.entity = entity


class _Plan:
    def __init__(self, entities):
        self.claims = [_Claim(name) for name in entities]


def test_f3_two_entity_answer_gets_the_multipart_budget():
    """طرفان = ميزانية طرفين. مشتقٌّ من الادعاءات لا من علامة لفظية."""
    assert rag_preparation._multi_entity_answer(
        _Plan(["هندسة الحاسوب", "الوسائط المتعددة"])
    )


@pytest.mark.parametrize("entities", [
    [], ["هندسة الحاسوب"], ["هندسة الحاسوب", "هندسة الحاسوب"], [""],
])
def test_f3_single_entity_answers_keep_the_ordinary_budget(entities):
    assert not rag_preparation._multi_entity_answer(_Plan(entities))


# ── F4 — الامتناع عن المعرفة العامة عطبٌ لا سياسة ────────────────────────

def test_f4_zero_evidence_prompt_separates_claim_types():
    """بلا أدلة: الادعاء الجامعي ممنوع، وما عداه يُجاب — لا امتناع شامل."""
    system = prompts.build_system_prompt(prompts.PromptContext(
        route=prompts.PromptRoute.UPLOADED_FILES,
        evidence="",
    ))

    assert "الامتناع هنا خطأ" in system
    assert "معرفة عامة" in system
