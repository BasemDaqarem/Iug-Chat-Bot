import time

import pytest

from app import query_rewrite
from app.chatbot import (
    IUGChatbot,
    _allow_unbounded_admission_textual_support,
)
from app.conversation_frame import (
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    build_query_plan,
)
from app.admissions import AdmissionFact
from app.rbac import Principal
from app.uploaded_files import UploadedFilesStore


def _turn(user: str, *, age_seconds: int = 0) -> dict:
    return {
        "user": user,
        "assistant": "إجابة سابقة",
        "at": time.time() - age_seconds,
    }


@pytest.mark.parametrize(
    "rate",
    [44, 65, 69, 70, 75, 77, 80, 88, 95, 100],
)
def test_guest_bare_rate_becomes_a_program_options_question(rate):
    question = f"معدلي {rate}%"
    expanded = query_rewrite.expand_guest_admission_rate(question)

    assert expanded == f"معدلي {rate}% شو التخصصات المتاحة إلي؟"
    assert query_rewrite.effective_conversation_question(
        question,
        expanded,
    ) == expanded
    assert query_rewrite.has_admission_intent(expanded)
    assert query_rewrite.wants_academic_programs(expanded)
    frame, plan = build_query_plan(
        question,
        [],
        retrieval_question=expanded,
    )
    assert frame.rate == float(rate)
    assert frame.rate_type == "high_school"
    assert plan.is_list_question
    assert [(claim.canonical_field, claim.entity) for claim in plan.claims] == [
        ("admission_cutoff", None)
    ]


def test_bare_rate_expansion_is_strict_and_does_not_capture_other_gpas():
    assert query_rewrite.expand_guest_admission_rate("نسبتي ٦٩٪") != "نسبتي ٦٩٪"
    assert (
        query_rewrite.expand_guest_admission_rate("معدلي الجامعي 69%")
        == "معدلي الجامعي 69%"
    )
    assert (
        query_rewrite.expand_guest_admission_rate("معدل استمرار المنحة 69%")
        == "معدل استمرار المنحة 69%"
    )
    assert (
        query_rewrite.expand_guest_admission_rate("معدلي 69% شو منحة بقدر آخذ؟")
        == "معدلي 69% شو منحة بقدر آخذ؟"
    )
    assert query_rewrite.expand_guest_admission_rate(
        "معدلي 88؟"
    ) == "معدلي 88 شو التخصصات المتاحة إلي؟"
    assert query_rewrite.effective_conversation_question(
        "معدلي الجامعي 69%",
        "استعلام بحث موسّع",
    ) == "معدلي الجامعي 69%"


def test_blocking_guest_path_uses_the_bare_rate_retrieval_expansion(monkeypatch):
    bot = IUGChatbot.__new__(IUGChatbot)
    captured = {}

    def fake_chat(question, session_id, **kwargs):
        captured.update(question=question, session_id=session_id, **kwargs)
        return {"answer": "ok"}

    monkeypatch.setattr(bot, "chat_with_all_files", fake_chat)
    principal = Principal.guest("guest:test")

    result = bot.chat_as_principal(
        "معدلي 69%",
        principal,
        allowed_collections={"public"},
    )

    assert result == {"answer": "ok"}
    assert captured["question"] == "معدلي 69%"
    assert captured["retrieval_question"] != captured["question"]
    assert query_rewrite.has_admission_intent(captured["retrieval_question"])


def test_streaming_guest_path_uses_the_same_bare_rate_expansion(monkeypatch):
    bot = IUGChatbot.__new__(IUGChatbot)
    captured = {}

    def fake_chat(question, session_id, **kwargs):
        captured.update(question=question, session_id=session_id, **kwargs)
        return {"answer": "ok"}

    monkeypatch.setattr(bot, "chat_with_all_files", fake_chat)
    principal = Principal.guest("guest:test")

    assert "".join(bot.stream_answer(
        "معدلي 69%",
        principal,
        allowed_collections={"public"},
    )) == "ok"
    assert captured["retrieval_question"] != captured["question"]
    assert query_rewrite.has_admission_intent(captured["retrieval_question"])


def test_personalized_program_question_inherits_a_fresh_rate():
    history = [_turn("معدلي 69%")]

    frame, plan = build_query_plan("شو التخصصات المتاحة الي اذا", history)

    assert frame.context_mode == CONTEXT_FOLLOWUP
    assert frame.followup is True
    assert frame.rate == 69.0
    assert "معدلي 69%" in plan.standalone_query
    program_claim = next(
        claim for claim in plan.claims if claim.canonical_field == "programs"
    )
    assert program_claim.entity is None


def test_personalized_program_question_does_not_inherit_unrelated_history():
    history = [_turn("كيف أطلع كشف الدرجات؟")]

    frame, _plan = build_query_plan("شو التخصصات المتاحة الي اذا", history)

    assert frame.context_mode == CONTEXT_INDEPENDENT
    assert frame.followup is False
    assert frame.rate is None


def test_personalized_program_question_does_not_inherit_a_stale_rate():
    history = [_turn("معدلي 69%", age_seconds=60 * 60)]

    frame, _plan = build_query_plan("شو التخصصات المتاحة الي اذا", history)

    assert frame.context_mode == CONTEXT_INDEPENDENT
    assert frame.followup is False
    assert frame.rate is None


def test_relative_الي_inside_a_self_contained_question_is_not_a_followup():
    history = [_turn("معدلي 69%")]

    frame, _plan = build_query_plan(
        "شو التخصصات المتاحة الي في كلية العلوم؟",
        history,
    )

    assert frame.context_mode == CONTEXT_INDEPENDENT
    assert frame.followup is False


def test_dialect_list_reference_keeps_the_rate_across_the_three_turn_chain():
    history = [
        _turn("معدلي 69%"),
        _turn("شو التخصصات المتاحة الي اذا"),
    ]

    frame, plan = build_query_plan("بس هذول الي بقدر افوتهم؟", history)

    assert frame.context_mode == CONTEXT_FOLLOWUP
    assert frame.followup is True
    assert frame.rate == 69.0
    assert frame.reference == "شو التخصصات المتاحة الي اذا"
    assert "شو التخصصات المتاحه الي اذا" in plan.standalone_query
    assert "(المعدل: 69%)" in plan.standalone_query
    assert [(claim.canonical_field, claim.entity) for claim in plan.claims] == [
        ("programs", None)
    ]


def test_dialect_list_reference_without_a_fresh_anchor_is_ambiguous_not_followup():
    frame, _plan = build_query_plan("بس هدول الي بقدر افوتهم؟", [])

    assert frame.followup is False
    assert frame.rate is None


@pytest.mark.parametrize(
    "rate",
    [44, 65, 69, 70, 75, 77, 80, 88, 95, 100],
)
def test_rate_discovery_never_reintroduces_unfiltered_competitive_evidence(rate):
    assert not _allow_unbounded_admission_textual_support(
        targeted_digest=False,
        rate=rate,
    )


def test_named_program_and_unfiltered_admission_questions_keep_textual_support():
    assert _allow_unbounded_admission_textual_support(
        targeted_digest=True,
        rate=77,
    )
    assert _allow_unbounded_admission_textual_support(
        targeted_digest=False,
        rate=None,
    )


def test_rate_filtered_digest_keeps_program_names_for_the_llm():
    store = UploadedFilesStore()
    store._admissions._facts = [
        AdmissionFact(
            faculty="كلية الآداب",
            program="اللغة العربية",
            degree="بكالوريوس",
            branches=("علمي", "أدبي"),
            min_percentage=65,
            source="academic_programs",
            path="doc[0]",
        ),
        AdmissionFact(
            faculty="كلية الاقتصاد والعلوم الإدارية",
            program="المحاسبة بالعربية",
            degree="بكالوريوس",
            branches=("علمي", "أدبي"),
            min_percentage=65,
            source="academic_programs",
            path="doc[1]",
        ),
        AdmissionFact(
            faculty="كلية الاقتصاد والعلوم الإدارية",
            program="المحاسبة بالإنجليزية",
            degree="بكالوريوس",
            branches=("علمي", "أدبي"),
            min_percentage=70,
            source="academic_programs",
            path="doc[2]",
        ),
        AdmissionFact(
            faculty="كلية الهندسة",
            program="هندسة الحاسوب",
            degree="بكالوريوس",
            branches=("علمي",),
            min_percentage=80,
            source="academic_programs",
            path="doc[3]",
        ),
    ]

    lines = store.admission_context_lines(max_percentage=88)
    assert lines[0] == "[المصدر: academic_programs]"
    assert any(
        "كلية الآداب | البرامج: اللغة العربية" in line
        for line in lines
    )
    assert any(
        "البرامج: المحاسبة بالعربية" in line and "الحد الأدنى: 65%" in line
        for line in lines
    )
    assert any(
        "البرامج: المحاسبة بالإنجليزية" in line
        and "الحد الأدنى: 70%" in line
        for line in lines
    )
    assert any(
        "كلية الهندسة | البرامج: هندسة الحاسوب" in line
        and "الحد الأدنى: 80%" in line
        for line in lines
    )
    assert all("البرامج:" in line for line in lines if not line.startswith("["))
    assert all("الفروع:" in line for line in lines if not line.startswith("["))
