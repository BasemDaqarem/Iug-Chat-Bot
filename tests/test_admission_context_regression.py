import time

import pytest

from app import name_vocabulary, query_rewrite
from app.chatbot import IUGChatbot
from app.rag_preparation import _allow_unbounded_admission_textual_support
from app.conversation_frame import (
    CONTEXT_FOLLOWUP,
    CONTEXT_INDEPENDENT,
    build_query_plan,
)
from app.admissions import (
    ELIGIBILITY_EVALUATOR_VERSION,
    AdmissionFact,
    AdmissionResolution,
    EligibilityEvaluation,
    evaluate_eligible_programs,
    evaluate_eligibility,
    evaluate_program_constraints,
    extract_admission_facts,
)
from app.chunking import ChunkRecord
from app import answer_check
from app.rbac import Principal
from app.uploaded_files import UploadedFilesStore, _program_roster_from_records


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


def test_admission_year_is_inferred_from_one_unambiguous_answer_year():
    docs = [{
        "faculty_name": "كلية الطب",
        "program_name": "الطب البشري",
        "degree": "بكالوريوس",
        "answer_text": (
            "الحد الأدنى للتقدم لكلية الطب للعام 2026/2027 هو 90%."
        ),
        "admission_criteria": {
            "min_high_school_percentage": 90,
            "allowed_high_school_branches": ["علمي"],
        },
    }]

    facts = extract_admission_facts("academic_programs", docs)

    assert facts
    assert {fact.effective_year for fact in facts} == {"2026/2027"}


def test_admission_year_is_not_guessed_when_answer_mentions_two_years():
    docs = [{
        "faculty_name": "كلية الطب",
        "program_name": "الطب البشري",
        "degree": "بكالوريوس",
        "answer_text": "مقارنة 2025/2026 مع 2026/2027.",
        "admission_criteria": {
            "min_high_school_percentage": 90,
            "allowed_high_school_branches": ["علمي"],
        },
    }]

    facts = extract_admission_facts("academic_programs", docs)

    assert facts
    assert {fact.effective_year for fact in facts} == {""}


def test_branch_constraint_is_extracted_without_a_numeric_cutoff():
    docs = [{
        "data": {
            "faculty_name": "كلية الهندسة",
            "program_name": "مسار هندسي",
            "degree": "بكالوريوس",
            "admission_criteria": {},
            "allowed_high_school_branches": ["علمي فقط"],
        },
    }]

    facts = extract_admission_facts("academic_programs", docs)

    assert len(facts) == 1
    [fact] = facts
    assert fact.program == "مسار هندسي"
    assert fact.branches == ("علمي",)
    assert fact.min_percentage is None
    assert fact.path.endswith("allowed_high_school_branches")


def test_authorized_engineering_catalog_contributes_all_fifteen_programs():
    programs = [f"برنامج هندسي {index:02d}" for index in range(1, 16)]
    roster = _program_roster_from_records([{
        "record_type": "program_catalog",
        "scope": {
            "faculty": "كلية الهندسة",
            "degree_level": "bachelor",
        },
        "data": {
            "faculty_name": "كلية الهندسة",
            "degree_level": "bachelor",
            "program_count": 15,
            "programs": programs,
        },
    }])

    assert len(roster) == 15
    assert {item["program"] for item in roster} == set(programs)
    assert {item["degree_level"] for item in roster} == {"bachelor"}


def test_specific_numeric_criteria_prevents_broader_branch_duplication():
    docs = [{
        "data": {
            "faculty_name": "كلية الهندسة",
            "program_name": "برنامج هندسي",
            "degree": "بكالوريوس",
            "admission_criteria": {
                "min_high_school_percentage": 80,
                "allowed_high_school_branches": ["علمي فقط"],
            },
            "allowed_high_school_branches": ["علمي", "صناعي"],
        },
    }]

    facts = extract_admission_facts("academic_programs", docs)

    assert len(facts) == 1
    [fact] = facts
    assert fact.min_percentage == 80
    assert fact.branches == ("علمي",)


def test_structured_competitive_fact_keeps_exact_record_narrative():
    store = UploadedFilesStore()
    fact = AdmissionFact(
        faculty="كلية الطب",
        program="الطب البشري",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=90,
        source="academic_programs",
        path="doc[7].data.admission_criteria.min_high_school_percentage",
        effective_year="2026/2027",
        doc_index=7,
    )
    matching = ChunkRecord(
        text=(
            "الحد الأدنى للتقدم 90%. يتيح تقديم الطلب ودخول اختبار "
            "القدرات، والقبول النهائي تنافسي."
        ),
        chunk_id="medicine#chunk0",
        parent_id="medicine#parent",
        source="academic_programs",
        doc_index=7,
        kind="overview",
        parent_text="",
        metadata={},
    )
    unrelated = ChunkRecord(
        text="برنامج آخر بحد أدنى رقمي فقط.",
        chunk_id="other#chunk0",
        parent_id="other#parent",
        source="academic_programs",
        doc_index=8,
        kind="overview",
        parent_text="",
        metadata={},
    )
    store._chunk_records = {"academic_programs": [matching, unrelated]}
    resolution = AdmissionResolution("الطب: 90%", (fact,))

    support = store.admission_textual_support(resolution)

    assert support == [matching.text]


def test_competitive_preliminary_threshold_requires_full_current_caveat():
    source = (
        "الحد الأدنى للتقدم للعام 2026/2027 هو 90% للفرع العلمي. "
        "يتيح تقديم الطلب ودخول اختبار القدرات، والقبول النهائي تنافسي."
    )
    incomplete = "مفتاح الطب للعام 2026/2027 هو 90% للفرع العلمي."
    complete = (
        "الحد الأدنى للتقدم هو 90% للفرع العلمي، ويتيح تقديم الطلب ودخول "
        "اختبار القدرات، ولا يعني القبول النهائي؛ فالقبول تنافسي."
    )

    assert answer_check.missing_competitive_admission_caveat(
        "كم مفتاح قبول الطب؟", incomplete, [source]
    )
    assert not answer_check.missing_competitive_admission_caveat(
        "كم مفتاح قبول الطب؟", complete, [source]
    )
    issues = answer_check.problems(
        incomplete,
        sources=[source],
        excluded=[],
        asked_level="bachelor",
        question="كم مفتاح قبول الطب؟",
        entity_terms=["الطب"],
        evidence_sufficient=True,
    )
    assert any("الحد الأدنى للتقدم" in issue for issue in issues)
    assert all("91%" not in issue and "2025/2026" not in issue for issue in issues)


def test_eligibility_instruction_does_not_turn_missing_branch_into_rejection():
    fact = AdmissionFact(
        faculty="كلية الطب",
        program="الطب البشري",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=90,
        source="academic_programs",
        path="data.admission_criteria",
        effective_year="2026/2027",
    )
    program = evaluate_program_constraints(
        [fact], rate=81, branch=None, degree="bachelor",
        provenance=None, requested_years=[],
    )
    assert program is not None
    evaluation = EligibilityEvaluation(
        target="الطب البشري",
        target_kind="program",
        aggregate_status="ineligible",
        final_eligible=False,
        evaluations=(program,),
        facts=(fact,),
        completeness_verified=True,
        missing_program_rule_count=0,
        known_program_count=1,
    )

    instruction = evaluation.generation_instruction()

    assert "لا تعامل «غير مقدم» كفشل" in instruction
    assert "إذا كنت من العلمي" in instruction
    assert "بلوغ 90% على الأقل شرط لازم" in instruction
    assert "لا أنه ضمان للقبول النهائي" in instruction


def test_dialect_cutoff_question_keeps_only_the_program_as_entity():
    frame, plan = build_query_plan(
        "تنسيق الطب كام لتوجيهي 2026/2027؟",
        [],
    )

    [claim] = plan.claims
    assert frame.degree_level == "bachelor"
    assert claim.canonical_field == "admission_cutoff"
    assert claim.entity == "الطب"
    assert plan.is_list_question is False


def test_named_eligibility_question_does_not_put_verbs_in_program_entity():
    frame, plan = build_query_plan(
        "معدلي 89% هل أستطيع التقدم لكلية الطب؟",
        [],
    )

    [claim] = plan.claims
    assert frame.rate == 89
    assert claim.canonical_field == "admission_cutoff"
    assert claim.entity == "الطب"


@pytest.mark.parametrize(
    (
        "rate", "branch", "expected", "rate_satisfied",
        "branch_satisfied",
    ),
    [
        (87, "أدبي", False, True, False),
        (75, "علمي", False, False, True),
        (87, "علمي", True, True, True),
        (75, "أدبي", False, False, False),
    ],
)
def test_structured_eligibility_enforces_all_applicable_constraints(
    rate, branch, expected, rate_satisfied, branch_satisfied
):
    fact = AdmissionFact(
        faculty="كلية الهندسة",
        program="هندسة الحاسوب",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=80,
        source="academic_programs",
        path="doc[0]",
    )

    evaluation = evaluate_eligibility(
        [fact],
        target="هندسة الحاسوب",
        target_kind="program",
        rate=rate,
        branch=branch,
        degree="bachelor",
        provenance={
            "rate": {"source": "current_explicit"},
            "branch": {"source": "current_explicit"},
        },
    )

    assert evaluation is not None
    assert evaluation.final_eligible is expected
    [program] = evaluation.evaluations
    assert program.constraints["rate"]["satisfied"] is rate_satisfied
    assert program.constraints["branch"]["satisfied"] is branch_satisfied
    assert program.constraints["rate"]["source"] == "current_explicit"
    assert program.constraints["branch"]["source"] == "current_explicit"


@pytest.mark.parametrize(
    ("rate", "branch", "expected"),
    [
        (87, "أدبي", False),   # rate passes; branch fails
        (75, "علمي", False),   # branch passes; rate fails
        (87, "علمي", True),    # every represented constraint passes
    ],
)
def test_targeted_and_discovery_use_the_same_constraint_kernel(
    rate, branch, expected,
):
    fact = AdmissionFact(
        faculty="كلية الهندسة",
        program="هندسة الحاسوب",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=80,
        source="academic_programs",
        path="doc[0]",
        effective_year="2026/2027",
    )

    targeted = evaluate_eligibility(
        [fact],
        target="هندسة الحاسوب",
        target_kind="program",
        rate=rate,
        branch=branch,
        degree="bachelor",
    )
    discovery = evaluate_eligible_programs(
        [fact],
        rate=rate,
        branch=branch,
        degree="bachelor",
    )

    assert targeted is not None
    assert discovery is not None
    assert targeted.evaluator_version == discovery.evaluator_version
    assert targeted.evaluator_version == ELIGIBILITY_EVALUATOR_VERSION
    assert targeted.evaluations[0].evaluator_version == (
        discovery.evaluations[0].evaluator_version
    )
    assert targeted.final_eligible is expected
    assert ("هندسة الحاسوب" in {
        item.program for item in discovery.members
    }) is expected


@pytest.mark.parametrize(
    ("faculty", "program"),
    [
        ("كلية الهندسة", "هندسة الحاسوب"),
        ("كلية الطب", "الطب البشري"),
    ],
)
def test_branch_only_scientific_rule_never_admits_literary_in_either_path(
    faculty, program,
):
    fact = AdmissionFact(
        faculty=faculty,
        program=program,
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=None,
        source="academic_programs",
        path="doc[0].allowed_high_school_branches",
    )

    literary_targeted = evaluate_eligibility(
        [fact], target=program, target_kind="program", rate=100,
        branch="أدبي", degree="bachelor",
    )
    literary_discovery = evaluate_eligible_programs(
        [fact], rate=100, branch="أدبي", degree="bachelor",
    )
    scientific_targeted = evaluate_eligibility(
        [fact], target=program, target_kind="program", rate=100,
        branch="علمي", degree="bachelor",
    )
    scientific_discovery = evaluate_eligible_programs(
        [fact], rate=100, branch="علمي", degree="bachelor",
    )

    assert literary_targeted is not None
    assert literary_discovery is not None
    assert literary_targeted.final_eligible is False
    assert literary_discovery.members == ()
    assert literary_discovery.completeness_verified is True

    # A compatible branch cannot manufacture a positive decision when its
    # numeric threshold is genuinely absent.
    assert scientific_targeted is not None
    assert scientific_discovery is not None
    assert scientific_targeted.final_eligible is None
    assert scientific_discovery.members == ()
    assert scientific_discovery.completeness_verified is False
    assert scientific_discovery.indeterminate_programs == (program,)


def test_discovery_does_not_claim_complete_when_catalog_program_lacks_rules():
    fact = AdmissionFact(
        faculty="كلية الهندسة",
        program="هندسة الحاسوب",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=80,
        source="academic_programs",
        path="doc[0]",
    )
    roster = [
        {
            "faculty": "كلية الهندسة",
            "program": "هندسة الحاسوب",
            "degree_level": "bachelor",
        },
        {
            "faculty": "كلية الهندسة",
            "program": "هندسة الميكاترونكس",
            "degree_level": "bachelor",
        },
    ]

    result = evaluate_eligible_programs(
        [fact],
        rate=90,
        branch="علمي",
        degree="bachelor",
        program_roster=roster,
    )

    assert result is not None
    assert result.authorized_program_count == 2
    assert result.unevaluated_programs == ("هندسة الميكاترونكس",)
    assert result.completeness_verified is False
    assert [member.program for member in result.members] == ["هندسة الحاسوب"]


def test_latest_admission_version_is_selected_before_branch_evaluation():
    facts = [
        AdmissionFact(
            faculty="كلية الهندسة",
            program="هندسة الحاسوب",
            degree="بكالوريوس",
            branches=("أدبي",),
            min_percentage=75,
            source="academic_programs",
            path="doc[0]",
            effective_year="2025/2026",
        ),
        AdmissionFact(
            faculty="كلية الهندسة",
            program="هندسة الحاسوب",
            degree="بكالوريوس",
            branches=("علمي",),
            min_percentage=80,
            source="academic_programs",
            path="doc[1]",
            effective_year="2026/2027",
        ),
    ]

    evaluation = evaluate_eligibility(
        facts,
        target="هندسة الحاسوب",
        target_kind="program",
        rate=87,
        branch="أدبي",
        degree="bachelor",
    )

    assert evaluation is not None
    [program] = evaluation.evaluations
    assert program.effective_year == "2026/2027"
    assert program.constraints["rate"]["required_value"] == 80
    assert program.constraints["branch"]["satisfied"] is False
    assert program.final_eligible is False


def test_faculty_eligibility_aggregates_underlying_program_rules():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {"scope": {
            "faculty": "كلية الهندسة", "program": "برنامج ألف",
            "degree_level": "bachelor",
        }},
        {"scope": {
            "faculty": "كلية الهندسة", "program": "برنامج باء",
            "degree_level": "bachelor",
        }},
    ]))
    facts = [
        AdmissionFact(
            faculty="كلية الهندسة",
            program="برنامج ألف",
            degree="بكالوريوس",
            branches=("أدبي",),
            min_percentage=80,
            source="academic_programs",
            path="doc[0]",
        ),
        AdmissionFact(
            faculty="كلية الهندسة",
            program="برنامج باء",
            degree="بكالوريوس",
            branches=("علمي",),
            min_percentage=65,
            source="academic_programs",
            path="doc[1]",
        ),
    ]
    try:
        evaluation = evaluate_eligibility(
            facts,
            target="كلية الهندسة",
            target_kind="faculty",
            rate=87,
            branch="أدبي",
            degree="bachelor",
        )

        assert evaluation is not None
        assert evaluation.aggregate_status == "eligible_for_some"
        assert evaluation.final_eligible is None
        assert evaluation.completeness_verified is True
        assert [item.final_eligible for item in evaluation.evaluations] == [
            True, False
        ]
    finally:
        name_vocabulary.install(previous)


def test_faculty_branch_failure_covers_numeric_and_branch_only_programs():
    programs = tuple(f"برنامج هندسي {index:02d}" for index in range(1, 16))
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([{
        "record_type": "program_catalog",
        "scope": {
            "faculty": "كلية الهندسة",
            "degree_level": "bachelor",
        },
        "data": {
            "faculty_name": "كلية الهندسة",
            "degree_level": "bachelor",
            "program_count": 15,
            "programs": list(programs),
        },
    }]))
    facts = [
        AdmissionFact(
            faculty="كلية الهندسة",
            program=program,
            degree="بكالوريوس",
            branches=("علمي",),
            min_percentage=80 if index <= 11 else None,
            source="academic_programs",
            path=f"doc[{index}]",
        )
        for index, program in enumerate(programs, start=1)
    ]
    try:
        evaluation = evaluate_eligibility(
            facts,
            target="كلية الهندسة",
            target_kind="faculty",
            rate=87,
            branch="أدبي",
            degree="bachelor",
        )

        assert evaluation is not None
        assert evaluation.known_program_count == 15
        assert len(evaluation.evaluations) == 15
        assert evaluation.missing_program_rule_count == 0
        assert evaluation.unevaluated_programs == ()
        assert evaluation.indeterminate_programs == ()
        assert evaluation.completeness_verified is True
        assert evaluation.aggregate_status == "eligible_for_none"
        assert evaluation.final_eligible is False
        assert all(
            item.constraints["branch"]["satisfied"] is False
            for item in evaluation.evaluations
        )
        branch_only = evaluation.evaluations[-4:]
        assert all(
            item.constraints["rate"]["applicable"] is False
            and item.final_eligible is False
            and item.evidence_state == "SUPPORTED"
            for item in branch_only
        )
        metadata = evaluation.as_trace_metadata()
        assert metadata["known_program_count"] == 15
        assert metadata["evaluated_program_count"] == 15
        assert metadata["not_evaluated_count"] == 0
        assert "تغطية التقييم: 15 من 15" in evaluation.prompt_block()
        assert "غطى 15 من 15 برنامجاً" in evaluation.generation_instruction()

        branch_passes = evaluate_eligibility(
            facts,
            target="كلية الهندسة",
            target_kind="faculty",
            rate=87,
            branch="علمي",
            degree="bachelor",
        )
        assert branch_passes is not None
        assert branch_passes.completeness_verified is False
        assert branch_passes.final_eligible is None
        assert branch_passes.aggregate_status == "eligible_for_some"
        assert branch_passes.unevaluated_programs == ()
        assert branch_passes.indeterminate_programs == programs[-4:]
        assert branch_passes.as_trace_metadata()["indeterminate_count"] == 4
        assert "وبقي 4 غير محسوم" in branch_passes.generation_instruction()
    finally:
        name_vocabulary.install(previous)


def test_faculty_wide_rejection_requires_complete_program_rule_coverage():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {"scope": {
            "faculty": "كلية الهندسة", "program": program,
            "degree_level": "bachelor",
        }}
        for program in ("برنامج ألف", "برنامج باء", "برنامج جيم")
    ]))
    facts = [
        AdmissionFact(
            faculty="كلية الهندسة",
            program=program,
            degree="بكالوريوس",
            branches=("علمي",),
            min_percentage=80,
            source="academic_programs",
            path=f"doc[{index}]",
        )
        for index, program in enumerate(("برنامج ألف", "برنامج باء"))
    ]
    try:
        evaluation = evaluate_eligibility(
            facts,
            target="كلية الهندسة",
            target_kind="faculty",
            rate=70,
            branch="علمي",
            degree="bachelor",
        )

        assert evaluation is not None
        assert evaluation.completeness_verified is False
        assert evaluation.missing_program_rule_count == 1
        assert evaluation.aggregate_status == "insufficient"
        assert evaluation.final_eligible is None
        prompt = evaluation.prompt_block()
        assert "لا تحكم على الكلية/الهدف كله" in prompt
        assert "برنامجاً" in prompt
    finally:
        name_vocabulary.install(previous)


def test_eligibility_prompt_makes_structured_result_authoritative():
    fact = AdmissionFact(
        faculty="كلية الهندسة",
        program="هندسة الحاسوب",
        degree="بكالوريوس",
        branches=("علمي",),
        min_percentage=80,
        source="academic_programs",
        path="doc[0]",
    )
    evaluation = evaluate_eligibility(
        [fact],
        target="هندسة الحاسوب",
        target_kind="program",
        rate=87,
        branch="أدبي",
        degree="bachelor",
    )

    assert evaluation is not None
    prompt = evaluation.prompt_block()
    assert "قيد المعدل" in prompt
    assert "قيد الفرع" in prompt
    assert "النتيجة النهائية للبرنامج: لا" in prompt
    assert "لا تعِد حساب الأهلية" in prompt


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
