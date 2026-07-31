import json
from pathlib import Path

from app import answer_check, kb_v2, query_rewrite
from app.chatbot import IUGChatbot
from app.chunking import ChunkRecord
from app.conversation_frame import build_query_plan
from app.evidence_contract import _claim_entity_terms
from app.uploaded_files import UploadedFilesStore


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "exports" / "admissions_and_registration.json"
ACADEMIC_PROGRAMS = ROOT / "exports" / "academic_programs.json"


def test_same_turn_lost_certificate_question_is_planned_not_clarified():
    _frame, plan = build_query_plan(
        "فقدت شهادة الثانوية، هل يقبل كشف مصدق بدلاً منها؟",
        [],
    )

    assert plan.requires_clarification is False
    assert plan.needs_semantic_planner is False
    assert len(plan.claims) == 1
    assert plan.claims[0].canonical_field == "requirements"
    assert plan.claims[0].entity is None
    assert "فقدت شهادة الثانوية" in plan.claims[0].retrieval_query
    assert "كشف مصدق" in plan.claims[0].retrieval_query


def test_same_turn_interview_alternative_keeps_its_explicit_anchor():
    _frame, plan = build_query_plan(
        "لا أستطيع حضور مقابلة القبول المطلوبة وجاهياً، ما البديل؟",
        [],
    )

    assert plan.requires_clarification is False
    assert plan.needs_semantic_planner is False
    assert len(plan.claims) == 1
    assert plan.claims[0].canonical_field == "requirements"
    assert plan.claims[0].entity is None
    assert "مقابلة القبول" in plan.claims[0].retrieval_query
    assert "ما البديل" in plan.claims[0].retrieval_query


def test_student_letter_question_does_not_turn_extract_into_graduation():
    frame, plan = build_query_plan(
        "أنا طالب حالي وأحتاج إفادة طالب رسمية للسفارة، كيف أستخرجها؟",
        [],
    )

    assert frame.active_topic != "تخرج"
    assert plan.requires_clarification is False
    assert len(plan.claims) == 1
    assert plan.claims[0].canonical_field == "procedures"
    assert "إفادة طالب رسمية للسفارة" in plan.claims[0].retrieval_query


def test_procedure_filter_includes_external_admission_knowledge():
    _frame, plan = build_query_plan(
        "كيف أصدق شهادة الثانوية الصادرة من مصر؟",
        [],
    )
    metadata_filter = IUGChatbot._metadata_filter_for_claim(
        plan,
        plan.claims[0],
    )

    assert "admission_knowledge" in metadata_filter["record_types"]
    assert "admission_rule" in metadata_filter["record_types"]


def test_medicine_audience_words_do_not_become_program_entity_terms():
    _frame, plan = build_query_plan(
        "كم مفتاح قبول الطب البشري للطلاب والطالبات؟",
        [],
    )
    metadata_filter = IUGChatbot._metadata_filter_for_claim(
        plan,
        plan.claims[0],
    )

    assert metadata_filter["entity"] == "الطب البشري"
    assert _claim_entity_terms(plan.claims[0].entity) == ["الطب", "بشري"]


def test_unknown_policy_guard_rejects_categorical_denial():
    evidence = [
        "لا يمكن من البيانات الحالية الجزم بأنها مسموحة أو ممنوعة. "
        "عدم وجود سياسة موثقة لا يعني المنع ولا القبول."
    ]

    assert answer_check.unresolved_policy_overclaim(
        "لا يُسمح بإرسال نسخة إلكترونية مؤقتة.",
        evidence,
        question="هل أستطيع إرسال نسخة إلكترونية مؤقتة؟",
    )
    assert not answer_check.unresolved_policy_overclaim(
        "لا يمكن الجزم من البيانات الحالية إن كانت النسخة المؤقتة "
        "مسموحة أو ممنوعة؛ راجع عمادة القبول والتسجيل.",
        evidence,
        question="هل أستطيع إرسال نسخة إلكترونية مؤقتة؟",
    )
    assert not answer_check.unresolved_policy_overclaim(
        "صدّق الشهادة لدى الجهات الواردة في الدليل.",
        evidence,
        question="كيف أصدق شهادة الثانوية الصادرة من مصر؟",
    )


def test_unknown_translation_policy_does_not_become_not_required():
    evidence = [
        "لا تحسم الملفات الحالية اشتراط مترجم محلف، لذلك لا يمكن الجزم "
        "بأنه مطلوب أو غير مطلوب."
    ]

    assert answer_check.unresolved_policy_overclaim(
        "لا يلزم مترجم محلف لترجمة الشهادة.",
        evidence,
        question="هل يلزم مترجم محلف؟",
    )
    assert not answer_check.unresolved_policy_overclaim(
        "لا تحسم الملفات الحالية اشتراط مترجم محلف؛ راجع العمادة.",
        evidence,
        question="هل يلزم مترجم محلف؟",
    )


def test_unknown_visa_letter_policy_does_not_become_bare_no():
    evidence = [
        "لا تتضمن الملفات الحالية سياسة تثبت أو تنفي إصدار الجامعة كتاب "
        "قبول مخصصاً للسفارات أو معاملات الفيزا."
    ]

    assert answer_check.unresolved_policy_overclaim(
        "لا.",
        evidence,
        question="هل تصدر الجامعة كتاب قبول لأغراض الفيزا؟",
    )
    assert answer_check.unresolved_policy_overclaim(
        "للحصول على كتاب قبول للفيزا يجب عليك طلبه من العمادة.",
        evidence,
        question="كيف أحصل على إثبات قبول رسمي للسفارة؟",
    )


def test_cohort_rate_guard_keeps_threshold_with_its_row():
    evidence = [
        "لحملة الأرقام الجامعية 2017 فأقل: من معدله التراكمي 80 فأعلى "
        "يسجل 22 ساعة. لحملة الأرقام 2018 فأعلى: من معدله 90 فأعلى "
        "يسجل 21 ساعة."
    ]
    wrong = (
        "2017 فأقل: المعدل التراكمي 80 فأعلى، 22 ساعة.\n"
        "2018 فأعلى: المعدل التراكمي 80 فأعلى، 21 ساعة."
    )
    correct = (
        "2017 فأقل: المعدل التراكمي 80 فأعلى، 22 ساعة.\n"
        "2018 فأعلى: المعدل التراكمي 90 فأعلى، 21 ساعة."
    )

    assert answer_check.contradicted_cohort_rate_thresholds(
        wrong, evidence
    ) == ["2018 فأعلى: ذُكر [80] والدليل يسند [90]"]
    assert not answer_check.contradicted_cohort_rate_thresholds(
        correct, evidence
    )
    wrong_with_percent = (
        "2017 فأقل: المعدل التراكمي 80% فأعلى، 22 ساعة.\n"
        "2018 فأعلى: المعدل التراكمي 80% فأعلى، 21 ساعة."
    )
    assert answer_check.contradicted_cohort_rate_thresholds(
        wrong_with_percent, evidence
    ) == ["2018 فأعلى: ذُكر [80] والدليل يسند [90]"]
    wrong_with_comparison = (
        "2017 أو أقل: المعدل التراكمي ≥80%، 22 ساعة.\n"
        "2018 أو أعلى: المعدل التراكمي ≥80%، 21 ساعة."
    )
    assert answer_check.contradicted_cohort_rate_thresholds(
        wrong_with_comparison, evidence
    ) == ["2018 فأعلى: ذُكر [80] والدليل يسند [90]"]


def test_routing_only_record_rejects_invented_approval_chain():
    evidence = [
        "هذه جهات بدء للمعاملة فقط؛ ولا توثق البيانات الحالية تسلسل "
        "المراجعة أو الإحالة أو صاحب الموافقة النهائية."
    ]

    assert answer_check.invented_routing_sequence(
        "ابدأ بالقسم ثم يرفع الطلب إلى الكلية، وفي النهاية يعتمد العميد الطلب.",
        evidence,
    )
    assert answer_check.invented_routing_sequence(
        "ابدأ بالعمادة، ثم تحيل المعاملة إلى القسم المختص.",
        evidence,
    )
    assert not answer_check.invented_routing_sequence(
        "ابدأ بالقسم أو الكلية، أما صاحب الموافقة النهائية فغير موثق.",
        evidence,
    )


def test_self_disclaimed_neighbor_does_not_replace_exact_course_equivalency():
    exact = (
        "إذا أردت معادلة مساق فتواصل مع المرشد الأكاديمي أو الموظف "
        "المختص بالمعادلات."
    )
    neighboring = (
        "الجهة المختصة بالاستثناء الأكاديمي. ملاحظات: هذا السجل لا يحدد "
        "جهة معادلة المساقات؛ يُرجع إلى دليل المعادلة."
    )

    kept, removed = query_rewrite.remove_self_disclaimed_chunks(
        "مين يعتمد معادلة المساقات؟",
        [neighboring, exact],
    )

    assert kept == [exact]
    assert removed == 1


def test_personalized_admission_options_keep_rate_in_lead():
    answer_without_rate = (
        "كلية أصول الدين — مفتاح القبول 65%.\n"
        "كلية العلوم الصحية — مفتاح القبول 70%."
    )
    answer_with_rate = (
        "الكليات التي يتيحها معدل 77% هي:\n"
        "كلية أصول الدين — مفتاح القبول 65%."
    )

    assert answer_check.missing_personalized_admission_rate_lead(
        "معدلي 77",
        answer_without_rate,
    )
    assert not answer_check.missing_personalized_admission_rate_lead(
        "معدلي 77",
        answer_with_rate,
    )


def _record(text: str, canonical_id: str, index: int) -> ChunkRecord:
    return ChunkRecord(
        text=text,
        chunk_id=f"{canonical_id}#v1#chunk0",
        parent_id=f"{canonical_id}#v1#parent",
        source="admissions_and_registration",
        doc_index=index,
        kind="overview",
        parent_text="",
        metadata={
            "canonical_id": canonical_id,
            "record_type": "faq",
            "domain": "documents",
        },
    )


def test_projected_context_retains_constituent_canonical_metadata():
    first_text = (
        "[ملف: admissions_and_registration]\n"
        "بدائل وثيقة الثانوية في طلب القبول\n"
        "لا يمكن الجزم بالسماح أو المنع.\n"
        "النطاق: degree_level: bachelor"
    )
    second_text = (
        "[ملف: admissions_and_registration]\n"
        "ترجمة المؤهل الثانوي الأجنبي\n"
        "لا تحسم الملفات اشتراط الترجمة.\n"
        "النطاق: degree_level: bachelor"
    )
    store = UploadedFilesStore()
    first = _record(first_text, "faq_gap_documents", 0)
    second = _record(second_text, "faq_gap_translation", 1)
    store._chunk_records = {
        "admissions_and_registration": [first, second],
    }
    store._chunks = {
        "admissions_and_registration": [first_text, second_text],
    }
    store._v2_meta = {
        "admissions_and_registration": [
            dict(first.metadata),
            dict(second.metadata),
        ],
    }
    projected = (
        "[إسقاط حقلي من المقاطع؛ القيم منقولة حرفياً]\n"
        "[ملف: admissions_and_registration]\n"
        "بدائل وثيقة الثانوية في طلب القبول\n"
        "لا يمكن الجزم بالسماح أو المنع.\n\n"
        "[ملف: admissions_and_registration]\n"
        "ترجمة المؤهل الثانوي الأجنبي\n"
        "لا تحسم الملفات اشتراط الترجمة."
    )

    metadata = store.candidate_metadata_for_chunks([projected])

    assert len(metadata) == 1
    assert metadata[0]["canonical_id"] == "faq_gap_documents"
    assert metadata[0]["canonical_ids"] == [
        "faq_gap_documents",
        "faq_gap_translation",
    ]
    assert [
        item["canonical_id"] for item in metadata[0]["constituents"]
    ] == ["faq_gap_documents", "faq_gap_translation"]


def test_structured_admission_fact_retains_program_canonical_metadata():
    store = UploadedFilesStore()
    bachelor = ChunkRecord(
        text="[ملف: academic_programs]\nالطب البشري — بكالوريوس",
        chunk_id="academic_program_medicine#v1#chunk0",
        parent_id="academic_program_medicine#v1#parent",
        source="academic_programs",
        doc_index=1,
        kind="overview",
        parent_text="",
        metadata={
            "canonical_id": "academic_program_medicine",
            "record_type": "academic_program",
            "domain": "academic_programs",
            "program": "الطب البشري",
            "degree_level": "bachelor",
        },
    )
    doctorate = ChunkRecord(
        text="[ملف: academic_programs]\nالطب البشري — دكتوراه",
        chunk_id="academic_program_medicine_phd#v1#chunk0",
        parent_id="academic_program_medicine_phd#v1#parent",
        source="academic_programs",
        doc_index=2,
        kind="overview",
        parent_text="",
        metadata={
            "canonical_id": "academic_program_medicine_phd",
            "record_type": "academic_program",
            "domain": "academic_programs",
            "program": "الطب البشري",
            "degree_level": "phd",
        },
    )
    store._chunk_records = {
        "academic_programs": [bachelor, doctorate],
    }
    store._chunks = {
        "academic_programs": [bachelor.text, doctorate.text],
    }
    store._v2_meta = {
        "academic_programs": [
            dict(bachelor.metadata),
            dict(doctorate.metadata),
        ],
    }
    structured = (
        "[نتيجة قبول منظمة محسوبة من حقائق الجامعة]\n"
        "برنامج الطب البشري (بكالوريوس): 95% لـعلمي. "
        "المصادر: academic_programs."
    )

    [metadata] = store.candidate_metadata_for_chunks([structured])

    assert metadata["canonical_id"] == "academic_program_medicine"
    assert metadata["canonical_ids"] == ["academic_program_medicine"]
    assert metadata["metadata_match"] == "structured_admission_fact"


def test_unrelated_synthetic_context_does_not_get_false_metadata():
    store = UploadedFilesStore()
    text = (
        "[ملف: admissions_and_registration]\n"
        "سجل محدد\n"
        "جواب محدد لهذا السجل."
    )
    record = _record(text, "specific_record", 0)
    store._chunk_records = {"admissions_and_registration": [record]}
    store._chunks = {"admissions_and_registration": [text]}
    store._v2_meta = {
        "admissions_and_registration": [dict(record.metadata)]
    }

    metadata = store.candidate_metadata_for_chunks([
        "[نتيجة منظمة]\nمعلومة أخرى لا تطابق السجل."
    ])

    assert metadata == [{
        "chunk_id": None,
        "parent_id": None,
        "source": None,
        "doc_index": None,
        "kind": None,
    }]


def test_candidate_file_is_valid_and_new_records_stay_narrow():
    documents = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    kb_v2.validate_records(documents)
    new_records = {
        item["canonical_id"]: item
        for item in documents
        if str(item.get("canonical_id") or "").startswith("faq_gap_")
    }

    assert len(documents) == 96
    assert len(new_records) == 9
    secondary = new_records["faq_gap_secondary_document_exceptions_2026"]
    assert "لا يعني المنع ولا القبول" in secondary["answer_text"]
    translation = new_records["faq_gap_foreign_secondary_translation_2026"]
    assert "لا يجيب عن خطوات تصديق أصل الشهادة" in translation["answer_text"]
    labs = new_records["faq_gap_computer_engineering_labs_2026"]
    assert "program" not in labs["scope"]
    assert "faculty" not in labs["scope"]
    assert "رسوم البرنامج" in labs["notes"][0]
    exception = new_records["faq_gap_academic_exception_authority_2026"]
    assert any("معادلة المساقات" in note for note in exception["notes"])


def test_academic_program_projection_prefers_structured_degree_on_conflict():
    records = json.loads(ACADEMIC_PROGRAMS.read_text(encoding="utf-8"))
    computer_engineering = next(
        item
        for item in records
        if item["canonical_id"] == "academic_program_ade694e9a6ae"
    )
    assert computer_engineering["scope"]["degree_level"] == "doctorate"
    assert computer_engineering["data"]["degree_level"] == "bachelor"

    [chunk] = kb_v2.build_projection(
        [computer_engineering],
        "academic_programs",
    )

    assert chunk.metadata["degree_level"] == "bachelor"
    assert "degree_level: bachelor" in chunk.evidence_text
    assert "degree_level: doctorate" not in chunk.evidence_text
