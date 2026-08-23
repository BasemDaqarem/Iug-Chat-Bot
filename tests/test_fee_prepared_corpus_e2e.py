# -*- coding: utf-8 -*-
"""نهاية-إلى-نهاية على مدوّنة v2 محضَّرة: L1-12/L3-01 بلا شبكة ولا Mongo.

المدوّنة المحضَّرة تحاكي ما تؤكده الملاحظة الحية: سجل الرسوم الثابتة
(13 ديناراً بالمثال الموثّق 13 + 18×15 = 283) موجود في الفهرس، وصفوف
رسوم ساعة الآداب (18) موجودة — وكانت طبقة الفتحات/الفلترة تُخفيها.
التضمين يُستبدل بمتجهات محلية حتمية (حقن كلمات ممهدة) لأن مزوّد التضمين
بعيد عن بيئة الاختبار؛ المسار نفسه (فلتر ← اندماج كثيف/BM25 ← دمج
الادعاءات ← عقد الأدلة) هو ما يُختبر كما يعمل حياً.
"""
import numpy as np
import pytest

from app import config, embeddings, name_vocabulary
from app.chatbot import IUGChatbot
from app.conversation_frame import build_query_plan
from app.evidence_contract import build_evidence_map
from app.kb_v2 import build_projection
from app.rag_retrieval import (
    search_all_for_question,
    search_claims_for_plan,
)
from app.uploaded_files import UploadedFilesStore

Q_FIXED_FEE = "كم الرسوم الثابتة الفصلية في الجامعة؟"
Q_ARTS_SEMESTER = (
    "أنا طالب آداب ومسجل 15 ساعة هذا الفصل، "
    "كم بكلفني الفصل كامل مع الثوابت؟"
)

_DIM = 512


def _fake_vec(text):
    import hashlib

    from app.text_norm import tokenize

    vector = np.zeros(_DIM, dtype=np.float32)
    counts = {}
    for token in tokenize(text):
        counts[token] = counts.get(token, 0) + 1
    for token, count in counts.items():
        index = int.from_bytes(
            hashlib.sha256(token.encode("utf-8")).digest()[:4], "big"
        ) % _DIM
        vector[index] += 1.0 + np.log(count)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _v2_record(**fields):
    record = {
        "schema_version": "iug_kb_v2",
        "language": "ar",
        "institution": "الجامعة الإسلامية بغزة",
        "audience": ["public"],
        "scope": {},
        "conditions": [],
        "notes": [],
        "contact": {},
        "sources": [{"source_type": "official_uploaded_document"}],
        "relations": [],
        "validity": {"status": "active", "verified_at": "2026-08-20"},
        "governance": {
            "version": 1,
            "is_canonical": True,
            "access_scope": "public",
            "source_priority": "official",
        },
        "retrieval": {"contextual_text": ""},
    }
    record.update(fields)
    record["record_id"] = fields["canonical_id"] + "_v1"
    record.setdefault("retrieval", {}).setdefault("contextual_text", "")
    return record


def _fixed_fee_record():
    return _v2_record(
        canonical_id="semester_fixed_fee",
        record_type="faq",
        domain="fees",
        subdomain="fixed_semester_fee",
        title="الرسوم الثابتة الفصلية",
        data={
            "fixed_fee_per_semester": 13,
            "currency": "JOD",
            "fee_example": (
                "طالب آداب (18 ديناراً/ساعة) مسجل 15 ساعة يدفع "
                "13 + 18×15 = 283 ديناراً للفصل"
            ),
        },
        answer_text=(
            "الرسوم الثابتة الفصلية في الجامعة الإسلامية هي 13 ديناراً "
            "أردنياً تُدفع كل فصل دراسي، وهي منفصلة عن رسوم الساعات. مثال: "
            "طالب آداب (18 ديناراً/ساعة) مسجل 15 ساعة يدفع "
            "13 + 18×15 = 283 ديناراً للفصل."
        ),
        retrieval={
            "aliases": ["الثوابت", "الرسوم الثابتة"],
            "example_queries": [
                "كم الرسوم الثابتة الفصلية في الجامعة؟",
                "كم بكلفني الفصل مع الثوابت؟",
            ],
        },
    )


def _program_record(faculty, program, fee, degree="bachelor"):
    return _v2_record(
        canonical_id=f"prog_{abs(hash(program)) % 10**8}",
        record_type="academic_program",
        domain="programs",
        subdomain=degree,
        title=f"{program} — {faculty} — {degree}",
        scope={"faculty": faculty, "program": program, "degree_level": degree},
        data={
            "faculty_name": faculty,
            "program_name": program,
            "degree_level": degree,
            "credit_hour_fee": fee,
            "currency": "JOD",
        },
        answer_text=(
            f"{program} في {faculty}: رسوم الساعة {fee} ديناراً أردنياً."
        ),
    )


def _generic_faq(index):
    return _v2_record(
        canonical_id=f"fees_faq_{index}",
        record_type="faq",
        domain="admissions",
        subdomain="payment",
        title=f"سؤال رسوم عام {index}",
        answer_text=(
            f"إجابة عامة مرقمة {index} عن إجراءات الدفع والمستحقات بعد "
            "القبول في الجامعة الإسلامية."
        ),
    )


PREPARED_CORPUS = {
    "fees_and_payments": [
        _fixed_fee_record(),
        *(_generic_faq(index) for index in range(12)),
    ],
    "academic_programs": [
        _program_record("كلية الآداب", program, 18)
        for program in ("اللغة العربية", "اللغة الإنجليزية", "التاريخ")
    ] + [
        _program_record("كلية الآداب", "اللسانيات", 60, degree="master"),
        _program_record("كلية الهندسة", "هندسة الحاسوب", 28),
    ],
}


@pytest.fixture
def prepared_store(monkeypatch):
    def fake_embed_queries(questions):
        return [_fake_vec(str(question)).reshape(-1, 1) for question in questions]

    def fake_embed_texts(texts, *, task=None, timeout=None):
        return np.vstack([_fake_vec(text) for text in texts])

    monkeypatch.setattr(embeddings, "embed_queries", fake_embed_queries)
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(config, "RERANK_ENABLED", False)

    previous_vocabulary = name_vocabulary.installed()
    store = UploadedFilesStore()
    with store._state_lock:
        for name, docs in PREPARED_CORPUS.items():
            projection = build_projection(docs, name)
            assert projection
            store._chunks[name] = [item.evidence_text for item in projection]
            store._search_texts[name] = [
                item.retrieval_text for item in projection
            ]
            store._lexical_texts[name] = [
                item.lexical_text for item in projection
            ]
            store._v2_meta[name] = [item.metadata for item in projection]
            store._indexes[name] = np.vstack([
                _fake_vec(text) for text in store._search_texts[name]
            ])
    for name, docs in PREPARED_CORPUS.items():
        name_vocabulary.observe(name, docs)
    try:
        yield store
    finally:
        name_vocabulary.install(previous_vocabulary)


class _RetrievalBot:
    """أدنى سطح يستدعي به rag_retrieval المتجر والفلاتر."""

    def __init__(self, store):
        self._uploaded = store
        self._search_all_for_question = search_all_for_question.__get__(self)
        self._metadata_filter_for_claim = staticmethod(
            IUGChatbot.__dict__["_metadata_filter_for_claim"]
        )
        self._is_generic_engineering_hourly_fee = staticmethod(
            IUGChatbot.__dict__["_is_generic_engineering_hourly_fee"]
        )


def _retrieve(prepared_store, question):
    _frame, plan = build_query_plan(question, [])
    bot = _RetrievalBot(prepared_store)
    chunks = search_claims_for_plan(bot, plan, config.TOP_K)
    return frame_of(question), plan, chunks


def frame_of(question):
    return build_query_plan(question, [])[0]


def test_fixed_fee_question_retrieves_and_resolves_the_13_jod_record(
    prepared_store,
):
    frame, plan, chunks = _retrieve(prepared_store, Q_FIXED_FEE)

    fixed_chunks = [
        chunk for chunk in chunks
        if "الثابتة" in chunk and "13 ديناراً" in chunk
    ]
    assert fixed_chunks, f"سجل الثوابت غائب عن الأدلة: {chunks[:3]}"

    evidence_map = build_evidence_map(plan, frame, chunks)
    assert evidence_map.resolved_fields == ["fee"]


def test_arts_semester_cost_question_gets_both_documented_facts(
    prepared_store,
):
    frame, plan, chunks = _retrieve(prepared_store, Q_ARTS_SEMESTER)

    has_fixed = any("الثابتة" in c and "13 ديناراً" in c for c in chunks)
    arts_hourly_rows = [
        chunk for chunk in chunks
        if "كلية الآداب" in chunk and "18 ديناراً أردنياً" in chunk
    ]
    assert has_fixed, "سجل الثوابت (13) غائب"
    assert arts_hourly_rows, "صف رسوم ساعة الآداب (18) غائب"
    # طالب بكالوريوس مسجل ساعات: صفوف مرحلة أعلى لا مكان لها هنا
    assert all("ماجستير" not in chunk for chunk in chunks), (
        "تسرّبت أدلة ماجستير إلى سؤال طالب بكالوريوس"
    )

    evidence_map = build_evidence_map(plan, frame, chunks)
    assert evidence_map.resolved_fields == ["fee"]
    assert all(
        item["resolved"] for item in evidence_map.claim_coverage.values()
    )
