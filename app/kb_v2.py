"""
iug_kb_v2 — طبقة تحويل حتمية لملفات المعرفة القانونية (Canonical) المرفوعة.

الملف بفورمات `iug_kb_v2` يصل سجلاتٍ منظمةً (canonical records) لا نصاً خاماً.
هذه الوحدة تحوّله — بلا أي استدعاء LLM — إلى إسقاط استرجاع (Retrieval
Projection): لكل سجل قابل للفهرسة نصان متوازيان:

  • retrieval_text — محشو بالمرادفات والكلمات المفتاحية وأمثلة الأسئلة؛
    يُبنى منه الـEmbedding وفهرس BM25 (طُعم البحث).
  • evidence_text — دليل نظيف (عنوان/إجابة/نطاق/شروط/مصدر)؛ هو ما يصل
    نموذجَ الإجابة بعد الاسترجاع، بدل النص المحشو.

السجلات غير النشطة (draft/expired/superseded/suspended/archived/scheduled)
تُخزَّن مع ملفها في Mongo لكنها لا تدخل الفهرس إطلاقاً.
"""

from dataclasses import dataclass, field
from datetime import date
import re
from typing import Any, List, Optional

from app.log import get_logger

log = get_logger("kb_v2")

SCHEMA_VERSION = "iug_kb_v2"

# مفاتيح يجب أن تكون **حاضرة** في كل سجل (ولو كانت قيمتها null —
# البيانات الحقيقية تحمل verified_at: null في مئات السجلات الموثوقة).
_REQUIRED_PRESENT = (
    "schema_version", "record_id", "canonical_id", "record_type", "domain",
    "title", "answer_text",
    ("retrieval", "contextual_text"),
    ("validity", "status"),
    ("validity", "verified_at"),
    ("governance", "version"),
    ("governance", "access_scope"),
)

# مفاتيح لا يقبل فيها null/فارغ.
_REQUIRED_NON_NULL = (
    "schema_version", "record_id", "canonical_id", "record_type", "title",
    "answer_text",
    ("validity", "status"),
)

_EXCLUDED_STATUSES = frozenset(
    {"draft", "expired", "superseded", "suspended", "archived", "scheduled"}
)

# درجات v2 → مفردات فلتر المرحلة في chatbot (query_rewrite levels)
_DEGREE_LEVEL_MAP = {
    "bachelor": "bachelor",
    "master": "masters",
    "masters": "masters",
    "doctorate": "phd",
    "phd": "phd",
}

_IGNORED_DOC_KEYS = ("_id", "__file_meta__")

# Canonical rows such as programs, fees and grants are already atomic.  Long
# regulations/procedures are not: embedding an entire article (some real IUG
# records exceed 10k characters) loses clause precision and makes parent
# expansion impossible.  The limits are character-based because the embedding
# provider tokenizer is remote; the hard cap remains deliberately conservative
# for Arabic text.
_HIERARCHICAL_RECORD_TYPES = frozenset({
    "academic_regulation", "admission_rule", "procedure",
    "scholarship_policy", "program_overview",
})
_FAQ_RECORD_TYPES = frozenset({"faq", "elearning_faq"})
_CHILD_SPLIT_TRIGGER_CHARS = 1800
_CHILD_TARGET_CHARS = 1300
_CHILD_HARD_MAX_CHARS = 1750
_CHILD_OVERLAP_MAX_CHARS = 220
_BOUNDARY_RE = re.compile(r"(?<=[.!؟؛:])\s+|\n{2,}")


def _clean(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in _IGNORED_DOC_KEYS}


def is_v2_payload(docs: list) -> bool:
    """فحص الفورمات من أول سجل — كما تنص مواصفة المسار الجديد."""
    if not docs:
        return False
    first = docs[0]
    return isinstance(first, dict) and first.get("schema_version") == SCHEMA_VERSION


def _path_label(key) -> str:
    return ".".join(key) if isinstance(key, tuple) else str(key)


def _lookup(record: dict, key):
    """(present, value) لمفتاح مباشر أو متداخل بمستوى واحد."""
    if isinstance(key, tuple):
        parent = record.get(key[0])
        if not isinstance(parent, dict) or key[1] not in parent:
            return False, None
        return True, parent[key[1]]
    if key not in record:
        return False, None
    return True, record[key]


def validate_records(docs: list) -> None:
    """يرفض الملف كاملاً برسالة واضحة (رقم السجل + الحقل) عند أول سجل فاسد."""
    for position, raw in enumerate(docs, start=1):
        if not isinstance(raw, dict):
            raise ValueError(
                f"ملف iug_kb_v2 مرفوض: السجل رقم {position} ليس JSON object."
            )
        record = _clean(raw)
        ident = record.get("record_id") or f"#{position}"
        for key in _REQUIRED_PRESENT:
            present, _ = _lookup(record, key)
            if not present:
                raise ValueError(
                    f"ملف iug_kb_v2 مرفوض: السجل {position} ({ident}) "
                    f"ينقصه الحقل الإلزامي «{_path_label(key)}»."
                )
        for key in _REQUIRED_NON_NULL:
            _, value = _lookup(record, key)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise ValueError(
                    f"ملف iug_kb_v2 مرفوض: السجل {position} ({ident}) "
                    f"حقله «{_path_label(key)}» فارغ وهو لا يقبل الفراغ."
                )
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"ملف iug_kb_v2 مرفوض: السجل {position} ({ident}) "
                f"يحمل schema_version مختلفاً «{record.get('schema_version')}»."
            )


def is_indexable(record: dict, today: Optional[date] = None) -> bool:
    """active + is_canonical + داخل نافذة السريان (إن حُددت)."""
    record = _clean(record)
    validity = record.get("validity") or {}
    status = str(validity.get("status") or "").strip().lower()
    if status != "active" or status in _EXCLUDED_STATUSES:
        return False
    governance = record.get("governance") or {}
    if governance.get("is_canonical") is False:
        return False
    today = today or date.today()
    today_iso = today.isoformat()
    effective_from = validity.get("effective_from")
    if effective_from and str(effective_from)[:10] > today_iso:
        return False
    effective_to = validity.get("effective_to")
    if effective_to and str(effective_to)[:10] < today_iso:
        return False
    return True


# ─── بناء النصوص ──────────────────────────────────────────────────────────

def _texts(value) -> List[str]:
    """قيم نصية غير فارغة من scalar أو list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if v is not None and str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


def _scope_line(scope: dict) -> str:
    parts = []
    for key, value in (scope or {}).items():
        vals = _texts(value)
        if vals:
            parts.append(f"{key}: " + "، ".join(vals))
    return "؛ ".join(parts)


def _normalized_unique(values, *, limit: int | None = None) -> List[str]:
    """Stable de-duplication for search bait, including Arabic variants."""
    result: List[str] = []
    seen = set()
    for value in _texts(values):
        normalized = re.sub(r"\s+", " ", value).strip().casefold()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(value)
        if limit is not None and len(result) >= limit:
            break
    return result


# اسم الحقل المنظم مفردات بحث مشروعة: سجل يحمل study_plan_url هو فعلاً
# «رابط الخطة الدراسية» حتى لو لم يكرر answer_text العبارة — سؤال «وين ألاقي
# خطة بكالوريوس هندسة الحاسوب؟» كان لا يطابق سجل البكالوريوس لفظياً إطلاقاً
# لأن كلمة «خطة» لم ترد في نصه، بينما وردت في سجلَي الماجستير والدكتوراه.
# الخريطة على مستوى اسم الحقل (لكل السجلات)، لا على مستوى أي سؤال بعينه.
_DATA_LEAF_SEARCH_LABELS = {
    "study_plan_url": "رابط الخطة الدراسية خطة البرنامج الخطة الرسمية",
    "min_high_school_percentage": (
        "مفتاح القبول الحد الأدنى لمعدل الثانوية العامة نسبة القبول التنسيق"
    ),
    "credit_hour_fee": "سعر الساعة المعتمدة رسوم الساعة",
    "thesis_fee": "رسوم الرسالة والأطروحة",
    "remedial_hour_fee": "رسوم الساعة الاستدراكية",
    "allowed_high_school_branches": "فروع الثانوية العامة المقبولة",
    "discount_percentage": "نسبة المنحة نسبة الإعفاء",
    "retention_gpa_required": "معدل الاستمرار المطلوب للمنحة",
}


def _data_search_terms(record: dict) -> List[str]:
    """عبارات بحث عربية مشتقة من أسماء حقول ``data`` الحاضرة فعلاً."""
    data = record.get("data")
    if not isinstance(data, dict):
        return []
    terms: List[str] = []
    stack = [data]
    while stack:
        node = stack.pop()
        for key, value in node.items():
            if isinstance(value, dict):
                stack.append(value)
                continue
            if value in (None, "", [], {}):
                continue
            label = _DATA_LEAF_SEARCH_LABELS.get(str(key))
            if label and label not in terms:
                terms.append(label)
            if key == "allowed_high_school_branches" and isinstance(
                value, (list, tuple)
            ):
                joined = "، ".join(str(item) for item in value)
                if joined and joined not in terms:
                    terms.append(joined)
    return terms


def _context_without_answer(record: dict) -> str:
    """Keep document context but avoid embedding the answer twice.

    The generated v2 corpus commonly stores ``answer_text`` verbatim inside
    ``retrieval.contextual_text``.  Repeating it again biases both dense and
    lexical ranking toward generic wording and wastes indexing tokens.
    """
    retrieval = record.get("retrieval") or {}
    context = str(retrieval.get("contextual_text") or "").strip()
    answer = str(record.get("answer_text") or "").strip()
    if answer and answer in context:
        context = context.replace(answer, " ").strip()
    return re.sub(r"\s+", " ", context)


def build_retrieval_text(
    record: dict,
    collection_name: str,
    *,
    content_override: str | None = None,
) -> str:
    """نص البحث: institution/title/domain/subdomain/scope + aliases +
    keywords + example_queries + contextual_text + answer_text + notes.
    بلا ambiguous_queries ولا clarification_question (مخصصة لاكتشاف الغموض
    لا للإجابة)، وبلا تكرار ولا حقول فارغة."""
    record = _clean(record)
    retrieval = record.get("retrieval") or {}
    parts: List[str] = [f"[ملف: {collection_name}]"]
    seen = set(parts)

    def add(text: str) -> None:
        text = (text or "").strip()
        if text and text not in seen:
            parts.append(text)
            seen.add(text)

    add(str(record.get("institution") or ""))
    add(str(record.get("title") or ""))
    add(str(record.get("domain") or ""))
    add(str(record.get("subdomain") or ""))
    add(_scope_line(record.get("scope") or {}))
    for source, limit in (
        (retrieval.get("aliases"), 8),
        (retrieval.get("example_queries"), 3),
    ):
        for text in _normalized_unique(source, limit=limit):
            add(text)
    add(_context_without_answer(record))
    add(
        str(content_override).strip()
        if content_override is not None
        else str(record.get("answer_text") or "")
    )
    if content_override is None:
        for note in _texts(record.get("notes")):
            add(note)
    return "\n".join(parts)


def build_lexical_text(
    record: dict,
    collection_name: str,
    *,
    content_override: str | None = None,
) -> str:
    """BM25 projection kept separate from the compact dense projection.

    يُبنى فهرس BM25 وقت التشغيل ولا يدخل بصمة فهرس المتجهات، لذا إغناء هذا
    النص آمن ولا يستدعي إعادة تضمين.
    """
    record = _clean(record)
    retrieval = record.get("retrieval") or {}
    parts = [
        f"[ملف: {collection_name}]",
        str(record.get("title") or "").strip(),
        _scope_line(record.get("scope") or {}),
        *_normalized_unique(retrieval.get("aliases"), limit=8),
        *_normalized_unique(retrieval.get("keywords"), limit=12),
        *_normalized_unique(retrieval.get("example_queries"), limit=3),
        *_data_search_terms(record),
        (
            str(content_override).strip()
            if content_override is not None
            else str(record.get("answer_text") or "").strip()
        ),
    ]
    result: List[str] = []
    seen = set()
    for value in parts:
        normalized = re.sub(r"\s+", " ", str(value)).strip()
        if not normalized:
            continue
        key = normalized.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(normalized)
    return "\n".join(result)


def _source_line(record: dict) -> str:
    titles = []
    for source in record.get("sources") or []:
        if isinstance(source, dict):
            title = str(source.get("source_title") or "").strip()
            if title and title not in titles:
                titles.append(title)
    return "، ".join(titles)


_STRUCTURED_DATA_MAX_VALUE_CHARS = 300
# أوراق نثرية تكرر answer_text/العنوان بحكم البنية — لا تضيف حقيقة جديدة.
_STRUCTURED_DATA_SKIP_LEAVES = frozenset({"official_text", "question", "answer"})


def _structured_data_lines(record: dict, existing_text: str) -> List[str]:
    """أسطر `data.<path>: value` الحتمية من الحقول المنظمة للسجل.

    answer_text مكتوب يدوياً وقد يُسقط حقيقة موجودة في ``data`` (رابط خطة،
    مفتاح قبول رقمي، رسوم…) فتصبح غير مرئية لنموذج الإجابة رغم وجودها في
    السجل — هذا سبب «لا يوجد رابط» لخطة بكالوريوس هندسة الحاسوب بينما
    ``data.study_plan_url`` يحملها. تعيد هذه الأسطر كل ورقة scalar قصيرة إلى
    الدليل بصيغة key: value التي تتعرف عليها فاحصات العقد الحتمية أصلاً
    (`_STRUCTURED_LINE_RE`، علامة min_high_school، ربط الرسوم بسجلها).

    القيم الطويلة (نصوص رسمية مقسمة أصلاً) تُتخطى، والقيم النصية الطويلة
    المكررة حرفياً في بقية الدليل تُتخطى؛ أما القصيرة (أرقام ومفاتيح) فتُبقى
    دائماً — مطابقة «18» عرضياً داخل جملة ليست تكراراً حقيقياً.
    """
    data = record.get("data")
    if not isinstance(data, dict):
        return []
    lines: List[str] = []

    def walk(prefix: str, value) -> None:
        if isinstance(value, dict):
            for key in sorted(value):
                walk(f"{prefix}.{key}", value[key])
            return
        if isinstance(value, (list, tuple)):
            scalars = [
                str(item).strip()
                for item in value
                if isinstance(item, (str, int, float, bool)) and str(item).strip()
            ]
            if scalars and len(scalars) == len(value):
                walk(prefix, "، ".join(scalars))
            else:
                for index, item in enumerate(value):
                    walk(f"{prefix}[{index}]", item)
            return
        if value is None:
            return
        text = str(value).strip()
        if not text:
            return
        leaf = prefix.rsplit(".", 1)[-1].split("[", 1)[0]
        if leaf in _STRUCTURED_DATA_SKIP_LEAVES:
            return
        if len(text) > _STRUCTURED_DATA_MAX_VALUE_CHARS:
            return
        if len(text) >= 12 and text in existing_text:
            return
        lines.append(f"{prefix}: {text}")

    walk("data", data)
    return lines


def build_evidence_text(
    record: dict,
    collection_name: str,
    *,
    answer_override: str | None = None,
    section_label: str | None = None,
    include_extras: bool = True,
) -> str:
    """دليل الإجابة النظيف: عنوان/إجابة/نطاق/شروط/ملاحظات/تواصل/مصدر/سريان.
    يبدأ بترويسة `[ملف: ...]` التي تتعرف عليها طبقات الاستبعاد/الحداثة/الخصوصية."""
    record = _clean(record)
    lines: List[str] = [f"[ملف: {collection_name}]"]
    title = str(record.get("title") or "").strip()
    if title:
        lines.append(title)
    if section_label:
        lines.append(section_label)
    answer = (
        str(answer_override).strip()
        if answer_override is not None
        else str(record.get("answer_text") or "").strip()
    )
    if answer:
        lines.append(answer)
    scope_line = _scope_line(record.get("scope") or {})
    if scope_line:
        lines.append("النطاق: " + scope_line)
    if include_extras:
        conditions = _texts(record.get("conditions"))
        if conditions:
            lines.append("الشروط: " + "؛ ".join(conditions))
        notes = _texts(record.get("notes"))
        if notes:
            lines.append("ملاحظات: " + "؛ ".join(notes))
    contact = record.get("contact") or {}
    if isinstance(contact, dict) and any(_texts(v) for v in contact.values()):
        contact_parts = [
            f"{key}: {'، '.join(_texts(value))}"
            for key, value in contact.items() if _texts(value)
        ]
        lines.append("التواصل: " + "؛ ".join(contact_parts))
    source_line = _source_line(record)
    if source_line:
        lines.append("المصدر: " + source_line)
    validity = record.get("validity") or {}
    validity_parts = [f"الحالة: {validity.get('status')}"]
    if validity.get("verified_at"):
        validity_parts.append(f"آخر_تحقق: {validity['verified_at']}")
    lines.append("السريان: " + "؛ ".join(validity_parts))
    if include_extras:
        data_lines = _structured_data_lines(record, "\n".join(lines))
        if data_lines:
            lines.append("بيانات منظمة:")
            lines.extend(data_lines)
    return "\n".join(lines)


def flat_metadata(record: dict) -> dict:
    """Metadata مسطحة — قيم scalar فقط، لا كائنات متداخلة."""
    record = _clean(record)
    scope = record.get("scope") or {}
    data = record.get("data") or {}
    validity = record.get("validity") or {}
    governance = record.get("governance") or {}
    student_status = scope.get("student_status")
    if isinstance(student_status, (list, tuple)):
        student_status = "، ".join(str(v) for v in student_status)
    raw_level = str(
        data.get("degree_level")
        if (
            record.get("record_type") == "academic_program"
            and data.get("degree_level")
        )
        else scope.get("degree_level") or data.get("degree_level") or ""
    ).strip().lower()
    return {
        "canonical_id": record.get("canonical_id"),
        "record_id": record.get("record_id"),
        "record_type": record.get("record_type"),
        "domain": record.get("domain"),
        "subdomain": record.get("subdomain"),
        "degree_level": _DEGREE_LEVEL_MAP.get(raw_level) or (raw_level or None),
        "faculty": scope.get("faculty") or data.get("faculty_name"),
        "program": scope.get("program") or data.get("program_name"),
        "campus": scope.get("campus"),
        "student_status": student_status,
        "status": validity.get("status"),
        "verified_at": validity.get("verified_at"),
        "effective_from": validity.get("effective_from"),
        "effective_to": validity.get("effective_to"),
        "access_scope": governance.get("access_scope"),
        "source_priority": governance.get("source_priority"),
        "version": governance.get("version"),
    }


@dataclass(slots=True)
class V2Chunk:
    """سجل استرجاع داخلي واحد (سجل canonical ذري = chunk واحد)."""

    id: str
    canonical_id: str
    record_id: str
    chunk_number: int
    retrieval_text: str
    lexical_text: str
    evidence_text: str
    doc_index: int
    parent_id: str
    kind: str
    parent_text: str
    metadata: dict = field(default_factory=dict)


def _split_oversized_unit(value: str) -> List[str]:
    value = value.strip()
    if len(value) <= _CHILD_HARD_MAX_CHARS:
        return [value] if value else []
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if len(lines) > 1:
        result: List[str] = []
        for line in lines:
            result.extend(_split_oversized_unit(line))
        return result
    return [
        value[start:start + _CHILD_TARGET_CHARS].strip()
        for start in range(0, len(value), _CHILD_TARGET_CHARS)
        if value[start:start + _CHILD_TARGET_CHARS].strip()
    ]


def _semantic_units(text: str) -> List[str]:
    units: List[str] = []
    for part in _BOUNDARY_RE.split(text or ""):
        units.extend(_split_oversized_unit(part))
    return units


def _split_semantic_sections(text: str, *, overlap: bool) -> List[str]:
    """Boundary-aware children with bounded sentence overlap."""
    units = _semantic_units(text)
    if not units:
        return []
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for unit in units:
        projected = current_len + len(unit) + (1 if current else 0)
        if current and projected > _CHILD_TARGET_CHARS:
            chunks.append("\n".join(current).strip())
            previous = current[-1] if overlap and len(current[-1]) <= _CHILD_OVERLAP_MAX_CHARS else ""
            current = [previous] if previous else []
            current_len = len(previous)
        current.append(unit)
        current_len += len(unit) + (1 if current_len else 0)
    if current:
        chunks.append("\n".join(current).strip())
    return list(dict.fromkeys(chunk for chunk in chunks if chunk))


def _record_content(record: dict) -> str:
    parts = [str(record.get("answer_text") or "").strip()]
    conditions = _texts(record.get("conditions"))
    if conditions:
        parts.append("الشروط: " + "؛ ".join(conditions))
    notes = _texts(record.get("notes"))
    if notes:
        parts.append("ملاحظات: " + "؛ ".join(notes))
    return "\n\n".join(part for part in parts if part)


def _parent_context(record: dict) -> str:
    values = [
        str(record.get("title") or "").strip(),
        _scope_line(record.get("scope") or {}),
        _context_without_answer(record),
    ]
    return "\n".join(value for value in values if value)[:900]


def _chunk_kind(record_type: str) -> str:
    if record_type in {"academic_regulation", "admission_rule"}:
        return "child:clause"
    if record_type in {"procedure"}:
        return "child:steps"
    if record_type in _FAQ_RECORD_TYPES:
        return "child:faq"
    return "child:section"


def build_projection(
    docs: list, collection_name: str, today: Optional[date] = None
) -> List[V2Chunk]:
    """التحويل الكامل: تحقّق ← فلترة الحالة ← نصا الاسترجاع والدليل ← metadata.

    doc_index يشير إلى موضع السجل في مصفوفة الوثائق **الفعلية** (كما تُخزّن
    في Mongo وتصل AdmissionCatalog)، لا في القائمة المفلترة — وعليه تعتمد
    خريطة chunk→doc في vector_for_fact بعد استبعاد سجلات draft.
    """
    validate_records(docs)
    projection: List[V2Chunk] = []
    # سجل موجود في Mongo لكنه غير مفهرَس = غير قابل للوصول بأي استعلام،
    # وكان يمر بلا أي عدّاد. نُحصي سبب كل استبعاد ونعلنه في السجلّ.
    excluded_by_reason: dict[str, int] = {}
    for doc_index, raw in enumerate(docs):
        record = _clean(raw)
        if not is_indexable(record, today=today):
            reason = _exclusion_reason(record, today=today)
            excluded_by_reason[reason] = excluded_by_reason.get(reason, 0) + 1
            continue
        # Some imported academic-program rows carry a stale degree in
        # ``scope`` while their title, answer and structured ``data`` agree on
        # the real degree.  Metadata filtering reads scope first, so the stale
        # value can hide the exact programme and force an unrelated fallback.
        # Reconcile only the in-memory projection; the uploaded source record
        # remains byte-for-byte untouched.
        if (
            record.get("record_type") == "academic_program"
            and (record.get("data") or {}).get("degree_level")
        ):
            scope = record.setdefault("scope", {})
            scope_level = str(scope.get("degree_level") or "").strip().lower()
            data_level = str(
                record["data"]["degree_level"]
            ).strip().lower()
            if (
                _DEGREE_LEVEL_MAP.get(scope_level, scope_level)
                != _DEGREE_LEVEL_MAP.get(data_level, data_level)
            ):
                scope["degree_level"] = data_level
        meta = flat_metadata(record)
        version = meta.get("version") or 1
        record_type = str(record.get("record_type") or "")
        content = _record_content(record)
        should_split = (
            len(content) > _CHILD_SPLIT_TRIGGER_CHARS
            and (
                record_type in _HIERARCHICAL_RECORD_TYPES
                or record_type in _FAQ_RECORD_TYPES
            )
        )
        sections = (
            _split_semantic_sections(
                content,
                overlap=record_type in _HIERARCHICAL_RECORD_TYPES,
            )
            if should_split else [str(record.get("answer_text") or "").strip()]
        )
        sections = [section for section in sections if section] or [content]
        parent_id = f"{record['canonical_id']}#v{version}#parent"
        parent_text = _parent_context(record)
        for chunk_number, section in enumerate(sections):
            kind = _chunk_kind(record_type) if len(sections) > 1 else "overview"
            chunk_meta = {
                **meta,
                "chunk_number": chunk_number,
                "chunk_kind": kind,
                "parent_id": parent_id,
            }
            projection.append(V2Chunk(
                id=f"{record['canonical_id']}#v{version}#chunk{chunk_number}",
                canonical_id=str(record["canonical_id"]),
                record_id=str(record["record_id"]),
                chunk_number=chunk_number,
                retrieval_text=build_retrieval_text(
                    record, collection_name, content_override=section
                ),
                lexical_text=build_lexical_text(
                    record, collection_name, content_override=section
                ),
                evidence_text=build_evidence_text(
                    record,
                    collection_name,
                    answer_override=section,
                    section_label=(
                        f"[المقطع {chunk_number + 1}/{len(sections)} | النوع: {kind}]"
                        if len(sections) > 1 else None
                    ),
                    include_extras=not should_split,
                ),
                doc_index=doc_index,
                parent_id=parent_id,
                kind=kind,
                parent_text=parent_text,
                metadata=chunk_meta,
            ))
    if excluded_by_reason:
        log.info(
            "📕 %s: استُبعد %d سجلاً من الفهرسة (%s) — باقٍ %d سجلاً في %d مقطعاً.",
            collection_name,
            sum(excluded_by_reason.values()),
            "، ".join(
                f"{reason}={count}"
                for reason, count in sorted(excluded_by_reason.items())
            ),
            len(docs) - sum(excluded_by_reason.values()),
            len(projection),
        )
    return projection


def _exclusion_reason(record: dict, today: Optional[date] = None) -> str:
    """لماذا لم يدخل هذا السجل الفهرس — للتشخيص وحده، لا يغيّر أي قرار."""
    record = _clean(record)
    validity = record.get("validity") or {}
    status = str(validity.get("status") or "").strip().lower()
    if status != "active":
        return f"status:{status or 'missing'}"
    if (record.get("governance") or {}).get("is_canonical") is False:
        return "not_canonical"
    today_iso = (today or date.today()).isoformat()
    effective_from = validity.get("effective_from")
    if effective_from and str(effective_from)[:10] > today_iso:
        return "not_yet_effective"
    effective_to = validity.get("effective_to")
    if effective_to and str(effective_to)[:10] < today_iso:
        return "expired"
    return "unknown"
