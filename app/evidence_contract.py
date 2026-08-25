"""Deterministic, advisory evidence coverage for a generated answer.

The map never approves or rejects an answer.  It shows which requested claims
have matching evidence, helps reserve prompt space, and exposes diagnostics for
offline evaluation.  Privacy/RBAC remain hard gates outside this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import re
from typing import Any

from app import name_vocabulary
from app.conversation_frame import (
    FIXED_SEMESTER_FEE_RESOURCE,
    ConversationFrame,
    QueryPlan,
)
from app.text_norm import normalize_arabic, tokenize


SUPPORTED = "SUPPORTED"
TRUE_NOT_FOUND = "TRUE_NOT_FOUND"
RETRIEVAL_MISS = "RETRIEVAL_MISS"
RELATIONSHIP_UNRESOLVED = "RELATIONSHIP_UNRESOLVED"
CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
INCOMPLETE_EVIDENCE = "INCOMPLETE_EVIDENCE"
PERMISSION_DENIED = "PERMISSION_DENIED"
SYSTEM_FAILURE = "SYSTEM_FAILURE"
VERIFIED_EMPTY_RESULT = "VERIFIED_EMPTY_RESULT"
EVIDENCE_STATES = frozenset({
    SUPPORTED,
    TRUE_NOT_FOUND,
    RETRIEVAL_MISS,
    RELATIONSHIP_UNRESOLVED,
    CONFLICTING_EVIDENCE,
    INCOMPLETE_EVIDENCE,
    PERMISSION_DENIED,
    SYSTEM_FAILURE,
    VERIFIED_EMPTY_RESULT,
})


_FIELD_MARKERS = {
    "institution_type": (
        "مؤسسة مستقلة", "مؤسسة أكاديمية مستقلة", "جامعة حكومية",
        "جامعة خاصة", "جامعة أهلية", "بإشراف وزارة",
    ),
    "fee": ("رسوم", "سعر", "دينار", "credit_hour_fee", "ثوابت"),
    "requirements": (
        "شرط", "شروط", "متطلبات", "يشترط", "بشرط", "معدل",
        "علامة", "علامه", "min_high_school", "امتحان", "اختبار",
    ),
    "link": ("https://", "رابط", "بوابة", "صفحة"),
    "contact": ("@", "بريد", "هاتف", "تواصل", "+970"),
    "date": ("موعد", "تاريخ", "202", "الفصل"),
    "documents": ("وثائق", "أوراق", "شهادة", "صورة", "تصديق"),
    "faculties": ("كلية", "كليات", "faculty", "faculties"),
    "programs": ("تخصص", "برنامج", "مسار", "كلية", "البرامج:"),
    "list_scope": (
        "أمثلة", "امثلة", "عدداً محدوداً", "عددا محدودا",
        "ليست قائمة الجامعة الكاملة", "ليست القائمة الكاملة",
    ),
    "source": ("ملف:", "مصدر", "تاريخ إدخال"),
    "admissions": ("قبول", "مفتاح", "min_high_school", "%"),
    "admission_cutoff": (
        "مفتاح القبول", "معدل القبول", "الحد الادنى", "الحد الأدنى",
        "min_high_school", "نسبه الثانويه", "نسبة الثانوية", "%",
    ),
    "branch": ("الفرع", "علمي", "ادبي", "أدبي", "شرعي", "صناعي", "تجاري"),
    "account_access": ("حساب", "كلمه المرور", "كلمة المرور", "استعاده", "استعادة"),
    "scholarships": ("منحة", "منح", "إعفاء", "مساعدة مالية"),
    "scholarship_rate": (
        "نسبة المنحة", "discount_percentage", "نسبة الإعفاء",
    ),
    "scholarship_retention": (
        "معدل الاستمرار", "معدل استمرار", "retention_gpa_required",
    ),
    "procedures": ("خطوة", "طلب", "إدخال", "تسجيل", "دفع"),
    "deadlines": ("موعد", "تاريخ", "آخر", "الفصل"),
    "contacts": ("@", "هاتف", "بريد", "عنوان", "تواصل"),
    "people": ("الاسم", "full_name", "عميد", "رئيس", "مدير"),
    "privacy": ("خصوصية", "خاصة", "لا يمكن"),
    "general": (),
}


_DOMAIN_FIELD = {
    "fees": "fee",
    "admissions": "admissions",
    "scholarships": "scholarships",
    "faculties": "faculties",
    "programs": "programs",
    "procedures": "procedures",
    "deadlines": "deadlines",
    "documents": "documents",
    "contacts": "contact",
    "people": "people",
    "privacy": "privacy",
    "general": "general",
}

_SENSITIVE_FIELDS = {
    "fee", "institution_type", "requirements", "link", "contact", "date", "documents",
    "faculties", "programs", "admissions", "scholarships", "procedures", "deadlines",
    "contacts", "people", "privacy", "admission_cutoff", "branch",
    "account_access", "scholarship_rate", "scholarship_retention",
}


@dataclass(slots=True)
class EvidenceMap:
    required_fields: list[str] = field(default_factory=list)
    resolved_fields: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    sufficient: bool = False
    fact_sensitive: bool = False
    authoritative_evidence_used: bool = False
    entity_terms: list[str] = field(default_factory=list)
    entity_supported: bool = True
    field_evidence: dict[str, list[int]] = field(default_factory=dict)
    claim_coverage: dict[str, dict[str, Any]] = field(default_factory=dict)
    unresolved_clauses: list[str] = field(default_factory=list)
    evidence_state: str = RETRIEVAL_MISS

    def as_metadata(self) -> dict[str, Any]:
        metadata = asdict(self)
        metadata.update({
            "map_version": 1,
            "advisory_only": True,
            "coverage_complete": self.sufficient,
        })
        return metadata

    def prompt_block(self) -> str:
        lines = []
        state_guidance = {
            SUPPORTED: "الأدلة المتاحة تغطي المطلوب.",
            TRUE_NOT_FOUND: "فحص مهيكل شامل أثبت عدم وجود حقيقة مطابقة.",
            VERIFIED_EMPTY_RESULT: "الفحص المهيكل الشامل أعاد مجموعة صحيحة فارغة.",
            RETRIEVAL_MISS: (
                "لم تصل أدلة قابلة للربط؛ هذا لا يثبت أن المعلومة غير موجودة."
            ),
            RELATIONSHIP_UNRESOLVED: (
                "تعذر حسم علاقة الكيان بالدليل؛ لا تحوّل ذلك إلى نفي للمعلومة."
            ),
            CONFLICTING_EVIDENCE: "الأدلة متعارضة وتحتاج عرض التعارض بحذر.",
            INCOMPLETE_EVIDENCE: "وصل دليل جزئي لا يكفي لنفي الحقيقة أو إثباتها كاملة.",
            PERMISSION_DENIED: "المصدر خارج صلاحية السائل؛ لا تكشف محتواه.",
            SYSTEM_FAILURE: "تعذر التحقق تقنياً؛ لا تدّعِ غياب المعلومة.",
        }
        lines.append(
            "- حالة الأدلة الداخلية: "
            + state_guidance.get(self.evidence_state, state_guidance[RETRIEVAL_MISS])
        )
        if self.required_fields:
            lines.append("- المطلوب إثباته: " + "، ".join(self.required_fields))
        if self.resolved_fields:
            lines.append("- المسند بوضوح: " + "، ".join(self.resolved_fields))
        if self.missing_fields:
            lines.append("- غير المسند بوضوح: " + "، ".join(self.missing_fields))
        if self.contradictions:
            lines.append("- تعارضات تحتاج حذراً: " + "؛ ".join(self.contradictions))
        if self.unresolved_clauses:
            lines.append(
                "- مقاطع لم يُحسم معناها بعد: "
                + "؛ ".join(self.unresolved_clauses)
            )
            lines.append(
                "- لا تجب عن هذه المقاطع بالتخمين؛ اطلب توضيحاً واحداً قصيراً."
            )
        for claim_id, coverage in self.claim_coverage.items():
            state = "مسند" if coverage.get("resolved") else "غير مسند"
            lines.append(
                f"- {claim_id} ({coverage.get('surface_text')} → "
                f"{coverage.get('canonical_field')}): {state}"
            )
        if self.entity_terms:
            lines.append("- نطاق الكيان المطلوب: " + "، ".join(self.entity_terms))
        if not self.entity_supported:
            lines.append("- لم يظهر الكيان المطلوب مع الحقل المطلوب في دليل واحد.")
        lines.append(
            "- اكتمال التغطية التشخيصية: "
            + ("مكتملة" if self.sufficient else "ناقصة أو جزئية")
        )
        lines.append(
            "- هذه خريطة تشخيصية وليست بوابة رفض: أجب بما تسنده الأدلة "
            "واذكر حدود الجزء الناقص فقط."
        )
        if self.fact_sensitive:
            lines.append("- الأرقام والروابط والمراحل والجهات يجب نقلها حرفياً من الدليل.")
        if self.missing_fields:
            lines.append("- أجب بالأجزاء المسندة فقط وصرّح بنقص البقية دون تخمين.")
        return "\n".join(lines)


def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
    normalized = normalize_arabic(text)
    return any(normalize_arabic(marker) in normalized for marker in markers)


_NUMBER_RE = re.compile(r"(?<!\w)[0-9٠-٩۰-۹]+(?:[.,][0-9٠-٩۰-۹]+)?")
_URL_RE = re.compile(r"https?://[^\s<>{}\[\]\"']+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.%+-]+@[\w.-]+\.[A-Za-z\u0600-\u06ff]{2,}")
_PHONE_RE = re.compile(r"(?:\+|00)?[0-9٠-٩۰-۹][0-9٠-٩۰-۹\s().-]{6,}")
_STRUCTURED_LINE_RE = re.compile(
    r"^\s*(?P<key>[A-Za-z_][A-Za-z0-9_\[\].]*)\s*:\s*(?P<value>.+)$",
    re.MULTILINE,
)
_STRUCTURED_FEE_LEAVES = {
    "amount", "fee", "credit_hour_fee", "hour_fee", "tuition",
}
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
)


def _canonical_amount_value(value: str) -> str | None:
    """Canonical comparable form of a structured numeric amount (8.0 ≡ 8)."""
    translated = str(value).translate(_DIGIT_TRANSLATION)
    translated = translated.replace(",", ".").strip()
    try:
        return f"{float(translated):g}"
    except (TypeError, ValueError):
        return None
_DATE_RE = re.compile(
    r"(?:19|20)[0-9]{2}(?:\s*[-/]\s*[0-9]{1,2}(?:\s*[-/]\s*[0-9]{1,2})?)?"
)
_DATE_WORDS = (
    "يناير", "فبراير", "مارس", "ابريل", "أبريل", "مايو", "يونيو",
    "يوليو", "اغسطس", "أغسطس", "سبتمبر", "اكتوبر", "أكتوبر",
    "نوفمبر", "ديسمبر", "محرم", "صفر", "ربيع", "جمادى", "رجب",
    "شعبان", "رمضان", "شوال", "القعدة", "الحجة",
)
_ENTITY_STOPWORDS = {
    # أفعال الاتصال نيةٌ لا كيان: «كيف أتصل بالجامعة؟» كان كيانها «اتصل»
    # فيشترط ظهور الكلمة في سجل الهاتف/البريد ويصفّر الأدلة (ثبت حياً T110).
    "اتصل", "نتصل", "اتصال", "الاتصال", "اتواصل", "نتواصل", "تواصل",
    "اعطني", "اريد", "بدي", "ممكن", "السوال", "سوال", "ما", "ماذا",
    "هل", "كم", "كيف", "متى", "اين", "وين", "شو", "وما", "وشو", "وكم", "عن", "في", "من",
    "الى", "على", "مع", "هذا", "هذه", "ذلك", "الجامعه", "الاسلاميه",
    "غزه", "كليه", "كليات", "قسم", "تخصص", "برنامج", "برامج", "مرحله",
    "بكالوريوس", "ماجستير", "دكتوراه", "رسوم", "سعر", "تكلفه", "ساعه",
    "شروط", "متطلبات", "قبول", "معدل", "رابط", "صفحه", "بوابه", "مصدر",
    "مفتاح", "المفتاح", "مفتاحه", "مفتاحها", "القبول", "الحد", "الادنى",
    "تاريخ", "موعد", "وثايق", "اوراق", "تواصل", "هاتف", "بريد", "اسم",
    "القائمه", "الكامله", "جميع", "كل", "المذكور", "السابق",
    # أفعال عامية وصفات ليست كيانات: «ألاقي» كانت تصير مصطلح كيان إلزامياً
    # («اقي» بعد قص أل) فلا يطابقها أي دليل، و«الرسمية» صفة لا كيان.
    "اقي", "لاقي", "بلاقي", "القي", "نلاقي", "تلاقي", "اجيب",
    "رسمي", "رسميه",
    # نفي عامي وإحالات وعبارات تصحيح: «مفش طب بينهم؟» كان كيانها
    # «مفش بينهم» و«راجع جوابك: بدي عدد الكليات» كيانها «راجع جوابك».
    "مفش", "فش", "بينهم", "بينها", "بينهما", "فيهم", "فيها",
    "راجع", "جوابك", "جواب", "عدد", "كمان", "ايضا",
    # أوصاف حال السائل لا كيانات: «رسوم طلب التحاق طالب بكالوريوس جديد»
    # كانت «طالب/جديد» فيها مصطلحين إلزاميين فتفشل مطابقة سجل الرسوم.
    "طالب", "طالبه", "طلاب", "طالبات", "جديد", "جديده", "وافد",
    "خريج", "خريجه", "ذكور", "اناث",
    "معدلي", "معدلك", "معدله", "معدلها",
    # حشو سردي عامي: «مع العلم هو امتياز» كانت «العلم» تدخل كمصطلح كيان.
    "العلم", "اللي", "يستفيد", "بيستفيد", "منها", "بيقدر", "يعملها",
    "لاحتساب", "درسها", "علشان", "استفسار", "اخوه",
    "اتخصص", "يتخصص", "اتخصصي", "عارف", "عارفه", "بقدر", "افوت",
    "احكيلي", "حكيلي", "قلي", "قولي", "اشرحلي", "وريني", "فرجيني",
    "بكلف", "بيكلف", "هيكلف", "المبلغ", "الصحيح", "الصحيحه",
    "بقدر", "اقدر", "تقدر", "نقدر", "افوت", "فوت", "ادخل", "انقبل",
}


def _entity_terms(plan: QueryPlan) -> list[str]:
    def collect(values: list[str]) -> list[str]:
        terms: list[str] = []
        for value in values:
            for token in tokenize(_strip_discourse_prefix(value)):
                normalized = normalize_arabic(token)
                if (
                    (len(normalized) < 3 and normalized != "طب")
                    or normalized in _ENTITY_STOPWORDS
                    or normalized in {"program", "faculty", "department"}
                ):
                    continue
                if normalized.isdigit() or normalized in terms:
                    continue
                terms.append(normalized)
        return terms[:8]

    explicit_entities = [
        str(claim.entity)
        for claim in (plan.claims or [])
        if getattr(claim, "entity", None)
    ]
    explicit_entities.extend(
        str(value)
        for key, value in (plan.entities or {}).items()
        if key in {"faculty", "program", "department", "person_role"}
        and value
    )
    entity_terms = collect(explicit_entities)
    if entity_terms:
        return entity_terms
    return collect([plan.standalone_query])


_DISCOURSE_MEDICINE_RE = re.compile(
    r"^\s*(?:و)?(?:طب|طيب)\s+(?=لو|شو|ايش|إيش|كيف|وين|ما|هل|كم|اذا|إذا|خلينا|بدي)"
)


def _strip_discourse_prefix(value: str) -> str:
    """«طب لو صناعي؟» — «طب» الافتتاحية أداة كلام (=طيّب) لا كيان الطب.

    بعد السماح لكلمة «طب» ذات الحرفين كمصطلح كيان، صارت الأداة الكلامية
    تسحب سجلات كلية الطب إلى أسئلة لا علاقة لها بها. تُحذف فقط في أول
    الجملة وقبل أداة استفهام/شرط — «طب الأسنان» و«مفتاح الطب» لا يمسّان.
    """
    return _DISCOURSE_MEDICINE_RE.sub("", value)


def _claim_entity_terms(
    value: str | None, *, role: str | None = None
) -> list[str]:
    if not value:
        return []
    value = _strip_discourse_prefix(value)
    # A name the user typed and the name the records carry are the same thing
    # spelled two ways: «كلية التجارة» is the old name of «الاقتصاد والعلوم
    # الإدارية», «الملتيميديا» is «الوسائط المتعددة».  Comparing the user's
    # spelling against evidence text matched nothing and produced «لا توجد
    # معلومات» about a programme the corpus documents in full.  Identity is
    # therefore the corpus's own name; an unrecognised entity is left exactly
    # as it was, and an empty vocabulary changes nothing.
    vocabulary = name_vocabulary.installed()
    recognised = (
        vocabulary.official_name_in_as(value, role)
        if role in {"faculty", "program"}
        else vocabulary.official_name_in(value)
    )
    if recognised:
        value = recognised
    terms = []
    for token in tokenize(value):
        raw = normalize_arabic(token)
        normalized = raw
        # Arabic definite articles are not part of entity identity: catalog
        # rows may say ``العلوم | البرامج: عام`` while the question says
        # ``العلوم العام``.  Compare their lexical cores in both cases.
        if normalized.startswith("ال") and len(normalized) > 4:
            normalized = normalized[2:]
        # الموقفات تُفحص بالصيغتين: «العلم» (من «مع العلم») موقفة قبل قص
        # أل، بينما «علم» المجردة (علم الحاسوب) كيان مشروع بعده.
        if (
            (len(normalized) < 3 and normalized != "طب")
            or raw in _ENTITY_STOPWORDS
            or normalized in _ENTITY_STOPWORDS
        ):
            continue
        if normalized.isdigit() or normalized in terms:
            continue
        terms.append(normalized)
    return terms[:8]


def _claim_entity_role(plan: QueryPlan, claim: Any) -> str | None:
    """Bind a claim entity to the typed slot already selected in QueryPlan."""
    value = str(getattr(claim, "entity", "") or "").strip()
    entities = getattr(plan, "entities", {}) or {}
    if not value or not isinstance(entities, dict):
        return None
    typed_role = str(getattr(claim, "entity_kind", "") or "").strip()
    if typed_role in {"program", "faculty"}:
        if name_vocabulary.installed().resolve_as(value, typed_role):
            return typed_role
    vocabulary = name_vocabulary.installed()
    for role in ("program", "faculty"):
        expected = str(entities.get(role) or "").strip()
        if not expected:
            continue
        if normalize_arabic(value) == normalize_arabic(expected):
            return role
        left = vocabulary.resolve_as(value, role)
        right = vocabulary.resolve_as(expected, role)
        if left and right and left == right:
            return role
    return None


def _has_exact_value(field_name: str, text: str) -> bool:
    """Field-aware evidence check; marker presence alone is insufficient."""
    norm = normalize_arabic(text)
    if field_name == "institution_type":
        return any(
            normalize_arabic(mark) in norm
            for mark in (
                "مؤسسة مستقلة", "مؤسسة أكاديمية مستقلة", "جامعة حكومية",
                "جامعة خاصة", "جامعة أهلية",
            )
        )
    if field_name == "fee":
        return bool(_NUMBER_RE.search(text)) and any(
            mark in norm
            for mark in ("دينار", "شيكل", "دولار", "credit_hour_fee", "رسوم")
        )
    if field_name == "link":
        return bool(_URL_RE.search(text))
    if field_name in {"contact", "contacts"}:
        return bool(_EMAIL_RE.search(text) or _PHONE_RE.search(text))
    if field_name in {"date", "deadlines"}:
        return bool(_DATE_RE.search(text)) or any(
            normalize_arabic(word) in norm for word in _DATE_WORDS
        )
    if field_name == "source":
        return "[ملف:" in text or "[مصدر" in text
    if field_name == "faculties":
        explicit_count = re.search(
            r"(?<!\w)[0-9٠-٩۰-۹]+\s*(?:كليه|كليات)",
            norm,
        )
        complete_catalog = (
            normalize_arabic("القائمة الكاملة") in norm
            and "كليات" in norm
        )
        return bool(explicit_count or complete_catalog)
    if field_name in {"admissions", "admission_cutoff"}:
        if field_name == "admission_cutoff":
            has_threshold_marker = any(
                mark in norm
                for mark in (
                    "مفتاح القبول", "معدل القبول", "الحد الادنى",
                    "min_high_school", "نسبه الثانويه", "%",
                )
            )
            return bool(_NUMBER_RE.search(text)) and has_threshold_marker
        return bool(_NUMBER_RE.search(text)) or any(
            mark in norm for mark in ("تنافسي", "min_high_school", "مفتاح")
        )
    if field_name == "scholarship_rate":
        return bool(_NUMBER_RE.search(text)) and any(
            mark in norm for mark in ("discount_percentage", "نسبه المنحه")
        )
    if field_name == "scholarship_retention":
        return bool(_NUMBER_RE.search(text)) and any(
            mark in norm
            for mark in ("retention_gpa_required", "معدل الاستمرار", "معدل استمرار")
        )
    if field_name == "branch":
        item_tokens = set(tokenize(text))
        return any(
            mark in item_tokens
            for mark in ("علمي", "ادبي", "شرعي", "صناعي", "تجاري")
        )
    return True


_FIXED_FEE_IDENTITY_RE = re.compile(r"(?<!\w)(?:ال)?(?:ثوابت|ثابته)(?!\w)")
# نفي الهوية: «رسوم غير ثابتة» تذكر الجذر لتنفيه، فلا تحقق هوية الرسم
# الثابت ولا يصح أن تُستوفى به ادعاء النوع المكتوب.
_FIXED_FEE_IDENTITY_NEGATION_RE = re.compile(
    r"(?:غير|بدون|بلا|عدا|ماعدا|ما عدا)\s+(?:ال)?(?:ثوابت|ثابته)"
)


def _has_fixed_semester_fee_identity(text: str) -> bool:
    """Does this evidence unit name the fixed semester fee itself?

    «الثابتة» تُطبَّع إلى «الثابته»، و«الثوابت» اسمٌ آخر للرسم نفسه في
    المدوّنة. المطابقة على حدّ الكلمة، ومستبَقٌ بنفيٌ صريح («غير ثابتة»)
    كي لا يستوفي ادعاءً بالنوع نصٌّ ينفي الثبات.
    """
    norm = normalize_arabic(text)
    if not _FIXED_FEE_IDENTITY_RE.search(norm):
        return False
    return not _FIXED_FEE_IDENTITY_NEGATION_RE.search(norm)


def _structured_fee_matches_entity(
    text: str,
    entity_terms: list[str],
    *,
    wanted_amount: str | None = None,
) -> bool | None:
    """Bind a fee to its indexed record instead of a neighboring record.

    ``wanted_amount`` (canonical form, e.g. ``"8"``) additionally requires the
    bound record's fee leaf to equal that amount — the amount-aware variant the
    money validator uses so ``SUPPORTED`` and "no unsupported-money finding"
    mean the same thing.  ``None`` means the evidence is not an indexed
    structured fee block and should continue through the ordinary
    natural-language check.
    """
    records: dict[str, list[tuple[str, str]]] = {}
    found_indexed_fee = False
    for match in _STRUCTURED_LINE_RE.finditer(text):
        key = match.group("key")
        leaf = key.rsplit(".", 1)[-1].lower()
        prefix = key.rsplit(".", 1)[0] if "." in key else ""
        records.setdefault(prefix, []).append((leaf, match.group("value")))
        if prefix and leaf in _STRUCTURED_FEE_LEAVES:
            found_indexed_fee = True
    if not found_indexed_fee:
        return None

    def _record_has_wanted_amount(fields: list[tuple[str, str]]) -> bool:
        if wanted_amount is None:
            return True
        return any(
            leaf in _STRUCTURED_FEE_LEAVES
            and _canonical_amount_value(value) == wanted_amount
            for leaf, value in fields
        )

    fee_records = [
        fields for fields in records.values()
        if any(leaf in _STRUCTURED_FEE_LEAVES for leaf, _ in fields)
    ]
    for fields in fee_records:
        record_text = normalize_arabic(
            "\n".join(value for _, value in fields)
        ).lower()
        if entity_terms and not all(term in record_text for term in entity_terms):
            continue
        if not _record_has_wanted_amount(fields):
            continue
        return True
    if len(fee_records) == 1 and entity_terms:
        # kb_v2 omits an identity leaf already present in the chunk title/body.
        # In that single-record shape only, an identity-free fee leaf belongs
        # to the surrounding record.  A local but different identity, or more
        # than one fee record, must never inherit the parent context.
        has_local_identity = any(
            leaf.endswith("_name")
            or leaf in {
                "name", "title", "entity", "program", "faculty",
                "department", "canonical_name",
            }
            for leaf, value in fee_records[0]
            if str(value).strip()
        )
        if not has_local_identity:
            parent_text = normalize_arabic(
                _STRUCTURED_LINE_RE.sub("", text)
            ).lower()
            if (
                all(term in parent_text for term in entity_terms)
                and _record_has_wanted_amount(fee_records[0])
            ):
                return True
    return False


def _matching_evidence_indexes(
    field_name: str,
    evidence: list[str],
    entity_terms: list[str],
    *,
    require_all_entity_terms: bool = False,
    require_entity: bool = False,
) -> list[int]:
    markers = _FIELD_MARKERS.get(field_name, (field_name,))
    matches = []
    for index, item in enumerate(evidence):
        if markers and not _has_marker(item, markers):
            continue
        if not _has_exact_value(field_name, item):
            continue
        # Source/privacy/general fields describe the evidence envelope itself.
        needs_entity = (
            field_name not in {"source", "privacy", "general"}
            or require_entity
        )
        norm_item = normalize_arabic(item)
        if needs_entity and entity_terms:
            structured_fee_match = (
                _structured_fee_matches_entity(item, entity_terms)
                if field_name == "fee"
                else None
            )
            entity_match = (
                structured_fee_match
                if structured_fee_match is not None
                else (
                    all(term in norm_item for term in entity_terms)
                    if require_all_entity_terms
                    else any(term in norm_item for term in entity_terms)
                )
            )
            if not entity_match:
                continue
        matches.append(index)
    return matches


def _is_entity_bound_general_claim(plan: QueryPlan, claim: Any) -> bool:
    """General comparison claims still require evidence for their own side."""
    if (
        str(getattr(claim, "canonical_field", "") or "") != "general"
        or not str(getattr(claim, "entity", "") or "").strip()
    ):
        return False
    answer_type = str(getattr(plan, "expected_answer_type", "") or "")
    return answer_type in {"comparison", "comparison_advice"}


_PROGRAM_IDENTITY_LEAVES = {
    "program", "program_name", "programme", "programme_name",
}

_SCOPE_PROGRAM_RE = re.compile(
    r"(?:^|[؛;])\s*program\s*:\s*(?P<value>.*?)(?=\s*[؛;]|$)",
    re.IGNORECASE | re.MULTILINE,
)


def _study_plan_link_matches_program(text: str, entity: object) -> bool:
    """Bind a plan URL to the exact programme identity in one evidence unit."""
    if not _URL_RE.search(text):
        return False
    vocabulary = name_vocabulary.installed()
    expected = vocabulary.resolve_as(entity, "program")
    if not expected:
        return False
    identities = [
        match.group("value").strip()
        for match in _STRUCTURED_LINE_RE.finditer(text)
        if match.group("key").rsplit(".", 1)[-1].lower()
        in _PROGRAM_IDENTITY_LEAVES
        and match.group("value").strip()
    ]
    identities.extend(
        match.group("value").strip()
        for line in text.splitlines()
        if normalize_arabic(line).startswith("النطاق:")
        for match in _SCOPE_PROGRAM_RE.finditer(line)
    )
    for identity in identities:
        actual = vocabulary.resolve_as(identity, "program")
        if actual and actual == expected:
            return True
    return False


def _matching_parent_fee_indexes(
    evidence: list[str], parent_terms: list[str]
) -> list[int]:
    """Match only a faculty-level fee, never a sibling programme fee."""
    matches: list[int] = []
    vocabulary = name_vocabulary.installed()
    for index, item in enumerate(evidence):
        if not _has_marker(item, _FIELD_MARKERS["fee"]):
            continue
        if not _has_exact_value("fee", item):
            continue
        structured_program = any(
            match.group("key").rsplit(".", 1)[-1].lower()
            in _PROGRAM_IDENTITY_LEAVES
            and bool(match.group("value").strip())
            for match in _STRUCTURED_LINE_RE.finditer(item)
        )
        # A programme-local value belongs to that programme.  It must not be
        # inherited by a sibling merely because both rows name the same
        # faculty.
        if structured_program or vocabulary.longest_name_in_as(item, "program"):
            continue
        normalized = normalize_arabic(item)
        structured_match = _structured_fee_matches_entity(item, parent_terms)
        parent_match = (
            structured_match
            if structured_match is not None
            else all(term in normalized for term in parent_terms)
        )
        if parent_match:
            matches.append(index)
    return matches


def _has_field_candidate(field_name: str, evidence: list[str]) -> bool:
    markers = _FIELD_MARKERS.get(field_name, (field_name,))
    return any(not markers or _has_marker(item, markers) for item in evidence)


def _has_exact_field_candidate(field_name: str, evidence: list[str]) -> bool:
    markers = _FIELD_MARKERS.get(field_name, (field_name,))
    return any(
        (not markers or _has_marker(item, markers))
        and _has_exact_value(field_name, item)
        for item in evidence
    )


def _overall_evidence_state(
    *, sufficient: bool, contradictions: list[str], claim_coverage: dict[str, dict[str, Any]],
    required: list[str], resolved: list[str], evidence: list[str], state_hint: str | None,
) -> str:
    if state_hint is not None:
        if state_hint not in EVIDENCE_STATES:
            raise ValueError(f"unknown evidence state: {state_hint}")
        return state_hint
    if contradictions:
        return CONFLICTING_EVIDENCE
    if sufficient:
        return SUPPORTED
    states = {
        str(value.get("evidence_state") or "")
        for value in claim_coverage.values()
    }
    if RELATIONSHIP_UNRESOLVED in states:
        return RELATIONSHIP_UNRESOLVED
    if resolved or any(_has_field_candidate(field, evidence) for field in required):
        return INCOMPLETE_EVIDENCE
    return RETRIEVAL_MISS


def _contradictions(text: str, frame: ConversationFrame) -> list[str]:
    norm = normalize_arabic(text)
    issues = []
    if frame.degree_level == "bachelor" and any(m in norm for m in ("ماجستير", "دكتوراه")):
        issues.append("توجد أدلة من مراحل أعلى مع أن المطلوب بكالوريوس")
    if frame.degree_level in {"masters", "phd"} and "بكالوريوس" in norm:
        issues.append("توجد أدلة بكالوريوس مع أن المطلوب دراسات عليا")
    if frame.rate_type == "high_school" and "المعدل التراكمي" in norm:
        issues.append("قد يختلط معدل الثانوية بالمعدل الجامعي")
    if frame.transfer_scope == "internal" and "من جامعة أخرى" in norm:
        issues.append("قد يختلط التحويل الداخلي بالتحويل الخارجي")
    if frame.transfer_scope == "external" and "بين التخصصات" in norm:
        issues.append("قد يختلط التحويل الخارجي بالتحويل الداخلي")
    return issues


def build_evidence_map(
    plan: QueryPlan,
    frame: ConversationFrame,
    evidence: list[str],
    *,
    authoritative_evidence: list[str] | None = None,
    evidence_conflicts: list[dict[str, Any]] | None = None,
    evidence_state_hint: str | None = None,
) -> EvidenceMap:
    authoritative_evidence = authoritative_evidence or []
    evidence_conflicts = evidence_conflicts or []
    all_evidence = list(dict.fromkeys([*authoritative_evidence, *evidence]))
    combined = "\n".join(all_evidence)
    if plan.claims:
        required = list(dict.fromkeys(
            claim.canonical_field for claim in plan.claims
        ))
    else:
        required = list(dict.fromkeys([
            *frame.requested_fields,
            *(
                _DOMAIN_FIELD.get(domain, domain)
                for domain in plan.domains if domain != "general"
            ),
        ]))
    if not required:
        required = ["general"]

    # Names in privacy-sensitive questions must never be echoed into the
    # system prompt merely for evidence matching.
    if "privacy" in required:
        entity_terms = []
    elif plan.claims:
        entity_terms = list(dict.fromkeys(
            term
            for claim in plan.claims
            for term in _claim_entity_terms(
                claim.entity, role=_claim_entity_role(plan, claim)
            )
        ))
    else:
        entity_terms = _entity_terms(plan)
    field_evidence: dict[str, list[int]] = {}
    resolved = []
    claim_coverage: dict[str, dict[str, Any]] = {}
    if plan.claims:
        evidence_ids = [
            hashlib.sha256(item.encode("utf-8")).hexdigest()
            for item in all_evidence
        ]
        for claim in plan.claims:
            claim_role = _claim_entity_role(plan, claim)
            claim_terms = (
                [] if claim.canonical_field == "privacy"
                else _claim_entity_terms(
                    claim.entity, role=claim_role
                )
            )
            resolution_relation = "canonical_entity"
            matched_parent = None
            # منحتان في بند واحد («امتياز وابن شهيد») سجلان منفصلان بطبيعة
            # البيانات — اشتراط اجتماع كل المصطلحات في مقطع واحد كان يجعل
            # الادعاء غير مسند فيُنكر البوت منحاً موجودة. تغطية المنح
            # مجموعية: كل مصطلح يكفي ظهوره في مقطع منح واحد على الأقل،
            # بينما تبقى الرسوم والمفاتيح مشروطة بمقطع واحد (ربط قيمة
            # ببرنامجها لا يقبل التوزيع).
            if claim.canonical_field == "scholarships" and claim_terms:
                indexes = _matching_evidence_indexes(
                    claim.canonical_field,
                    all_evidence,
                    claim_terms,
                    require_all_entity_terms=False,
                    require_entity=_is_entity_bound_general_claim(
                        plan, claim
                    ),
                )
                matched_blob = normalize_arabic(
                    "\n".join(all_evidence[index] for index in indexes)
                )

                def _covered(term: str) -> bool:
                    # واو العطف ليست جزء الهوية: «وابن شهيد» يغطيه دليل
                    # «الأبناء». القص من جهة الفحص فقط كي لا تتشوه أسماء
                    # تبدأ بواو أصلية (الوسائط).
                    if term in matched_blob:
                        return True
                    return term.startswith("و") and term[1:] in matched_blob

                if not all(_covered(term) for term in claim_terms):
                    indexes = []
            else:
                indexes = _matching_evidence_indexes(
                    claim.canonical_field,
                    all_evidence,
                    claim_terms,
                    require_all_entity_terms=bool(
                        claim_terms
                        and claim.canonical_field in {
                            "fee", "admission_cutoff", "branch", "programs",
                            "scholarship_rate", "scholarship_retention",
                        }
                    ),
                    require_entity=_is_entity_bound_general_claim(
                        plan, claim
                    ),
                )
            relationship_unresolved = False
            if (
                claim.canonical_field == "fee"
                and getattr(claim, "resource_type", None)
                == FIXED_SEMESTER_FEE_RESOURCE
            ):
                # موردٌ مكتوب بالنوع: الدليل لا يكفي أن يكون رسماً — عليه
                # أن يحمل هوية الرسم الثابت نفسها («الثوابت»). إبقاء صفوف
                # الرسوم العامة كان يجعل تغطية الادعاء تُستوفى بأول رقم
                # مجاور (ساعة ماجستير مثلاً) بدل القيمة الموثّقة المطلوبة.
                typed_indexes = [
                    index for index in indexes
                    if _has_fixed_semester_fee_identity(all_evidence[index])
                ]
                if indexes and not typed_indexes:
                    relationship_unresolved = True
                    indexes = []
                else:
                    indexes = typed_indexes
            if (
                claim.canonical_field == "link"
                and getattr(claim, "resource_type", None) == "study_plan"
            ):
                if claim_role == "program" and claim.entity:
                    indexes = [
                        index for index in indexes
                        if _study_plan_link_matches_program(
                            all_evidence[index], claim.entity
                        )
                    ]
                elif getattr(claim, "entity_kind", None) != "course":
                    indexes = []
                if not indexes and _has_exact_field_candidate(
                    "link", all_evidence
                ):
                    relationship_unresolved = True
            if (
                not indexes
                and claim.canonical_field == "fee"
                and claim_role == "program"
            ):
                vocabulary = name_vocabulary.installed()
                parents = vocabulary.parent_faculties_of(claim.entity)
                if len(parents) == 1:
                    parent_terms = _claim_entity_terms(parents[0], role="faculty")
                    indexes = _matching_parent_fee_indexes(
                        all_evidence, parent_terms
                    )
                    if indexes:
                        resolution_relation = "program_parent_faculty"
                        matched_parent = parents[0]
                    elif _has_exact_field_candidate("fee", all_evidence):
                        relationship_unresolved = True
                elif _has_exact_field_candidate("fee", all_evidence):
                    relationship_unresolved = True
            prior = field_evidence.setdefault(claim.canonical_field, [])
            field_evidence[claim.canonical_field] = list(dict.fromkeys([
                *prior, *indexes,
            ]))
            claim_conflicts = [
                value for value in evidence_conflicts
                if value.get("canonical_field") == claim.canonical_field
            ]
            if claim_conflicts:
                claim_state = CONFLICTING_EVIDENCE
            elif indexes:
                claim_state = SUPPORTED
            elif relationship_unresolved:
                claim_state = RELATIONSHIP_UNRESOLVED
            elif _has_field_candidate(claim.canonical_field, all_evidence):
                claim_state = INCOMPLETE_EVIDENCE
            else:
                claim_state = RETRIEVAL_MISS
            claim_coverage[claim.claim_id] = {
                "claim_id": claim.claim_id,
                "surface_text": claim.surface_text,
                "canonical_field": claim.canonical_field,
                "evidence_ids": [evidence_ids[index] for index in indexes],
                "resolved": bool(indexes) and not claim_conflicts,
                "conflicts": claim_conflicts,
                "entity": claim.entity,
                "evidence_state": claim_state,
                "resolution_relation": resolution_relation,
                "matched_parent_entity": matched_parent,
            }
        resolved = [
            field_name for field_name in required
            if any(
                item["canonical_field"] == field_name and item["resolved"]
                for item in claim_coverage.values()
            )
        ]
    else:
        for field_name in required:
            indexes = _matching_evidence_indexes(
                field_name, all_evidence, entity_terms
            )
            field_evidence[field_name] = indexes
            if indexes:
                resolved.append(field_name)
    missing = [field_name for field_name in required if field_name not in resolved]
    contradictions = _contradictions(combined, frame)
    contradictions.extend(
        str(value.get("message") or value.get("fact_key") or "تعارض قيم")
        for value in evidence_conflicts
    )
    fact_sensitive = bool(set(required) & _SENSITIVE_FIELDS)
    if claim_coverage:
        entity_supported = all(
            value["resolved"]
            for value in claim_coverage.values()
            if value["canonical_field"] not in {"source", "privacy", "general"}
        )
    else:
        entity_supported = not entity_terms or any(
            field_evidence.get(field_name)
            for field_name in required
            if field_name not in {"source", "privacy", "general"}
        )
    if set(required) <= {"source", "privacy", "general"}:
        entity_supported = True
    sufficient = (
        not missing
        and not contradictions
        and bool(combined.strip())
        and entity_supported
        and not plan.unresolved_clauses
        and all(
            value["resolved"] for value in claim_coverage.values()
        )
    )
    evidence_state = _overall_evidence_state(
        sufficient=sufficient,
        contradictions=contradictions,
        claim_coverage=claim_coverage,
        required=required,
        resolved=resolved,
        evidence=all_evidence,
        state_hint=evidence_state_hint,
    )
    return EvidenceMap(
        required_fields=required,
        resolved_fields=resolved,
        missing_fields=missing,
        contradictions=contradictions,
        sufficient=sufficient,
        fact_sensitive=fact_sensitive,
        authoritative_evidence_used=bool(authoritative_evidence),
        entity_terms=entity_terms,
        entity_supported=entity_supported,
        field_evidence=field_evidence,
        claim_coverage=claim_coverage,
        unresolved_clauses=list(plan.unresolved_clauses),
        evidence_state=evidence_state,
    )


# Compatibility aliases keep external callers and old trace readers working
# while the online runtime and new metadata use the non-gating Evidence Map.
EvidenceContract = EvidenceMap


def build_evidence_contract(*args, **kwargs) -> EvidenceMap:
    return build_evidence_map(*args, **kwargs)


__all__ = [
    "EvidenceMap", "build_evidence_map",
    "EvidenceContract", "build_evidence_contract",
    "SUPPORTED", "TRUE_NOT_FOUND", "RETRIEVAL_MISS",
    "RELATIONSHIP_UNRESOLVED", "CONFLICTING_EVIDENCE",
    "INCOMPLETE_EVIDENCE", "PERMISSION_DENIED", "SYSTEM_FAILURE",
    "VERIFIED_EMPTY_RESULT", "EVIDENCE_STATES",
]

_FIELD_EXPANSIONS = {
    "institution_type": "نوع الجامعة مؤسسة مستقلة حكومية خاصة أهلية",
    "fee": "رسوم سعر الساعة الثوابت الفصلية",
    "requirements": "الشروط المتطلبات الأهلية",
    "link": "الرابط الرسمي الصفحة البوابة النموذج",
    "contact": "البريد الهاتف جهة التواصل",
    "date": "الموعد التاريخ التقويم",
    "documents": "الوثائق الأوراق المطلوبة",
    "faculties": "كليات الجامعة عدد الكليات أسماء الكليات",
    "programs": "البرامج التخصصات المسارات",
    "source": "المصدر المرجع تاريخ التحقق",
    "admissions": "معدل القبول مفتاح القبول الفروع",
    "admission_cutoff": "مفتاح القبول الحد الأدنى لمعدل الثانوية النسبة والفرع",
    "branch": "فرع الثانوية المسموح للبرنامج",
    "account_access": "استعادة الحساب كلمة المرور جهة الدعم الرسمية",
    "scholarships": "المنح الإعفاء شروط المنحة",
    "procedures": "الخطوات الإجراء الطلب",
    "deadlines": "آخر موعد تاريخ البداية النهاية",
    "contacts": "جهة التواصل البريد الهاتف العنوان",
    "people": "الاسم المسمى الوظيفي الجهة",
}


def missing_field_query(plan: QueryPlan, contract: EvidenceMap) -> str | None:
    """One bounded deterministic expansion for uncovered/conflicting evidence."""
    additions = [
        _FIELD_EXPANSIONS[field_name]
        for field_name in contract.missing_fields
        if field_name in _FIELD_EXPANSIONS
    ]
    if not additions:
        if contract.contradictions or not contract.entity_supported:
            scope = " ".join(contract.entity_terms)
            suffix = "الدليل المطابق للكيان والمرحلة المطلوبة دون خلط"
            return plan.standalone_query + f" ({scope} {suffix})"
        return None
    return plan.standalone_query + " (" + "؛ ".join(dict.fromkeys(additions)) + ")"


__all__.append("missing_field_query")
