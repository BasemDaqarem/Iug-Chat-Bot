"""Deterministic conversation state and query planning.

No model call is used here.  The frame is deliberately small and derives only
from user-authored turns, so a mistaken assistant answer cannot become a new
constraint.  It enriches retrieval and the final prompt; it never answers the
user directly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from app import name_vocabulary
from app import query_rewrite
from app.sessions import is_fresh
from app.text_norm import normalize_arabic, tokenize


_DOMAIN_MARKERS = {
    "fees": ("رسوم", "سعر", "تكلف", "ادفع", "دفع", "دينار", "ساعة"),
    "admissions": ("قبول", "يقبل", "توجيهي", "ثانوية", "التحاق"),
    "scholarships": ("منح", "منحة", "اعفاء", "إعفاء", "مساعدة مالية"),
    "faculties": ("كليات",),
    "programs": ("تخصص", "برنامج", "مسار", "كلية", "قسم"),
    "procedures": ("خطوات", "طلب", "تسجيل", "تأجيل", "انسحاب", "تحويل"),
    "deadlines": ("موعد", "متى", "تاريخ", "آخر يوم"),
    "documents": ("وثائق", "اوراق", "أوراق", "شهادة", "تصديق"),
    "contacts": ("تواصل", "بريد", "ايميل", "هاتف", "رقم", "عنوان", "مكان"),
    "people": ("رئيس", "عميد", "مدير", "مسؤول", "نائب"),
    "privacy": ("ترتيب", "هوية", "بيانات طالب", "معدل طالب"),
}

_EXPECTED_BY_DOMAIN = {
    "fees": "numeric_fee",
    "admissions": "eligibility_or_requirements",
    "scholarships": "eligibility_or_list",
    "faculties": "faculty_count_or_list",
    "programs": "program_or_list",
    "procedures": "ordered_steps",
    "deadlines": "date_or_schedule",
    "documents": "document_list",
    "contacts": "exact_contact",
    "people": "person_and_role",
    "privacy": "safe_refusal_or_own_record",
}

_TOPIC_MARKERS = (
    "تأجيل", "انسحاب", "تحويل", "تسجيل", "قبول", "منح", "رسوم",
    "تخصصات", "برامج", "كليات", "معدل", "رقم الجلوس", "وصف المساق",
    "بوابة", "نموذج", "تخرج", "وثائق", "عميد", "رئيس",
)

_REFERENCE_WORDS = {
    "الرقم", "رقمه", "رقمها", "مكانه", "مكانها", "شروطه", "شروطها",
    "رسومه", "رسومها", "رابطه", "رابطها", "الطلبات", "الطلبات السابقة",
    "المذكور", "السابق", "هؤلاء", "هذول", "هدول", "هذه", "هذا",
    "الخطة", "الموعد", "الرابط", "القائمة", "المبلغ", "الجهة",
    "المفتاح", "مفتاحه", "مفتاحها",
}

# أدوات السؤال المعتمدة في فرز البنود: البند الذي يحملها طلبُ معرفةٍ لا
# قيدُ سياق. «كمان/أيضاً» ذيل سؤال وجود عامي («في علاج طبيعي كمان؟») كان
# غيابهما يجعل البند سياقاً وصفياً فيسقط من الادعاءات كلياً.
# «لكل كلية / لجميع الكليات / لكل تخصص» — طلبُ جدولٍ مفتوح لا سؤالٌ عن كيان
# بعينه: أي كيان يُستخرج منها وهمٌ يصفّر الأدلة المنظمة كلها.
_OPEN_LIST_MARKERS = (
    "لكل كليه", "لكل الكليات", "لكل كليات", "لجميع الكليات",
    "لكافه الكليات", "لكل تخصص", "لكل التخصصات", "لجميع التخصصات",
    "لكل البرامج", "لجميع البرامج", "لكل برنامج",
)

_INTERROGATIVE_TOKENS = frozenset({
    "ما", "ماذا", "كم", "كيف", "هل", "متى", "اين",
    "أين", "وين", "مين", "شو", "ايش", "اعطني", "اريد",
    "كمان", "ايضا", "أيضا",
    # أفعال القدرة/الإمكان العامية أدوات سؤال فعلية: «باسم بيسال بيقدر
    # يفوت هندسة؟» كان بنده السؤالي يُبلع كسردٍ وصفي فيخرج بلا ادعاءات.
    "بقدر", "بيقدر", "يقدر", "اقدر", "منقدر",
    "بينفع", "ينفع", "بصير", "بيصير", "بجوز", "يجوز", "ممكن",
})

CONTEXT_INDEPENDENT = "independent"
CONTEXT_FOLLOWUP = "followup"
CONTEXT_CORRECTION = "correction"
CONTEXT_ASSISTANT_REFERENCE = "assistant_reference"
CONTEXT_AMBIGUOUS = "ambiguous"

# Code-owned taxonomy shared with the semantic planner.  Keeping these values
# here prevents the LLM-facing schema from silently drifting from the
# deterministic query planner it augments.
CONTEXT_MODES = frozenset({
    CONTEXT_INDEPENDENT,
    CONTEXT_FOLLOWUP,
    CONTEXT_CORRECTION,
    CONTEXT_ASSISTANT_REFERENCE,
    CONTEXT_AMBIGUOUS,
})
CANONICAL_DOMAINS = frozenset({
    *_DOMAIN_MARKERS,
    "account_access",
    "general",
})
CANONICAL_FIELDS = frozenset({
    "institution_type", "fee", "admission_cutoff", "branch",
    "requirements", "link", "contact", "date", "documents",
    "faculties", "programs", "source", "people", "scholarships",
    "scholarship_rate", "scholarship_retention", "procedures",
    "account_access", "general",
})


@dataclass(slots=True)
class ConversationFrame:
    context_mode: str = CONTEXT_INDEPENDENT
    intent: str = "general"
    active_topic: str | None = None
    reference: str | None = None
    degree_level: str | None = None
    branch: str | None = None
    rate: float | None = None
    rate_type: str | None = None
    transfer_scope: str | None = None
    requested_fields: list[str] = field(default_factory=list)
    exclusions: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    ambiguous: bool = False
    followup: bool = False

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)

    def prompt_block(self) -> str:
        rows = []
        labels = {
            "context_mode": "نمط السياق",
            "intent": "النية",
            "active_topic": "الموضوع النشط",
            "reference": "المرجع",
            "degree_level": "المرحلة",
            "branch": "فرع الثانوية",
            "rate": "المعدل",
            "rate_type": "نوع المعدل",
            "transfer_scope": "نطاق التحويل",
        }
        for key, label in labels.items():
            value = getattr(self, key)
            if value is not None and value != "":
                rows.append(f"- {label}: {value}")
        if self.domains:
            rows.append("- المجالات: " + "، ".join(self.domains))
        if self.requested_fields:
            rows.append("- الحقول المطلوبة: " + "، ".join(self.requested_fields))
        if self.exclusions:
            rows.append("- المستبعد صراحة: " + "، ".join(self.exclusions))
        rows.append(f"- سؤال تابع: {'نعم' if self.followup else 'لا'}")
        rows.append(f"- ما زال مبهمًا: {'نعم' if self.ambiguous else 'لا'}")
        return "\n".join(rows)


@dataclass(slots=True)
class ConceptResolution:
    """A context-sensitive interpretation of one surface expression.

    This is diagnostic/planning metadata only.  It never contains an answer
    value and therefore cannot bypass retrieval or the final LLM generation.
    """

    surface_text: str
    canonical_concept: str
    source: str
    confidence: float
    context_used: str | None = None

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ClaimRequirement:
    """One independently retrievable part of the user's request."""

    claim_id: str
    surface_text: str
    canonical_field: str
    entity: str | None
    scope: dict[str, Any]
    answer_type: str
    time_state: str
    retrieval_query: str
    resolution_source: str = "explicit"
    confidence: float = 1.0
    resource_type: str | None = None
    entity_kind: str | None = None

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class QueryPlan:
    original_question: str
    standalone_query: str
    context_mode: str
    intent: str
    domains: list[str]
    entities: dict[str, Any]
    expected_answer_type: str
    is_followup: bool
    is_ambiguous: bool
    is_compound: bool
    is_list_question: bool
    route: str
    needs_reranking: bool
    needs_query_expansion: bool
    claims: list[ClaimRequirement] = field(default_factory=list)
    unresolved_clauses: list[str] = field(default_factory=list)
    concept_resolutions: list[ConceptResolution] = field(default_factory=list)
    needs_semantic_planner: bool = False
    requires_clarification: bool = False
    live_policy: str = "indexed"
    preferred_collections: list[str] = field(default_factory=list)
    preferred_record_types: list[str] = field(default_factory=list)
    semantic_metadata_filters: dict[str, Any] = field(default_factory=dict)
    program_granularity: str = "unspecified"
    referenced_result_set: dict[str, Any] = field(default_factory=dict)
    # Safe discourse/state diagnostics transported with QueryPlan.  This never
    # contains raw set members; the full validated collection remains in the
    # structured runtime state below.
    result_set_diagnostics: dict[str, Any] = field(default_factory=dict)
    # Populated only after the structured admission evaluator runs.  It is a
    # runtime transport object, not part of language-planning authority.
    verified_result_set: dict[str, Any] = field(default_factory=dict)
    # ما كان قابلاً للبحث قبل أن يمسحه قرار الاستيضاح. الاستيضاح يعني «لم
    # أفهم القصد»، لا «لا يوجد ما أبحث عنه» — ومسح المرتكزات كان يجعل
    # `skip_general_retrieval` صحيحاً بالبناء فيصل سؤال الاستيضاح للموديل
    # بلا أي دليل. المرتكزات محفوظة هنا للبوابة وحدها؛ `claims` تبقى فارغة
    # فلا تُعدّ إثباتاً على حلّ الالتباس.
    clarification_anchors: dict[str, Any] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, Any]:
        value = asdict(self)
        anchors = value.pop("clarification_anchors", None) or {}
        value["clarification_anchor_present"] = bool(anchors)
        value["clarification_anchor_kinds"] = sorted(
            key for key, item in anchors.items() if item
        )
        # Members can be large and are reported separately in redacted result-
        # set diagnostics.  They must not inflate or influence QueryPlan.
        value.pop("verified_result_set", None)
        referenced = value.get("referenced_result_set")
        if isinstance(referenced, dict) and referenced:
            safe_keys = {
                "field", "kind", "state_authority", "filters",
                "unique_count", "completeness_verified", "strategy",
                "collection_semantics", "source", "source_turn",
                "operation", "evaluator_version", "index_version",
                "access_scope_hash", "requires_recompute",
                "invalidated_by_current_constraints",
                "authorized_program_count", "evaluated_program_count",
                "conclusive_program_count", "unevaluated_program_count",
                "indeterminate_program_count",
            }
            safe_reference = {
                key: item for key, item in referenced.items()
                if key in safe_keys
            }
            members = referenced.get("members")
            safe_reference["member_count"] = (
                len(members) if isinstance(members, list)
                else referenced.get("unique_count")
            )
            value["referenced_result_set"] = safe_reference
        return value


def _fresh_user_turns(history: list) -> list[str]:
    result = []
    for turn in history[-5:]:
        if not is_fresh(turn):
            continue
        value = str(turn.get("user") or "").strip()
        if value:
            result.append(value)
    return result


def _domains(text: str) -> list[str]:
    norm = normalize_arabic(text)
    found = []
    for domain, markers in _DOMAIN_MARKERS.items():
        if any(normalize_arabic(marker) in norm for marker in markers):
            found.append(domain)
    # «معدلي» وحدها قد تكون عن منحة أو المعدل الجامعي. نية القبول تحتاج
    # اقتران المعدل ببرنامج/تخصص أو فعل قبول، فلا نخلط المجالين.
    if "معدل" in norm and any(
        marker in norm
        for marker in ("تخصص", "برنامج", "كليه", "يقبل", "قبول")
    ):
        if "admissions" not in found:
            found.append("admissions")
    return found or ["general"]


def _active_topic(question: str, history: list) -> str | None:
    texts = [question] + list(reversed(_fresh_user_turns(history)))
    for text in texts:
        normalized_tokens = []
        for raw_token in tokenize(text):
            token = normalize_arabic(raw_token)
            if token.startswith("و") and len(token) > 4:
                token = token[1:]
            if token.startswith("ال") and len(token) > 4:
                token = token[2:]
            normalized_tokens.append(token)
        for marker in _TOPIC_MARKERS:
            normalized_marker = normalize_arabic(marker)
            # الموضوع كلمة/عبارة مستقلة، لا محارف داخل فعل آخر:
            # «أستخرجها» كانت تطابق «تخرج» فتلوّث سؤال إفادة الطالب
            # بموضوع التخرج رغم أن السائل طالب حالي.
            if (
                (" " in normalized_marker and normalized_marker in normalize_arabic(text))
                or (
                    " " not in normalized_marker
                    and any(
                        token.startswith(normalized_marker)
                        for token in normalized_tokens
                    )
                )
            ):
                return marker
    return None


def _reference(question: str, history: list) -> str | None:
    tokens = set(tokenize(question))
    reference_tokens = {normalize_arabic(word) for word in _REFERENCE_WORDS}
    if not (
        tokens.intersection(reference_tokens)
        or query_rewrite.is_bare_pronominal_reference(question)
    ):
        return None
    previous = _fresh_user_turns(history)
    return previous[-1] if previous else None


def classify_context_mode(question: str, history: list) -> str:
    """Classify how much conversational state this turn may consume.

    Independent questions are deliberately isolated from all earlier turns.
    Follow-ups and corrections may use fresh *user-authored* turns only.  A
    referential question with no fresh anchor is ambiguous and should be
    clarified by the LLM instead of inheriting stale state.
    """
    has_fresh_anchor = bool(
        history
        and is_fresh(history[-1])
        and str(history[-1].get("user") or "").strip()
    )
    if query_rewrite.is_correction(question):
        return CONTEXT_CORRECTION if has_fresh_anchor else CONTEXT_AMBIGUOUS
    if query_rewrite.continues_correction_context(question, history):
        return CONTEXT_CORRECTION if has_fresh_anchor else CONTEXT_AMBIGUOUS
    if query_rewrite.is_assistant_response_reference(question):
        return (
            CONTEXT_ASSISTANT_REFERENCE
            if has_fresh_anchor else CONTEXT_AMBIGUOUS
        )
    if _has_same_turn_reference(question):
        # The referent is supplied earlier in this same user message.  An
        # attached pronoun such as «منها» must not open unrelated dialogue
        # history or turn a new-session compound question into a clarification.
        return CONTEXT_INDEPENDENT
    # دورٌ يعترض على جواب المساعد أو يستفسر عن قيمةٍ منه يبقى إشارةً إلى
    # ذلك الجواب مهما حمل من إحالات لفظية («غير متوفره وانت تقول 80؟») —
    # أولويته أعلى من التصنيف المرجعي العام الذي يليه.
    if has_fresh_anchor and query_rewrite.challenges_previous_answer(
        question, history
    ):
        return CONTEXT_ASSISTANT_REFERENCE
    academic_constraint_followup = (
        query_rewrite.needs_academic_constraint_context(question, history)
    )
    if (
        not query_rewrite.needs_history_context(question)
        and not academic_constraint_followup
    ):
        # آخر فحص قبل قطع السجل: لا تحدٍّ للجواب السابق ولا إحالة مرجعية
        # ⇒ سؤال مستقل معزول كما هو.
        return CONTEXT_INDEPENDENT
    if not has_fresh_anchor:
        return CONTEXT_AMBIGUOUS
    expanded = query_rewrite.with_history_context(question, history)
    return CONTEXT_FOLLOWUP if expanded != question else CONTEXT_AMBIGUOUS


def _rate_type(question: str, domains: list[str]) -> str | None:
    norm = normalize_arabic(question)
    if "تراكمي" in norm or "جامعي" in norm:
        return "university_gpa"
    if "ثان" in norm or "توجيهي" in norm or "admissions" in domains:
        return "high_school"
    return None


def _transfer_scope(text: str) -> str | None:
    norm = normalize_arabic(text)
    if "تحويل" not in norm:
        return None
    if any(mark in norm for mark in ("من جامعه", "جامعة اخرى", "خارجي", "بين الجامعات")):
        return "external"
    if any(mark in norm for mark in ("داخل", "بين التخصصات", "تخصص لتخصص")):
        return "internal"
    return "unspecified"


def explicit_requested_fields(question: str) -> list[str]:
    """Return only fields stated in the current text.

    Unlike :func:`_requested_fields`, this helper never falls back to inferred
    domains.  Contracts that arbitrate a follow-up can therefore distinguish a
    field explicitly requested now from fields inherited or guessed elsewhere.
    """
    norm = normalize_arabic(question)
    fields = []
    mapping = {
        "institution_type": (
            "حكوميه", "حكومية", "خاصه", "خاصة", "اهليه", "أهلية",
            "مؤسسه مستقله", "مؤسسة مستقلة",
        ),
        "fee": ("رسوم", "سعر", "تكلف", "ادفع"),
        "requirements": ("شرط", "شروط", "متطلبات"),
        "link": ("رابط", "بوابه", "صفحه", "نموذج"),
        "contact": ("بريد", "ايميل", "هاتف", "تواصل"),
        "date": ("متى", "موعد", "تاريخ"),
        "documents": ("وثائق", "اوراق", "أوراق"),
        "faculties": ("كليات",),
        "programs": ("تخصص", "برنامج", "مسار", "كلية"),
        "source": ("مصدر", "مرجع"),
    }
    for field_name, markers in mapping.items():
        if any(normalize_arabic(marker) in norm for marker in markers):
            fields.append(field_name)
    return fields


def _requested_fields(question: str, domains: list[str]) -> list[str]:
    fields = explicit_requested_fields(question)
    return fields or list(dict.fromkeys(domains))


_CLAUSE_BREAK_RE = re.compile(
    # «ما» بعد أداة زمنية/تشبيهية («بعد ما ينقبل»، «قبل ما أدفع») مصدريةٌ
    # لا استفهامية — الفصل عندها كان يقصم «بعد ما ينقبل طلبي» إلى «بعد» +
    # «ما ينقبل طلبي» فيتشظى السؤال ادعاءاتٍ بلا معنى.
    r"(?:[؛;\n]+|[.!؟?]+\s*|"
    r"(?<!بعد)(?<!قبل)(?<!مثل)(?<!زي)(?<!عشان)(?<!بدون)"
    r"\s+(?=و?(?:ما|ماذا|كم|كيف|هل|متى|أين|اين|"
    # «من» غالباً حرف جر داخل الطلب («الانسحاب من المساق»)، بينما
    # «مَن؟» الدارجة تُكتب في البيانات عادةً «مين».  لا نفصل حرف الجر
    # إلى ادعاء وهمي؛ ونبقي «ومن ...؟» كفاصل صريح.
    r"وين|مين|ومن|وشو|وايش)\b)|\s+(?=و(?:المفتاح|مفتاح(?:ه|ها)?|الرسوم|"
    r"رسوم(?:ه|ها)?|السعر|سعر(?:ه|ها)?|الرابط|رابط(?:ه|ها)?|الشروط|"
    r"شروط(?:ه|ها)?|الموعد|موعد(?:ه|ها)?|الفرع|فرع(?:ه|ها)?)(?:\b|$))|"
    r"\s+(?=و(?:ما\s+)?معدل\s+(?:الاستمرار|استمرار(?:ه|ها)?)(?:\b|$)))",
    re.IGNORECASE,
)

_KEY_RE = re.compile(
    r"(?:مفتاح\s+القبول|متفاح\s+القبول|المفتاح|مفتاح(?:ه|ها)?|متفاح)"
)
_NON_ADMISSION_KEY_MARKERS = (
    "حساب", "كلمه المرور", "كلمة المرور", "باسورد", "password",
    "مفتاح الدوله", "مفتاح الدولة", "مفتاح الاتصال", "لوحه المفاتيح",
    "لوحة المفاتيح", "مفتاح الباب", "مفتاح السياره", "مفتاح السيارة",
)
_ACADEMIC_ENTITY_MARKERS = (
    "تخصص", "برنامج", "كليه", "كلية", "قسم", "هندس", "طب", "تمريض",
    "علم", "حاسوب",
    "قباله", "قبالة", "علوم", "اداب", "آداب", "تربيه", "تربية",
    "شريعه", "شريعة", "اقتصاد", "تكنولوجيا", "بكالوريوس", "ماجستير",
)
_ENTITY_NOISE_TOKENS = {
    "ما", "وما", "ماذا", "وماذا", "كم", "وكم", "كام", "وكام", "كيف", "وكيف", "هل",
    "وهل", "متى", "ومتى", "اين", "وين", "من", "مين", "شو", "وشو",
    "ايش", "وايش", "اعطني", "اعطيني", "اريد", "بدي", "ممكن",
    "يمكن", "التي", "الذي", "اذا", "كان", "تكون", "عن", "في", "على",
    "الى", "مع", "لدى", "عند", "الجامعه", "الاسلاميه", "غزه",
    "رسم", "رسوم", "سعر", "ساعه", "تكلفه", "ثوابت", "مفتاح", "المفتاح",
    "قبول", "القبول", "معدل", "معدلي", "نسبه", "نسبتي", "الحد",
    "الادنى", "الادني", "فرع", "الفرع", "تخصص", "تخصصات", "التخصص", "التخصصات",
    "برنامج", "برامج", "البرنامج", "البرامج", "كليه", "كليات", "الكليه",
    "الكليات", "قسم", "اقسام", "القسم", "الاقسام", "المتاح", "المتاحه", "خيارات",
    "خيار", "الخيار", "الخيارات", "الممكن", "الممكنه", "الممكنة", "اكاديمي", "اكاديميه", "يقبلني", "تقبلني",
    "رابط", "الرابط", "شروط", "متطلبات", "موعد", "تاريخ", "تواصل",
    "بريد", "هاتف", "رئيس", "عميد", "مدير", "مسوول",
    "هذا", "هذه", "ذلك", "تلك", "هاي", "طيب", "تمام", "حسنا",
    "اقدم", "تقديم", "قدم", "اعمل", "انجز", "احصل", "اعرف", "تقلي",
    "بتقدر", "طلب", "الطلب", "التسجيل", "تسجيل", "الالتحاق", "التحاق",
    "مفتاحه", "مفتاحها", "رسومه", "رسومها", "رابطه", "رابطها",
    "التنسيق", "تنسيق", "القبول", "قبول", "متفاح",
    "مفاتيح", "المفاتيح",
    "شروطه", "شروطها", "موعده", "موعدها", "الان", "اليوم", "حاليا",
    "المفتوح", "المفتوحه", "علامه", "العلامه", "درجه", "الدرجه",
    "اقل", "الاقل", "الأقل",
    "نتيجه", "النتيجه", "عدد", "العدد", "اذكر", "اذكرهم", "جميع", "كل", "اسماء",
    "قائمه", "القائمه", "الكامله", "انا", "اقصد", "مش", "نفسه",
    "نفسها", "مطلوب", "المطلوب", "حسب", "عمداء", "عمداءهم", "روساء", "مدراء",
    "احقق", "يحقق", "تحقق", "يتيح", "يمكنني", "يمكنك", "دخول", "ادخل",
    "التقديم", "تقديم", "الشرط", "شرط", "المبديي", "المبدئي",
    "مبديي", "مبدئي", "مبدييا", "مبدئيا", "مضمون", "مضمونه",
    "موكد", "مؤكد", "قبولي", "تسمح", "يسمح", "لي",
    # ضمائر/روابط عامية لا كيانات برامج: «التخصصات المتاحة الي» كان يبني
    # كياناً وهمياً اسمه «الي» فيفشل عقد الأدلة رغم وجود البرامج.
    "الي", "اللي", "هذول", "هدول", "هولاء",
    "البيانات", "الحاليه", "الحالية",
    "لا", "يوجد", "امتحان", "الامتحان", "اختبار", "الاختبار",
    "خاص", "خاصه", "قبل",
    "منحه", "منحة", "المنحه", "المنحة", "استمرار", "استمرارها",
    "استمراره", "الاستمرار",
}
_LIVE_MARKERS = (
    "الان", "الآن", "اليوم", "حاليا", "حالياً", "هذه الساعه", "هذه الساعة",
    "مفتوح حاليا", "متاح حاليا", "ساري حاليا", "احدث", "أحدث",
)

_CLAIM_MARKERS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("institution_type", (
        "حكوميه", "حكومية", "جامعه خاصه", "جامعة خاصة",
        "جامعه اهليه", "جامعة أهلية", "مؤسسه مستقله", "مؤسسة مستقلة",
    ), "institution_type"),
    # صيغ الفعل «دفع» تحديداً (ادفع/بدفع/يدفع…) لا الجذر «دفع» وحده —
    # الجذر المجرد يطابق «دفعة» (batch) فيقلب سؤال الدفعات سؤالَ رسوم.
    ("fee", (
        "رسم", "رسوم", "سعر", "تكلف", "دينار", "ثوابت",
        "ادفع", "بدفع", "يدفع", "ندفع", "تدفع", "مجاني", "مجانا", "مبلغ",
    ), "numeric_fee"),
    ("branch", ("اي فرع", "أي فرع", "الفرع", "الفروع"), "branch_or_scope"),
    ("link", (
        "رابط", "بوابه", "بوابة", "صفحه", "صفحة", "نموذج",
        # نية «أين أجد المورد؟» طلبُ رابط وإن غابت كلمة رابط نفسها.
        "وين الاقي", "وين بلاقي", "وين القى", "من وين اجيب", "اين اجد",
    ), "exact_link"),
    # «كيف أتصل بالجامعة؟» كانت تُصنّف إجراءات فتُجاب بخطوات التسجيل بدل
    # الهاتف والبريد المنشورين (ثبت حياً T110). أفعال الاتصال نيةُ تواصل لا
    # إجراءً إدارياً، وتسبق «تسجيل/طلب» في الترتيب أدناه.
    ("contact", (
        "بريد", "ايميل", "إيميل", "هاتف", "تواصل", "اتواصل", "نتواصل",
        "اتصل", "الاتصال", "اتصال", "رقم الجامعه", "رقم الهاتف",
        # «كيف أراسل الكلية؟» طلبُ عنوان تواصل لا إجراء إداري (ثبت حياً C004).
        "اراسل", "نراسل", "يراسل", "راسل", "مراسله", "مراسلة",
    ), "exact_contact"),
    ("date", ("متى", "موعد", "تاريخ", "اخر يوم", "آخر يوم"), "date_or_schedule"),
    ("documents", ("وثائق", "اوراق", "أوراق", "مستندات"), "document_list"),
    ("requirements", (
        "شرط", "شروط", "متطلبات", "اهليه", "أهلية",
        "امتحان", "الامتحان", "اختبار", "الاختبار",
        "تحتاج ترجمه", "تحتاج ترجمة", "مطلوب ترجمه", "مطلوب ترجمة",
        "هل تقبل", "هل يقبل", "تقبلونه", "تقبلها", "حد ", "اقل علامه",
        "أقل علامة", "علامه للمساق", "علامة للمساق",
        # المقابلة المطلوبة شرط/سياسة قبول، لا بند عام غامض. إدراجها هنا
        # لا يثبت أن كل البرامج تشترط مقابلة؛ بل يوجّه استرجاع سجل الشرط.
        "مقابله", "مقابلة",
        # Policy/decision questions are requirements too.  Treating these
        # clauses as ``general`` made the planner ask the user to clarify the
        # exact thing they had already specified (refund/classification).
        "هل تعتبر", "تعتبرونها", "تعتبرها", "هل استرد", "أستردها",
        "استردها", "استرجع", "استرداد",
        "تأشيره", "تأشيرة", "تصريح الدخول",
    ), "requirements"),
    ("source", ("مصدر", "مرجع"), "source_metadata"),
    ("people", (
        "رئيس", "رؤساء", "عميد", "عمداء", "مدير", "مدراء", "مسؤول", "نائب",
        # أفعال الرئاسة الدارجة: «مين بيرأس كلية العلوم الصحية؟» كانت تسقط
        # في الحقل العام فتُقابَل باستيضاح «أي جامعة تقصد؟» (ثبت حياً V003).
        "يراس", "بيراس", "تراس", "براس", "يترأس", "يتراس", "المسوول عن",
    ), "person_and_role"),
    ("scholarships", ("منحه", "منحة", "منح", "اعفاء", "إعفاء"), "eligibility_or_list"),
    ("procedures", (
        "خطوة", "خطوات", "اجراء", "إجراء", "تسجيل", "تأجيل",
        "انسحاب", "تحويل", "طلب الالتحاق", "رقم الجلوس", "رقم الهوية",
        "ينفع", "استخدام الهوية", "استخدام الهويه", "يصدقها", "تصديقها",
        # معادلة المساقات وسياق الطالب المحوَّل: «شو المعادلات اللي بيقدر
        # يعملها» كان بلا أي علامة فيسقط «غير محسوم» في الأسئلة المركبة.
        "معادل", "محول",
    ), "ordered_steps"),
    ("programs", (
        "تخصصات", "برامج", "مسارات", "الاقسام", "الأقسام",
        # «شو أقسام أصول الدين؟» — الجمع المجرّد بلا «ال» كان يسقط في
        # الحقل العام فيُجاب باسم الكلية وحده بلا قائمة (ثبت حياً T120).
        "اقسام", "أقسام",
        # المفرد سؤال مشروع عن برنامج واحد («شو اسم برنامج الطب؟») —
        # حصر العلامات بالجمع كان يتركه general فيتحول استيضاحاً فارغاً.
        "برنامج", "تخصص",
        # مدة الدراسة من حقول سجل البرنامج نفسه.
        "سنه دراس", "سنة دراس", "سنوات الدراس", "مدة الدراس", "مده الدراس",
    ), "program_or_list"),
    ("faculties", ("كليات",), "faculty_count_or_list"),
)

_FIELD_QUERY_EXPANSIONS = {
    "institution_type": (
        "نوع الجامعة مؤسسة أكاديمية مستقلة حكومية خاصة أهلية "
        "الإشراف والاعتماد"
    ),
    "fee": "رسوم سعر الساعة والثوابت والعملة",
    "admission_cutoff": "مفتاح القبول الحد الأدنى لمعدل الثانوية النسبة والفرع",
    "branch": "فرع الثانوية المسموح للبرنامج",
    "link": "الرابط الرسمي الصفحة البوابة النموذج",
    "contact": "البريد والهاتف وجهة التواصل الرسمية",
    "date": "الموعد التاريخ وفترة التقديم",
    "documents": "الوثائق والأوراق المطلوبة",
    "requirements": "الشروط والمتطلبات والأهلية",
    "source": "المصدر وتاريخ التحقق",
    "people": "الاسم والمسمى الوظيفي والجهة",
    "scholarships": "المنحة والإعفاء وشروط الأهلية",
    "scholarship_rate": "نسبة المنحة discount_percentage",
    "scholarship_retention": "معدل استمرار المنحة retention_gpa_required",
    "procedures": "الخطوات والإجراء والجهة المسؤولة",
    "programs": "البرامج والتخصصات والمسارات",
    "faculties": "كليات الجامعة عدد الكليات أسماء الكليات",
}


_REGISTRATION_ACTION_TOKENS = frozenset({
    "اسجل", "بسجل", "نسجل", "يسجل", "تسجل", "سجلت",
})
_DEFERRAL_ACTION_TOKENS = frozenset({
    "اجل", "اجلت", "باجل", "ناجل", "ياجل", "تاجل", "اجيل", "اوجل",
})
_DEFERRAL_OBJECT_MARKERS = (
    "فصل", "دراسه", "دراسة", "مساق", "سنه", "سنة", "الجامعه", "الجامعة",
)
_DOCUMENT_ACTION_OBJECT_MARKERS = (
    "افاده", "إفادة", "كشف", "شهاده", "شهادة", "وثيقه", "وثيقة",
    "وثائق", "ورقه", "ورقة", "اوراق", "أوراق", "مستند", "طلب",
    "معامله", "معاملة", "التحاق",
)
_SCHEDULE_LOOKUP_ACTION_TOKENS = frozenset({
    "اعرف", "اشوف", "بشوف", "الاقي", "بلاقي", "اجد",
})
_SCHEDULE_OBJECT_MARKERS = (
    "جدول", "مواعيد المحاضرات", "مواعيد الامتحانات",
)
_FIRST_PERSON_HOW_ACTION_PREFIXES = (
    # أفعال معاملة/بوابة عامة. المطابقة على الفعل نفسه لا على حرف «أ»؛
    # وإلا صارت أسماء مثل «أخبار/أداء/أجواء/أقسام/أسعار» إجراءات.
    "اعمل", "اسوي", "انشئ", "افتح", "اقدم", "اتقدم", "اعبي",
    "املا", "ارفق", "ارفع", "ارسل", "ادخل", "استخدم", "احصل",
    "استخرج", "اصدر", "اطبع", "احمل", "انزل", "ادفع", "اسدد",
    "اختار", "اغير", "اعدل", "احذف", "الغي", "اسحب", "اراجع",
    "اتابع", "اتاكد", "استعلم", "استفسر", "اتواصل", "احجز",
    "اجدد", "احول", "انقل", "اضيف", "اثبت", "اوقع", "اعتمد",
    "اطلب", "اعرف", "اطلع",
)
_PROCEDURE_REQUEST_CONTEXT_MARKERS = (
    "كيف", "وين", "اين", "أين", "بدي", "اريد", "أريد", "عايز",
    "حاب", "خطوه", "خطوة", "خطوات", "طريقه", "طريقة",
)


def _has_procedure_request_context(clause: str) -> bool:
    norm = normalize_arabic(clause)
    return any(
        normalize_arabic(marker) in norm
        for marker in _PROCEDURE_REQUEST_CONTEXT_MARKERS
    )


def _query_expansion(field_name: str, clause: str) -> str | None:
    """Choose retrieval vocabulary, including the direction of request actions."""
    if field_name != "procedures":
        return _FIELD_QUERY_EXPANSIONS.get(field_name)
    direction = query_rewrite.request_action_direction(clause)
    if direction == "creation":
        return "تقديم الطلب خطوات التقديم"
    if direction == "cancellation":
        return "إلغاء الطلب خطوات الإلغاء والجهة المسؤولة"
    return _FIELD_QUERY_EXPANSIONS["procedures"]


def _has_first_person_how_action(tokens: list[str]) -> bool:
    """Recognize a bounded administrative verb after ``كيف``.

    Arabic nouns and adjectives commonly begin with alef, so the initial
    letter alone is not grammatical evidence of a first-person action.
    """
    normalized_prefixes = tuple(
        normalize_arabic(prefix) for prefix in _FIRST_PERSON_HOW_ACTION_PREFIXES
    )
    for index, token in enumerate(tokens):
        if token != "كيف":
            continue
        for candidate in tokens[index + 1:index + 4]:
            candidate = re.sub(r"^ا{2,}", "ا", candidate)
            if any(candidate.startswith(prefix) for prefix in normalized_prefixes):
                return True
    return False


# «ليش أسجل بالجامعة الإسلامية؟» — «لماذا» يسأل عن السبب والميزة، لا عن
# خطوات التسجيل؛ الفعل نفسه في الجملتين والذي يفرّقهما أداة الاستفهام.
_REASON_QUESTION_RE = re.compile(
    r"(?:^|\s)(?:و)?(?:ليش|ليه|لماذا|لمذا|لشو|علاش|لايه|ليس)(?:\s|$)"
)
# «ليش ما بقدر أسجل؟» شكوى إجرائية لا سؤال عن ميزة: النفي أو ذكر تعثّر
# يعيد الجملة إلى الإجراءات.
_PROCEDURE_TROUBLE_RE = re.compile(
    r"(?:^|\s)(?:ما|مش|لا|مو|بدون)(?:\s|$)|"
    r"(?:فشل|رفض|مرفوض|معلق|متعطل|مشكله|خطا|عالق|توقف|زبط)"
)


def _asks_for_reasons(clause: str) -> bool:
    """A «why» question wants motives, not the steps of the action it names."""
    norm = normalize_arabic(clause)
    if not _REASON_QUESTION_RE.search(norm):
        return False
    return not _PROCEDURE_TROUBLE_RE.search(norm)


_ADVANTAGE_MARKERS = (
    "مميزات", "مميزه", "مميزة", "ميزة", "مزايا",
)
_ADVANTAGE_CHOICE_PREFIXES = (
    "اختار", "اسجل", "التحق", "ادرس",
)
_GENERIC_OTHER_INSTITUTION_MARKERS = (
    "جامعه ثانيه", "جامعة ثانية", "جامعه اخرى", "جامعة أخرى",
    "جامعه غيرها", "جامعة غيرها",
)


def _asks_for_host_university_advantages(question: str) -> bool:
    """Resolve a broad IUG-choice question without inventing a competitor.

    An unnamed «other university» does not supply facts that can be compared,
    but it also does not make the user's request unclear: the evidence-backed
    advantages of this university are a complete, useful answer.  A specific
    foreign institution remains outside this shortcut and keeps the ordinary
    comparison path.
    """
    norm = normalize_arabic(question)
    tokens = set(tokenize(question))
    explicit_advantage = any(
        normalize_arabic(marker) in norm for marker in _ADVANTAGE_MARKERS
    )
    reasoned_choice = bool(
        _asks_for_reasons(question)
        and any(
            token.startswith(tuple(
                normalize_arabic(prefix)
                for prefix in _ADVANTAGE_CHOICE_PREFIXES
            ))
            for token in tokens
        )
    )
    if not (explicit_advantage or reasoned_choice):
        return False
    # A programme can have advantages too.  This contract is intentionally
    # limited to an institution subject, not every occurrence of «مميزات».
    if "جامع" not in norm:
        return False
    vocabulary = name_vocabulary.installed()
    specific_foreign = [
        value
        for value in vocabulary.foreign_institutions_in(question)
        if not any(
            normalize_arabic(marker) in normalize_arabic(value)
            for marker in _GENERIC_OTHER_INSTITUTION_MARKERS
        )
    ]
    return not specific_foreign


def _has_procedure_action(clause: str) -> bool:
    """Detect an actual administrative action without treating bare «كيف» as one."""
    if _asks_for_reasons(clause):
        return False
    token_list = tokenize(clause)
    tokens = set(token_list)
    # خطأ لوحة مفاتيح شائع بعد همزة الاستفهام/المتكلم: «اأجل» تصبح
    # «ااجل» بعد التطبيع. نصححه لأغراض مطابقة فعل الإجراء فقط.
    action_tokens = tokens.union(
        re.sub(r"^ا{2,}", "ا", token) for token in tokens
    )
    norm = normalize_arabic(clause)
    if query_rewrite.request_action_direction(clause):
        return True
    if _has_first_person_how_action(token_list):
        return True
    if action_tokens.intersection(_REGISTRATION_ACTION_TOKENS):
        return True
    if any(
        token.startswith(("انسحب", "ينسحب", "بنسحب"))
        for token in action_tokens
    ):
        return True
    if (
        _has_procedure_request_context(clause)
        and any(
            token.startswith(("استخرج", "استخراج", "اطلع"))
            for token in action_tokens
        )
    ):
        return True
    if action_tokens.intersection(_DEFERRAL_ACTION_TOKENS) and any(
        normalize_arabic(marker) in norm for marker in _DEFERRAL_OBJECT_MARKERS
    ):
        return True
    if action_tokens.intersection(_SCHEDULE_LOOKUP_ACTION_TOKENS) and any(
        normalize_arabic(marker) in norm for marker in _SCHEDULE_OBJECT_MARKERS
    ):
        return True
    document_action = any(
        token.startswith(("اصدق", "صدق", "احصل", "اصدر", "اقدم", "ارفع"))
        for token in action_tokens
    )
    return (
        document_action
        and _has_procedure_request_context(clause)
        and any(
            normalize_arabic(marker) in norm
            for marker in _DOCUMENT_ACTION_OBJECT_MARKERS
        )
    )


def split_request_clauses(question: str) -> list[str]:
    """Split explicit request parts without treating ordinary Arabic ``و`` as a separator."""
    # ثلاث نقاط/علامة الحذف وقفة كتابية داخل الجملة، لا حدّ سؤال جديد.
    # فصلها كان يحول «كيف الدوام... وجاهي أم عن بعد» إلى إجراء + بديل
    # غير محسوم، وكذلك يقص تفسير التصحيح «بسبب الحرب... أصبح التعليم...».
    question = re.sub(r"\s*(?:\.{2,}|…+)\s*", " ", question)
    clauses = []
    for value in _CLAUSE_BREAK_RE.split(question):
        cleaned = value.strip(" \t\r\n،,:.-؟?!؛;")
        if cleaned.startswith("و") and len(cleaned) > 1:
            possible = cleaned[1:].lstrip()
            if possible.startswith((
                "ما", "ماذا", "كم", "كيف", "هل", "متى", "أين", "اين",
                "وين", "من", "مين", "شو", "ايش", "المفتاح", "مفتاح",
                "الرسوم", "رسوم", "السعر", "سعر", "الرابط", "رابط",
                "الشروط", "شروط", "الموعد", "موعد", "الفرع", "فرع",
                "معدل",
            )):
                cleaned = possible
        if cleaned:
            clauses.append(cleaned)
    while clauses and normalize_arabic(clauses[0]) in {
        "طيب", "تمام", "حسنا", "اوكي", "حلو", "معلش",
    }:
        clauses.pop(0)
    # «بدي اقدم طلب مراجعة، كيف؟» — أداة استفهام يتيمة بعد الفاصل جزء من
    # البند السابق لا بند مستقل: تركها منفصلة كان يُنتج ادعاء «كيف» الأعمى
    # فيطرد ادعاء الطلب المسمى ويجلب إجراءً مجاوراً خاطئاً.
    merged: list[str] = []
    for clause in clauses:
        if merged and normalize_arabic(clause) in _INTERROGATIVE_TOKENS:
            merged[-1] = merged[-1] + " " + clause
        else:
            merged.append(clause)
    clauses = merged
    # بديل قصير بعد نقطة مفردة تابع للسؤال السابق، لا طلب مستقل:
    # «كيف الدوام؟ وجاهي أم عن بعد» يبقى سؤالاً واحداً.  الاشتراط بوجود
    # أداة بدائل وبقصر الذيل يمنع دمج سؤال ثانٍ مكتمل بلا علاقة.
    merged_alternatives: list[str] = []
    for clause in clauses:
        tokens = tokenize(clause)
        is_short_alternative = bool(
            len(tokens) <= 6
            and set(tokens).intersection({"ام", "أم", "او", "أو", "ولا"})
            and not set(tokens).intersection(_INTERROGATIVE_TOKENS)
        )
        if merged_alternatives and is_short_alternative:
            merged_alternatives[-1] += " " + clause
        else:
            merged_alternatives.append(clause)
    clauses = merged_alternatives
    return clauses or ([question.strip()] if question.strip() else [])


def _eligibility_faculty_entity(clause: str) -> str | None:
    """كيان ادعاء الأهلية المرقّى من قصة: كلمات الكليات/التخصصات وحدها.

    الجملة السردية كاملة («كنت بشرب مية وفجأة رن التليفون…») كانت تصير
    كياناً إلزامياً لا يطابقه أي دليل فيُنكر مفتاح موجود.
    """
    faculty_marks = query_rewrite._FACULTY_MARKS + (
        "حاسوب", "معلومات", "صيدل", "قانون",
    )
    hits: list[str] = []
    for token in tokenize(clause):
        normalized = normalize_arabic(token)
        # سوابق الجر والعطف ليست جزء الهوية: «للهندسة» ← «الهندسة».
        if normalized.startswith("لل") and len(normalized) > 4:
            normalized = "ال" + normalized[2:]
        elif (
            normalized[:1] in ("ب", "و", "ف")
            and normalized[1:3] == "ال"
            and len(normalized) > 4
        ):
            normalized = normalized[1:]
        if any(mark in normalized for mark in faculty_marks):
            # «لهندسة الحاسوب»: لام جر عارية قبل اسم بلا أل — تُقص فقط إن
            # بقي الاسم مطابقاً لعلامة كلية («لغة» تبقى سليمة).
            if (
                normalized.startswith("ل")
                and not normalized.startswith("لل")
                and not normalized.startswith("لا")
                and len(normalized) > 4
                and any(mark in normalized[1:] for mark in faculty_marks)
            ):
                normalized = normalized[1:]
            if normalized not in hits:
                hits.append(normalized)
    return " ".join(hits[:3]) or None


def _academic_context(text: str) -> bool:
    norm = normalize_arabic(text)
    return any(normalize_arabic(marker) in norm for marker in _ACADEMIC_ENTITY_MARKERS)


def _names_an_institution(text: str) -> bool:
    """Whether the turn names a university outright, ours or another's.

    ``_academic_context`` anchors a turn by *our* academic nouns, so a turn
    whose subject is another university read as unanchored — «قصدي عن جامعة
    الأزهر بغزة» names its subject as plainly as a question can, yet the
    referential «قصدي» made it ambiguous and the answer became a request for
    clarification standing beside an instruction to answer.  A named
    institution is an anchor whoever owns it.
    """
    vocabulary = name_vocabulary.installed()
    return bool(
        vocabulary.names_host_institution(text)
        or vocabulary.foreign_institutions_in(text)
    )


def _latest_academic_anchor(history: list) -> str | None:
    turns = _fresh_user_turns(history)
    for value in reversed(turns):
        if _academic_context(value):
            return value
    return None


def _unique_program_in_user_text(
    text: str, *, degree_level: str | None,
) -> str | None:
    """Resolve exactly one corpus programme from user-authored wording.

    The ordinary recogniser deliberately requires a stored spelling to occur
    verbatim.  Conversation turns often omit Arabic definite articles
    (``لغة عربية`` for ``اللغة العربية``), so a later resource reference used
    to lose an otherwise explicit programme.  Enumerating bounded token spans
    through the vocabulary's scoped *unique* resolver preserves that safety:
    no programme is accepted unless one and only one corpus record matches.
    """
    value = str(text or "").strip()
    if not value:
        return None
    degree = (
        query_rewrite.detect_degree_level(value)
        or degree_level
        or "bachelor"
    )
    vocabulary = name_vocabulary.installed()
    direct = (
        query_rewrite.resolve_study_plan_program(
            value, degree_level=degree,
        )
        or vocabulary.official_name_in_as(value, "program")
    )
    if direct:
        return direct

    tokens = tokenize(value)[:16]
    matches: list[str] = []
    for width in range(1, min(6, len(tokens)) + 1):
        for start in range(0, len(tokens) - width + 1):
            surface = " ".join(tokens[start:start + width])
            candidate = vocabulary.unique_program_in_scope(
                surface,
                faculty=None,
                degree=degree,
            )
            if candidate and candidate not in matches:
                matches.append(candidate)
    return matches[0] if len(matches) == 1 else None


_ADMISSION_BUNDLE_FIELD_ORDER = (
    "admission_cutoff", "fee", "requirements", "link",
)
_ADMISSION_BUNDLE_ANSWER_TYPES = {
    "admission_cutoff": "admission_threshold",
    "fee": "numeric_fee",
    "requirements": "requirements",
    "link": "exact_link",
}


def _program_admission_bundle(
    question: str, *, degree_level: str | None,
) -> tuple[str | None, list[str], bool]:
    """Close a multi-field admission request around one corpus programme.

    ``أسجل`` alone remains ambiguous.  A unique academic programme together
    with two or more explicit admission-profile fields is different: course
    registration has no programme cutoff/requirements bundle, so treating it
    as a new-student programme query removes a needless clarification without
    guessing an answer value.
    """
    stage = query_rewrite.registration_stage(question)
    if stage == "course_registration":
        return None, [], False
    program = _unique_program_in_user_text(
        question, degree_level=degree_level,
    )
    if not program:
        return None, [], False
    norm = normalize_arabic(question)
    explicit = set(explicit_requested_fields(question))
    fields: list[str] = []
    if any(marker in norm for marker in (
        "معدل", "مفتاح القبول", "الحد الادني", "اقل معدل",
    )):
        fields.append("admission_cutoff")
    fields.extend(
        field_name
        for field_name in ("fee", "requirements", "link")
        if field_name in explicit
    )
    fields = [
        field_name
        for field_name in _ADMISSION_BUNDLE_FIELD_ORDER
        if field_name in fields
    ]
    admission_context = bool(
        stage in {"new_student_application", "ambiguous_registration"}
        or query_rewrite.has_admission_intent(question)
    )
    if not admission_context or len(fields) < 2:
        return None, [], False
    inferred_new_student = stage == "ambiguous_registration"
    return program, fields, inferred_new_student


def _latest_validated_program_anchor(
    history: list, *, degree_level: str | None,
) -> str | None:
    """Return the latest typed programme state without reading assistant facts."""
    vocabulary = name_vocabulary.installed()
    for turn in reversed((history or [])[-5:]):
        if not isinstance(turn, dict) or not is_fresh(turn):
            continue
        user_text = str(turn.get("user") or "").strip()
        if not user_text:
            continue

        current = _unique_program_in_user_text(
            user_text, degree_level=degree_level,
        )
        if current:
            return current

        summary = turn.get("planning")
        if not isinstance(summary, dict) or not summary:
            summary = turn.get("planning_summary")
        if isinstance(summary, dict) and summary.get("source") == "semantic":
            values = [
                str(value).strip()
                for value in (summary.get("entity_candidates") or [])
                if str(value or "").strip()
            ]
            values.extend(
                str(item.get("entity") or "").strip()
                for item in (summary.get("claims") or [])
                if isinstance(item, dict)
                and str(item.get("entity") or "").strip()
            )
            canonical = list(dict.fromkeys(
                official
                for value in values
                if (official := vocabulary.official_name_as(value, "program"))
            ))
            if len(canonical) == 1:
                return canonical[0]
            if len(canonical) > 1:
                return None

        # A referential bridge may carry an older typed state; a new
        # self-contained user topic is a hard barrier against stale history.
        if not query_rewrite.needs_history_context(user_text):
            break
    return None


_LINK_FRAGMENT_NOISE = frozenset({
    "رابط", "الرابط", "لينك", "اللينك", "لو سمحت", "ممكن",
    "بدي", "اريد", "اعطني", "اعطيني", "هات", "وين", "اين",
})


def _is_incomplete_link_fragment(question: str) -> bool:
    """Detect a visibly unfinished link subject without guessing its target."""
    if "link" not in explicit_requested_fields(question):
        return False
    vocabulary = name_vocabulary.installed()
    if vocabulary.official_name_in(question):
        return False
    residual: list[str] = []
    for raw in tokenize(question):
        token = normalize_arabic(raw)
        if token.startswith("و") and token[1:] in _LINK_FRAGMENT_NOISE:
            token = token[1:]
        if token in _LINK_FRAGMENT_NOISE or token in _INTERROGATIVE_TOKENS:
            continue
        residual.append(token)
    return bool(residual) and all(len(token) <= 2 for token in residual)


def _academic_entity_phrase(text: str | None) -> str | None:
    if not text:
        return None
    normalized_text = normalize_arabic(text)
    medicine_context = bool(
        re.search(r"(?:^|\s)(?:ال)?طب(?:\s|$)", normalized_text)
    )
    medicine_only_noise = {
        # لا نزيل هذه الكلمات عالمياً؛ قد تكون مهمة لاسترجاع أسئلة الشهادات.
        # في سؤال طب مُسمّى هي سياق للسؤال وليست جزءاً من اسم البرنامج.
        "استطيع", "تستطيع", "يستطيع", "نستطيع", "التقدم",
        "توجيهي", "التوجيهي", "ثانويه", "الثانويه",
    }
    values = []
    for token in tokenize(text):
        normalized = normalize_arabic(token)
        if normalized.startswith("بال") and len(normalized) > 4:
            normalized = normalized[1:]
        elif normalized.startswith("لل") and len(normalized) > 3:
            normalized = "ال" + normalized[2:]
        elif (
            normalized.startswith("ل")
            and len(normalized) >= 4
            and (
                _academic_context(normalized[1:])
                or (medicine_context and normalized[1:] in {
                    "توجيهي", "التوجيهي", "ثانويه", "الثانويه",
                })
            )
        ):
            normalized = normalized[1:]
        elif normalized.startswith("و") and len(normalized) > 4:
            normalized = normalized[1:]
        if (
            # «طب» حرفان لكنه كيان أكاديمي كامل — إسقاط ما دون 3 أحرف بلا
            # استثناء كان يمنع الطب من أن يصبح كياناً في أي ادعاء إطلاقاً.
            (len(normalized) < 3 and normalized not in {"it", "cs", "ai", "طب"})
            or normalized.isdigit()
            or normalized in _ENTITY_NOISE_TOKENS
            or (medicine_context and normalized in medicine_only_noise)
            or normalized in values
        ):
            continue
        values.append(normalized)
    return " ".join(values[:8]) or None


def _claim_entity(clause: str, question: str, context: str | None) -> str | None:
    aliases = {
        "it": "تكنولوجيا المعلومات",
        "cs": "علم الحاسوب",
        "ai": "الذكاء الاصطناعي",
    }
    for value in (clause, question):
        normalized = normalize_arabic(value or "")
        match = re.search(
            r"(?:^|\s)(?:ل?تخصص|برنامج)\s+(.+?)(?:[؟?،,]|$)",
            normalized,
        )
        if match:
            entity = _academic_entity_phrase(match.group(1))
            if entity:
                return aliases.get(entity.casefold(), entity)
    entity = (
        _academic_entity_phrase(clause)
        or _academic_entity_phrase(question)
        or _academic_entity_phrase(context)
    )
    return aliases.get(entity.casefold(), entity) if entity else None


def _resolve_key_concept(
    clause: str,
    question: str,
    history: list,
) -> tuple[str | None, ConceptResolution | None, bool]:
    """Resolve ``المفتاح`` only when its academic meaning is actually anchored."""
    norm_clause = normalize_arabic(clause)
    match = _KEY_RE.search(norm_clause)
    if not match:
        return None, None, False
    surface = match.group(0)
    norm_full = normalize_arabic(question)
    if any(normalize_arabic(marker) in norm_full for marker in _NON_ADMISSION_KEY_MARKERS):
        return "account_access", ConceptResolution(
            surface_text=surface,
            canonical_concept="account_access_key",
            source="explicit",
            confidence=0.99,
            context_used=clause,
        ), False
    if any(value in norm_clause for value in (
        "مفتاح القبول", "مفتاح قبول", "متفاح القبول", "متفاح قبول",
        # «التنسيق» مفردة قبول لا لبس فيها — «مفتاح التنسيق» عارياً كان
        # يدخل حلقة استيضاح («أي مفتاح تقصد؟») بدل جدول المفاتيح.
        "مفتاح التنسيق", "مفتاح تنسيق",
    )):
        return "admission_cutoff", ConceptResolution(
            surface_text=surface,
            canonical_concept="admission_cutoff",
            source="explicit",
            confidence=1.0,
            context_used=clause,
        ), False
    academic_in_turn = _academic_context(question) or any(
        marker in norm_full for marker in ("قبول", "ثانويه", "توجيهي")
    )
    if academic_in_turn:
        return "admission_cutoff", ConceptResolution(
            surface_text=surface,
            canonical_concept="admission_cutoff",
            source="context",
            confidence=0.94,
            context_used=question,
        ), False
    anchor = _latest_academic_anchor(history)
    if anchor:
        return "admission_cutoff", ConceptResolution(
            surface_text=surface,
            canonical_concept="admission_cutoff",
            source="context",
            confidence=0.9,
            context_used=anchor,
        ), False
    # No safe academic anchor.  A semantic planner may inspect it, but the
    # retrieval layer must not guess a meaning in the meantime.
    return None, None, True


# صفة «رسمي/الرسمية» (بمعنى official) تحتوي حروف «رسم» فكانت مطابقة
# substring تحوّل «الخطة الرسمية» إلى سؤال رسوم — تمييز معنى على مستوى
# الكلمة لا على مستوى أي سؤال بعينه.
# حدود الكلمة بـ\w وحدها: حروف العربية ضمن \w في يونيكود، بينما إقحام نطاق
# ؀-ۿ في الحدود كان يُدخل علامات الترقيم العربية (؟ ، ؛) فيُفشل الحد قبلها.
_OFFICIAL_ADJECTIVE_RE = re.compile(
    r"(?<!\w)(?:و|ف|ب|ل)?(?:ال)?رسمي(?:ه|ا|ات|ين|تين)?(?!\w)"
)
# «امتياز» (منحة الامتياز/طالب امتياز) تحتوي بعد التطبيع «متي» فتطابق علامة
# التاريخ «متى» كنص جزئي، فينقلب سؤال المنح ادعاء تاريخ. تُقنَّع الكلمة قبل
# مسح العلامات — وهي تبقى كياناً سليماً لأن استخراج الكيان يقرأ النص الأصلي.
_EXCELLENCE_WORD_RE = re.compile(
    r"(?<!\w)(?:و|ف|ب|ل)?(?:ال)?امتياز(?:ات)?(?!\w)"
)
# «التخصصات الرئيسية» تعني main، ولا تطلب شخصاً رئيساً. مطابقة الجذر
# «رئيس» كنص جزئي كانت تقلب قيودَ main/track إلى حقل people. تُقنّع الصفة
# عند تصنيف الحقل فقط؛ يبقى النص الأصلي متاحاً لاستخراج program_granularity.
_MAIN_ADJECTIVE_RE = re.compile(
    r"(?<!\w)(?:و|ف|ب|ل)?(?:ال)?رييسي(?:ه|ه|ات|ين|تين)?(?!\w)"
)

# «رسم» متعدّدة المعنى: قد تكون اسماً مالياً مفرداً، وقد تكون الفعل الماضي
# «رَسَمَ». المطابقة النصية وحدها كانت تجعل «من رسم هذه اللوحة؟» سؤال رسوم
# جامعية. نميّز تركيب سؤال الفاعل، ونستخدم مفردات المفعول الفني كقرينة
# عامة، مع إبقاء «رسم التسجيل/الطلب/الساعة» ضمن الحقل المالي.
_DRAWING_VERB_RE = re.compile(
    r"(?:^|\s)(?:من|مين)(?:\s+الذي)?\s+رسم(?:\s|$)"
)
_DRAWING_OBJECT_RE = re.compile(
    r"(?:^|\s)رسم\s+(?:هذه\s+|هذا\s+|ال)?"
    r"(?:لوحه|صوره|جدارية|جداريه|بورتريه|شعار|مخطط|رسمة)(?:\s|$)"
)


# ── نوعُ موردٍ مالي مُكتوب في الكود: الرسم الثابت الفصلي («الثوابت») ──────
# «كم الرسوم الثابتة الفصلية في الجامعة؟» سؤالٌ عن رسمٍ جامعيٍّ واحد موثّق،
# لا عن رسوم برنامج: إخراجُ عبارة المستخدم كياناً («الرسوم الثابته
# الفصليه») كان يجعل عقد الأدلة يشترط العبارة نفسها ويترك السجل الصحيح
# بلا ربط. النوع يبقى قيمةً كودية ثابتة تشاركها طبقة الأدلة.
FIXED_SEMESTER_FEE_RESOURCE = "fixed_semester_fee"

_FIXED_FEE_SURFACE_RE = re.compile(
    r"(?<!\w)(?:ال)?ثوابت(?!\w)"
    r"|(?:ال)?رسوم\s+(?:ال)?ثابت"
    r"|رسم\s+(?:ال)?ثابت"
)
# «بدون الثوابت» استبعادٌ صريح للنوع لا طلبٌ له (ثبت حياً L3-02).
_FIXED_FEE_EXCLUSION_RE = re.compile(
    r"(?:بدون|بلا|عدا|ماعدا|ما عدا|غير)\s+(?:ال)?(?:ثوابت|رسوم\s+(?:ال)?ثابت)"
)

# وصف السائل نفسه طالباً («أنا طالب آداب…», «طالب هندسة مسجل…») سياقُ
# هوية يُربط عبر قاموس الأسماء المنصَّب من المدوّنة نفسها، لا عبر حرفية
# سؤال بعينه ولا عبر بقية الجملة كلها كياناً.
_SELF_DESCRIPTION_CUE_RE = re.compile(
    r"(?<!\w)(?:انا\s+)?(?:طالب(?:ه|ة)?|دارس(?:ه|ة)?|دراس[هة])\s+"
)
_SELF_DESCRIPTION_MAX_SPAN = 4
_SELF_DESCRIPTION_TAIL_TOKENS = 8


def _requests_fixed_semester_fee(clause: str) -> bool:
    """هل البند يطلب الرسم الثابت الفصلي («الثوابت») طلباً لا استبعاداً؟"""
    norm = normalize_arabic(clause)
    if not _FIXED_FEE_SURFACE_RE.search(norm):
        return False
    return not _FIXED_FEE_EXCLUSION_RE.search(norm)


def _self_described_academic_entity(text: str) -> tuple[str | None, str | None]:
    """Bind a student self-description to one corpus name via the vocabulary.

    Returns ``(official_spelling, kind)`` where kind is ``faculty`` or
    ``program`` — only names the installed corpus vocabulary declares can
    bind, so an unknown wording degrades to the previous behaviour instead of
    inventing an entity.
    """
    vocabulary = name_vocabulary.installed()
    if not vocabulary:
        return None, None
    norm = normalize_arabic(text or "")
    match = _SELF_DESCRIPTION_CUE_RE.search(norm)
    while match:
        tokens = tokenize(norm[match.end():])[:_SELF_DESCRIPTION_TAIL_TOKENS]
        found = _resolve_self_description_span(tokens, vocabulary)
        if found:
            return found
        match = _SELF_DESCRIPTION_CUE_RE.search(norm, match.end())
    return None, None


def _recognized_fee_target(candidate: str | None) -> tuple[str | None, str | None]:
    """One corpus-recognized program/faculty name inside a fee target.

    The claim chain's own entity result is the authority on which words name
    the requested fee's owner; here we only check whether the vocabulary can
    pin an official identity inside it. Used so an explicitly named target
    («رسوم الطب البشري») always outranks the asker's self-description.
    """
    vocabulary = name_vocabulary.installed()
    value = str(candidate or "").strip()
    if not value or not vocabulary:
        return None, None
    for kind in ("program", "faculty"):
        official = vocabulary.official_name_in_as(value, kind)
        if official:
            return official, kind
    return None, None


# ذيلُ طلبِ رسمٍ مسمّى: ما يلي «رسوم/سعر/كلفة» مباشرةً هو المرشَّح لكونه
# هدف الرسم (اسم برنامج/كلية). يُفحص عبر قاموس الأسماء لا حرفيات أسئلة،
# ويميّز «كم رسوم هندسة الحاسوب مع الثوابت؟» (مركّب) عن «كم الثوابت
# لطلاب الطب؟» (ثوابتٌ فقط مؤهَّلة بجمعية طلبية).
_NAMED_FEE_TAIL_RE = re.compile(
    r"(?:رسوم|سعر|كلفه|تكلفه)\s+((?:ال)?[ء-ي]+(?:\s+(?:ال)?[ء-ي]+)*)"
)
# إذا كان رأسُ الطلب نفسه هو الرسم الثابت («رسوم الثوابت»، «الرسوم
# الثابتة») فكلُّ اسمٍ لاحق مؤهِّلٌ (جمعية طلبية/نطاق) لا هدفُ رسم
# برنامج — وإلا صار «كم رسوم الثوابت لطلاب الطب؟» سؤالَ رسومِ طب.
_FIXED_FEE_HEAD_TAIL_RE = re.compile(r"^(?:ال)?(?:ثوابت|ثابته)(?:\s|$)")


def _resolved_named_program_fee(clause: str | None) -> tuple[str | None, str | None]:
    """Recognized program/faculty fee target independently named in the clause."""
    vocabulary = name_vocabulary.installed()
    norm = normalize_arabic(clause or "")
    if not vocabulary or not norm:
        return None, None
    best: str | None = None
    for match in _NAMED_FEE_TAIL_RE.finditer(norm):
        value = match.group(1)
        if _FIXED_FEE_HEAD_TAIL_RE.match(value):
            # رأس الطلب هو الثوابت نفسها: الاسم اللاحق مؤهِّل لا هدف.
            continue
        if best is None or len(value) > len(best):
            best = value
    if not best:
        return None, None
    result = _recognized_fee_target(best)
    if result[0]:
        return result
    # جرّ ملتصق بالاسم («للطب البشري»، «لتخصص الهندسة»): تُجرَّب صيغتا
    # الفك بعد فشل الصيغة الحرفية، والقاموس يمنع أي ربط غير موثّق.
    for variant in (
        re.sub(r"(?:^|\s)لل", " ال", best),
        re.sub(r"(?:^|\s)ل", " ", best),
    ):
        variant = variant.strip()
        if variant and variant != best:
            result = _recognized_fee_target(variant)
            if result[0]:
                return result
    return None, None


def _resolve_self_description_span(
    tokens: list[str],
    vocabulary,
) -> tuple[str | None, str | None]:
    """Longest whitelist-resolved span after the cue; ال-restored variants.

    Conversational Arabic drops the definite article («طالب آداب») while the
    records keep it («كلية الآداب»), so each candidate is tried as written and
    once more with the article restored on its head token.
    """
    for width in range(min(_SELF_DESCRIPTION_MAX_SPAN, len(tokens)), 0, -1):
        for start in range(0, len(tokens) - width + 1):
            span_tokens = tokens[start:start + width]
            heads = [span_tokens[0]]
            restored = "ال" + span_tokens[0]
            if restored != span_tokens[0]:
                heads.append(restored)
            for kind in ("program", "faculty"):
                for head in heads:
                    surface = " ".join([head, *span_tokens[1:]])
                    official = vocabulary.official_name_in_as(surface, kind)
                    if official:
                        return official, kind
    return None, None


def _claim_marker_matches(
    *,
    field_name: str,
    marker: str,
    normalized_clause: str,
) -> bool:
    normalized_marker = normalize_arabic(marker)
    if normalized_marker not in normalized_clause:
        return False
    if field_name == "fee" and normalized_marker == "رسم":
        if _DRAWING_VERB_RE.search(normalized_clause):
            return False
        if _DRAWING_OBJECT_RE.search(normalized_clause):
            return False
    return True


def _field_for_clause(clause: str) -> tuple[str, str, str]:
    norm = _OFFICIAL_ADJECTIVE_RE.sub(" ", normalize_arabic(clause))
    norm = _EXCELLENCE_WORD_RE.sub(" ", norm)
    norm = _MAIN_ADJECTIVE_RE.sub(" ", norm)
    # «بدي عدد الكليات، مش عدد البرامج»: الجزء المنفي معيار استبعاد لا طلب —
    # إبقاؤه كان يجعل علامة «برامج» المنفية تبتلع التصنيف قبل «الكليات»
    # المطلوبة فعلاً. يُقنَّع رابط الاستبعاد وما يليه (كلمة أو كلمتان).
    # «بدون» ليست هنا عمداً: «التسجيل بدون رسوم؟» نفيها هو جوهر السؤال.
    norm = re.sub(r"(?:^|\s)(?:مش|وليس|ليس)\s+\S+(?:\s+\S+)?", " ", norm)
    if "معدل" in norm and "استمرار" in norm:
        return "scholarship_retention", "numeric_percentage", "explicit"
    if "نسبه" in norm and any(
        marker in norm for marker in ("منحه", "المنحه", "اعفاء")
    ):
        return "scholarship_rate", "numeric_percentage", "explicit"
    # «هل يقبل الأدبي في الطب؟» أهلية فرع مسمّى لبرنامج، ودليلها جدول
    # مفاتيح القبول والفروع لا سجل «متطلبات» عام. هذا يبقى عاماً لكل
    # الفروع والتخصصات، ولا يتأثر بذيل تنسيق مثل «جاوب نعم أو لا».
    if re.search(
        r"(?:يقبل|تقبل)\w*\s+(?:الفرع\s+)?"
        r"(?:العلمي|علمي|الادبي|ادبي|الشرعي|شرعي|"
        r"الصناعي|صناعي|التجاري|تجاري)(?:\s|$)",
        norm,
    ):
        return "admission_cutoff", "eligibility_or_list", "explicit"
    for field_name, markers, answer_type in _CLAIM_MARKERS:
        if field_name == "procedures" and _has_procedure_action(clause):
            return field_name, answer_type, "explicit"
        if any(
            _claim_marker_matches(
                field_name=field_name,
                marker=marker,
                normalized_clause=norm,
            )
            for marker in markers
        ):
            return field_name, answer_type, "explicit"
    if re.search(r"(?:^|\s)(?:كم|عدد)\s+(?:ال)?كليه(?:\s|$)", norm):
        return "faculties", "faculty_count_or_list", "explicit"
    return "general", "text", "explicit"


# سماتُ كيانٍ واحد يسألها الناس مجتمعةً في جملة واحدة بلا فاصل صريح:
# «عميد شؤون الطلبة واسم بريده الرسمي؟»، «أسماء العمداء مع بريد كل كلية».
# هذه ليست مواضيع متنافسة يُختار أولها، بل وجوهٌ للطلب نفسه — وكان
# _field_for_clause يعيد أولَ حقلٍ يطابق في الجدول فيبتلع «البريد» طلبَ
# «العميد» بلا أثر، فيُجاب نصفُ السؤال أو يُرفض كله (ثبت حياً C008/L002).
_FACET_FIELDS = ("people", "contact", "link")


def _clause_facets(clause: str, primary_field: str) -> list[tuple[str, str]]:
    """الحقول الإضافية التي يطلبها البند نفسه صراحةً، مع نوع جواب كلٍّ منها.

    مقصورة على سمات الكيان (شخص/تواصل/رابط) عمداً: تعميمُها على كل الحقول
    يضاعف الاسترجاع لأسئلة بسيطة تشترك في كلمات عامة، بينما هذه الثلاثة
    وحدها هي التي تُطلب مع غيرها في جملة واحدة بلا أداة عطف فاصلة.
    """
    norm = _OFFICIAL_ADJECTIVE_RE.sub(" ", normalize_arabic(clause))
    norm = _EXCELLENCE_WORD_RE.sub(" ", norm)
    norm = _MAIN_ADJECTIVE_RE.sub(" ", norm)
    facets: list[tuple[str, str]] = []
    for field_name, markers, answer_type in _CLAIM_MARKERS:
        if field_name == primary_field or field_name not in _FACET_FIELDS:
            continue
        if any(
            _claim_marker_matches(
                field_name=field_name,
                marker=marker,
                normalized_clause=norm,
            )
            for marker in markers
        ):
            facets.append((field_name, answer_type))
    return facets


def _claim_query(clause: str, entity: str | None, field_name: str) -> str:
    values = [clause]
    if entity and normalize_arabic(entity) not in normalize_arabic(clause):
        values.append(entity)
    expansion = _query_expansion(field_name, clause)
    query = " — ".join(dict.fromkeys(value for value in values if value))
    if expansion:
        query += f" ({expansion})"
    # This is the query the claim actually retrieves with, so the records' own
    # name has to be in *here*: adding it only to the standalone query left the
    # fee claim searching for «الملتيميديا» in a corpus that only ever writes
    # «الوسائط المتعددة», and the one record holding the answer never became a
    # candidate.
    official = query_rewrite.official_name_addition(query)
    if official:
        query += f" ({official})"
    return query


def _has_live_marker(question: str) -> bool:
    """Match live-state words as tokens, not substrings of words such as انسحاب."""
    norm = normalize_arabic(question)
    question_tokens = set(tokenize(question))
    # «اليوم كنت رايح عالجامعة…» سرد ماضٍ لا سؤالُ حالةٍ آنية: وجود فعل
    # سردي ماضٍ مع «اليوم/الآن» كان يشعل سياسة الحي فيتحول سؤال مفتاح
    # القبول إلى «لا يمكن تأكيد الحالة الحالية». «هل التسجيل مفتوح اليوم؟»
    # بلا فعل ماضٍ فيبقى حياً.
    if question_tokens & {
        "كنت", "رحت", "رايح", "لقيت", "لاقيت", "سمعت", "صار", "صارت",
        "جبت", "فرحت",
    }:
        question_tokens = question_tokens - {"اليوم", "الان", "الآن", "هلق"}
        norm = norm.replace("اليوم", " ").replace("الان", " ").replace("هلق", " ")
    for marker in _LIVE_MARKERS:
        normalized = normalize_arabic(marker)
        if " " in normalized:
            if normalized in norm:
                return True
        elif normalized in question_tokens:
            return True
    return False


_SAME_TURN_REFERENCE_WORDS = frozenset({
    "البديل", "الحل", "الاجراء", "الخطوه", "الطريقه", "المطلوب",
    "منه", "منها", "عنه", "عنها", "له", "لها", "به", "بها",
    "عليه", "عليها", "بدله", "بدلها",
})
_SAME_TURN_REFERENCE_VERB_RE = re.compile(
    r"(?<!\w)(?:استخرج|استخرِج|احصل|أحصل|ارسل|أرسل|اسلم|أسلم|"
    r"اقدم|أقدم|اطبع|أطبع)(?:ه|ها)(?!\w)"
)


def _needs_same_turn_context(clause: str) -> bool:
    """Whether a question clause points to a descriptive clause before it.

    This is deliberately limited to context written in the *same* user turn;
    it never opens stale conversation history. Examples include
    ``فقدت الشهادة؛ هل يقبل كشف بدلاً منها؟`` and
    ``أحتاج إفادة طالب؛ كيف أستخرجها؟``.
    """
    norm = normalize_arabic(clause)
    tokens = set(tokenize(norm))
    return bool(
        tokens.intersection(_SAME_TURN_REFERENCE_WORDS)
        or _SAME_TURN_REFERENCE_VERB_RE.search(norm)
    )


def _has_same_turn_reference(question: str) -> bool:
    clauses = split_request_clauses(question)
    return bool(
        query_rewrite.has_same_turn_reference_anchor(question)
        or (
            len(clauses) > 1
            and any(_needs_same_turn_context(clause) for clause in clauses[1:])
        )
    )


def _build_claims(
    question: str,
    history: list,
    frame: ConversationFrame,
    *,
    retrieval_context: str | None = None,
    admission_program: str | None = None,
    admission_fields: list[str] | None = None,
) -> tuple[list[ClaimRequirement], list[str], list[ConceptResolution]]:
    # تحية اجتماعية خالصة لا تحمل أي ادعاء معرفي — تحويلها لادعاء إجراءات
    # («كيف» الجزئية) كان يجعل البوت يرد على «كيفك» بـ«غير موثق».
    if query_rewrite.is_social_greeting(question):
        return [], [], []
    # وجهة نظر جدلية («لكن هندسة الحاسوب أعم وأشمل...») تُحاوَر عبر
    # تعليمات التوليد لا تُستوضح — بندها «غير المحسوم» كان يولّد
    # «يرجى توضيح السؤال» عن دورٍ ليس سؤالاً أصلاً.
    if query_rewrite.is_opinion_comment(question):
        return [], [], []
    # «مين طوّرك؟» سؤال عن المشروع لا عن الجامعة: لا ادعاء معرفياً له في
    # قاعدة المعرفة، وتحويله ادعاءً كان يجعله يبحث عن «تطوير» في ملفات
    # الجامعة فيُجاب بعمادة الجودة والتطوير أو يُستوضح عبثاً.
    if query_rewrite.is_authorship_question(question):
        return [], [], []
    if (
        query_rewrite.is_bare_pronominal_reference(question)
        and not frame.followup
    ):
        # بلا مرجع مستخدم حديث لا يوجد موضوع صالح للاسترجاع.  نترك الجواب
        # النهائي للـLLM لكنه يتلقى حالة استيضاح بدل أدلة عشوائية.
        return [], [question.strip()], []
    question_tokens = tokenize(question)
    if (
        len(question_tokens) == 1
        and normalize_arabic(question_tokens[0]) in _INTERROGATIVE_TOKENS
    ):
        # أداة سؤال عارية («كيف») بلا متعلق: الجواب بخطوات التسجيل كاملة
        # كان افتراضاً عشوائياً لموضوعٍ لم يُطلب — استيضاح قصير أصدق.
        return [], [question.strip()], []
    clauses = split_request_clauses(question)
    claims: list[ClaimRequirement] = []
    unresolved: list[str] = []
    resolutions: list[ConceptResolution] = []
    context = _latest_academic_anchor(history) if frame.followup else None
    norm_question = normalize_arabic(question)
    externally_live = any(mark in norm_question for mark in (
        "تاشيره", "تصريح الدخول", "دخول غزه",
    ))
    time_state = (
        "live" if _has_live_marker(question) or externally_live else "indexed"
    )
    # The guest path may expand only the strictly bare «معدلي 69%» retrieval
    # query into an admission-options question.  Let that role-aware hint shape
    # the claim too; other rewritten questions keep their literal claim intent.
    retrieval_admission_intent = bool(
        retrieval_context
        and normalize_arabic(retrieval_context) != normalize_arabic(question)
        and query_rewrite.is_bare_admission_rate_statement(question)
        and query_rewrite.has_admission_intent(retrieval_context)
    )
    admission_intent = (
        query_rewrite.has_admission_intent(question)
        or retrieval_admission_intent
    )
    eligibility_comparison = bool(
        frame.rate is not None
        and any(marker in normalize_arabic(question) for marker in (
            "احقق", "يحقق", "يتيح", "يمكنني", "يمكنك", "دخول",
            "ادخل", "التقديم", "يقبلني", "تقبلني", "قبولي",
        ))
    )
    personalized_entity = None
    if (
        retrieval_context
        and normalize_arabic(retrieval_context) != normalize_arabic(question)
        and " — " in retrieval_context
    ):
        candidate = retrieval_context.rsplit(" — ", 1)[-1].strip()
        if _academic_context(candidate):
            personalized_entity = candidate
    scope = {
        "degree_level": frame.degree_level,
        "branch": frame.branch,
        "rate": frame.rate,
        "transfer_scope": frame.transfer_scope,
    }
    if _asks_for_host_university_advantages(question):
        answer_type = (
            "list"
            if any(
                normalize_arabic(marker) in norm_question
                for marker in _ADVANTAGE_MARKERS
            )
            else "explanation"
        )
        canonical_query = (
            "مميزات الجامعة الإسلامية بغزة ونقاط قوتها وأسباب اختيارها: "
            "الاعتراف والاعتماد، التصنيف الجامعي، تنوع البرامج والكليات "
            "والمراكز البحثية، والشراكات الدولية"
        )
        return [ClaimRequirement(
            claim_id="claim_1",
            surface_text=question.strip(),
            canonical_field="general",
            entity=None,
            scope=dict(scope),
            answer_type=answer_type,
            time_state=time_state,
            retrieval_query=canonical_query,
            resolution_source="explicit_advantage_intent",
            confidence=1.0,
        )], [], [ConceptResolution(
            surface_text=question.strip(),
            canonical_concept="advantages",
            source="explicit",
            confidence=1.0,
            context_used=question.strip(),
        )]
    same_turn_context: list[str] = []
    for clause_index, clause in enumerate(clauses):
        norm_clause = normalize_arabic(clause)
        clause_tokens = set(tokenize(clause))
        is_scholarship_retention = (
            "معدل" in norm_clause and "استمرار" in norm_clause
        )
        if len(clauses) > 1 and not is_scholarship_retention and not clause_tokens.intersection(
            _INTERROGATIVE_TOKENS
        ) and (
            "معدل" in norm_clause
            or "فرعي" in norm_clause
            or norm_clause in {"علمي", "ادبي", "شرعي", "صناعي", "تجاري"}
        ):
            # This is a user constraint that scopes the following request,
            # not an additional fact the answer must supply.
            continue
        if norm_clause.startswith(("لا ت", "ولا ت", "ما تخ", "بلاش ت")):
            # تعليمة أسلوبية من المستخدم («لا تخمّن إذا المعلومة مش موجودة»،
            # «لا تعمم») — تبقى قيداً في الاستعلام المستقل، ولا تتحول بنداً
            # معرفياً «غير محسوم» يشعل استيضاحاً فارغاً عن سؤال واضح.
            continue
        key_field, resolution, unresolved_key = _resolve_key_concept(
            clause, question, history if frame.followup else []
        )
        if unresolved_key:
            unresolved.append(clause)
            continue
        if resolution is not None:
            resolutions.append(resolution)
        if key_field == "account_access":
            field_name, answer_type, resolution_source = (
                "account_access", "account_recovery", "explicit"
            )
        elif key_field:
            field_name, answer_type, resolution_source = (
                key_field,
                "admission_threshold" if key_field == "admission_cutoff" else "text",
                resolution.source if resolution else "explicit",
            )
        else:
            field_name, answer_type, resolution_source = _field_for_clause(clause)
        if (
            frame.followup
            and query_rewrite.is_bare_pronominal_reference(question)
        ):
            # الضمير الخالص يطلب نفس *نوع* معلومة آخر سؤال مستخدم واضح.
            # نرث الحقل فقط؛ لا نرث جواب المساعد ولا أي قيمة منه.
            for anchor in reversed(_fresh_user_turns(history)):
                inherited_field, inherited_answer_type, _ = _field_for_clause(
                    anchor
                )
                if inherited_field != "general":
                    field_name = inherited_field
                    answer_type = inherited_answer_type
                    resolution_source = "context"
                    break
        same_turn_reference = bool(
            same_turn_context and _needs_same_turn_context(clause)
        )
        claim_text = (
            "؛ ".join([*same_turn_context, clause])
            if same_turn_reference else clause
        )
        if same_turn_reference and key_field is None:
            contextual_field, contextual_answer_type, _ = _field_for_clause(
                claim_text
            )
            if contextual_field != "general":
                field_name = contextual_field
                answer_type = contextual_answer_type
                resolution_source = "same_turn_context"
        if (
            frame.followup
            and field_name == "requirements"
            and any(mark in norm_clause for mark in (
                "الحد الادني", "والحد الادني", "اقل معدل",
            ))
            and context
            and _academic_context(context)
        ):
            field_name = "admission_cutoff"
            answer_type = "admission_threshold"
            resolution_source = "context"
        declarative_case_fact = norm_clause.startswith((
            "شهادتي ", "دفعت ", "قدمت ", "سجلت ", "ارسلت ", "أرسلت ",
            "انا دفعت ", "أنا دفعت ",
            # وصف عائق يقيّد السؤال التالي، لا طلب مستقل:
            # «لا أستطيع حضور المقابلة؛ ما البديل؟».
            "لا استطيع ", "لا أستطيع ", "لا يمكنني ", "ما بقدر ",
        ))
        descriptive_context = bool(
            len(clauses) > 1
            and clause_index < len(clauses) - 1
            and (
                declarative_case_fact
                or (
                    field_name == "general"
                    and not clause_tokens.intersection(_INTERROGATIVE_TOKENS)
                )
                or (field_name == "general" and norm_clause.startswith((
                    "ما عندي", "انا ", "شهادتي ", "نسيت "
                )))
            )
        )
        if descriptive_context:
            # A semicolon often separates case facts from the actual request:
            # ``شهادتي من السعودية؛ شو أول خطوة؟``.  The fact remains in the
            # standalone retrieval query but is not an unresolved answer part.
            # Keep it for a referential clause later in this *same* turn.
            same_turn_context.append(clause)
            continue
        prior_admission_options_scope = bool(
            frame.followup
            and (frame.rate is not None or frame.branch is not None)
            and query_rewrite.asks_if_prior_admission_options_are_exhaustive(
                question
            )
        )
        if prior_admission_options_scope and field_name == "general":
            # «بس هذول الي بقدر أفوتهم؟» asks whether the eligibility list
            # produced under the inherited rate/branch is exhaustive.
            field_name = "programs"
            answer_type = "program_or_list"
            resolution_source = "context"
        promoted_eligibility = False
        if (
            admission_intent
            and key_field is None
            and (
                field_name in {"faculties", "programs", "general"}
                or (eligibility_comparison and field_name == "requirements")
            )
        ):
            field_name = "admission_cutoff"
            answer_type = "eligibility_or_list"
            resolution_source = "context"
            promoted_eligibility = True
        existence_followup = bool(
            clause_tokens.intersection({"كمان", "ايضا", "أيضا"})
        )
        if (
            field_name == "general"
            and len(clauses) > 1
            and not existence_followup
            and not same_turn_reference
        ):
            # In a multipart request, an unclassified clause must not borrow
            # arbitrary evidence through the permissive ``general`` field.
            # Leave it explicit for the semantic planner or clarification.
            # الاستثناء الوحيد: ذيل سؤال الوجود العامي («في علاج طبيعي
            # كمان؟») — بند معرفي مكتمل يستهدفه الاسترجاع بكيانه، وتحويله
            # «غير محسوم» كان يُسقطه من الادعاءات فيُجاب بإنكار خاطئ.
            unresolved.append(clause)
            continue
        generic_requirement_reference = bool(
            field_name == "requirements"
            and norm_clause in {
                "ما الشرط", "ما الشرط الاساسي", "الشرط الاساسي",
                "وما الشرط", "وما الشرط الاساسي",
            }
        )
        list_selection_reference = bool(
            field_name == "fee"
            and any(mark in normalize_arabic(question) for mark in (
                "اي واحد", "اي وحده", "مين فيهم", "من فيهم",
            ))
        )
        if (
            field_name == "programs"
            and query_rewrite.asks_if_prior_list_is_complete(question)
        ):
            # This asks about the scope of the previous response, not for the
            # university catalogue itself.  Requiring ``programs`` made a
            # correct "those were examples" reply look insufficient because
            # no full programme list was (or should be) retrieved.
            field_name = "list_scope"
            answer_type = "scope"
        # «بدي اقدم طلب مراجعة» — اسم الطلب هو هوية الإجراء: بدونه كانت
        # استعلامات الإجراءات عمياء فتجلب إجراءً مجاوراً (تغيير مكان
        # الدراسة بدل مراجعة المقرر).
        named_request = None
        if field_name == "procedures":
            request_match = re.search(
                r"طلب\s+([\w؀-ۿ]+)", norm_clause
            )
            if request_match and request_match.group(1) not in {
                "الالتحاق", "جديد",
            }:
                named_request = request_match.group(1)
        entity = (
            named_request
            if named_request
            else None
            if field_name in {
                "account_access", "procedures", "institution_type",
                "list_scope", "faculties", "scholarships",
                "scholarship_rate", "scholarship_retention",
            }
            or generic_requirement_reference
            or (same_turn_reference and field_name == "requirements")
            or list_selection_reference
            or prior_admission_options_scope
            or (
                field_name == "admission_cutoff"
                and (
                    query_rewrite.is_bare_admission_rate_statement(question)
                    or prior_admission_options_scope
                    or any(marker in norm_question for marker in (
                        "التخصصات", "البرامج", "الكليات", "شو التخصصات",
                        *_OPEN_LIST_MARKERS,
                    ))
                )
            )
            # ادعاء الأهلية المرقّى من جملة سردية طويلة يُقصر كيانه على
            # كلمات الكليات — القصة كاملة كانت تصير «كياناً» إلزامياً لا
            # يطابقه دليل. البند القصير («هل أحقق شرط التمريض العام؟»)
            # يحتفظ بكيانه الغني عبر المسار المعتاد أدناه.
            else _eligibility_faculty_entity(clause)
            if promoted_eligibility and len(tokenize(clause)) > 9
            else personalized_entity or _claim_entity(
                claim_text, question, context
            )
        )
        # رسوم الثوابت نوعُ رسمٍ موثّق لا كيانُ برنامج، و«طالب آداب» وصفُ
        # هوية السائل لا بقيةُ جملة: كلاهما كان ينتهي كياناً محرفاً
        # («بكلفني الفصل كامل الثوابت») يشترطه عقد الأدلة فيسقط الربط.
        self_described_entity, self_described_kind = (
            (None, None)
            if field_name != "fee"
            else _self_described_academic_entity(question)
        )
        requests_fixed_fee = (
            field_name == "fee"
            and not list_selection_reference
            and _requests_fixed_semester_fee(clause)
        )
        named_compound_target = None
        if field_name == "fee" and not list_selection_reference:
            claim_scope = dict(scope)
            if self_described_entity:
                # الأولوية المطلوبة: هدف الرسوم المسمّى صراحةً («رسوم الطب
                # البشري»، «الساعة في الهندسة») يتفوق دائماً على وصف السائل
                # نفسه («طالب آداب») — الوصف fallback لغياب هدفٍ صالح
                # (شكل L3-01) لا بديلٌ عنه. التعرف على الهدف عبر قاموس
                # الأسماء لا عبر حرفية سؤال.
                explicit_target, explicit_kind = _recognized_fee_target(entity)
                if explicit_target:
                    entity = explicit_target
                    entity_kind_override = explicit_kind
                else:
                    entity = self_described_entity
                    entity_kind_override = self_described_kind
                # «طالب آداب ومسجل 15 ساعة هذا الفصل» يصف طالبَ بكالوريوس
                # حالياً ما لم يسمِّ مرحلة أعلى: حصرُ رسوم الساعة بمرحلته
                # يمنع أن تُستوفى بساعة ماجستير. يبقى التقييد على مستوى
                # الادعاء وحده فلا يتأثر ادعاء الثوابت الجامعي الموحّد.
                if entity_kind_override and not scope.get("degree_level"):
                    claim_scope["degree_level"] = (
                        query_rewrite.detect_degree_level(question)
                        or "bachelor"
                    )
            elif requests_fixed_fee:
                # مركّب صريح («سعر ساعة X مع الثوابت», «رسوم X مع الثوابت»):
                # هدف الرسوم المسمّى يحتفظ بادعائه العادي، ويُضاف ادعاء
                # مستقل للثوابت — لا يُمحو الهدف كي لا يتلاشى سعر الساعة.
                named_compound_target, named_compound_kind = (
                    _resolved_named_program_fee(clause)
                )
                if named_compound_target:
                    entity = named_compound_target
                    entity_kind_override = named_compound_kind
                else:
                    # ثوابتٌ خالصة (ربما مؤهَّلة بجمعية طلبية) بلا طلب رسم
                    # برنامج/ساعة: ادعاء النوع الموحد وحده هو الصحيح.
                    entity = None
                    entity_kind_override = None
            else:
                entity_kind_override = None
        else:
            claim_scope = scope
            entity_kind_override = None
        study_plan_resource = bool(
            field_name == "link"
            and query_rewrite.is_academic_study_plan_request(question)
        )
        plan_program = None
        if study_plan_resource:
            # In a plan request the programme names the requested link; it is
            # not a second ``programs`` claim.  Resolve only through the
            # corpus-backed, study-plan-specific shorthand path so ordinary
            # programme questions keep their existing entity behaviour.
            plan_program = query_rewrite.resolve_study_plan_program(
                question,
                degree_level=frame.degree_level or "bachelor",
            )
            if plan_program:
                entity = plan_program
        # In ``دفعت رسوم طلب الالتحاق؛ هل أستردها؟`` the noun lives in the
        # declarative case clause while the request carries only a pronoun.
        # Preserve that explicit object in the retrieval claim so a nearby
        # service fee cannot be mistaken for the refund policy.
        if (
            field_name == "requirements"
            and "استرد" in norm_clause
            and "رسوم طلب الالتحاق" in normalize_arabic(question)
        ):
            entity = "رسوم طلب الالتحاق"
        if field_name == "admission_cutoff" and entity and not named_request:
            # كيانُ مفتاحٍ كلُّه كلماتُ نية/وصف («الاكاديمي») ليس كليةً —
            # الإبقاء عليه كان يشترط مطابقته الكلية فيصفّر أدلة الجدول.
            if not query_rewrite.strip_admission_intent_tail(entity):
                entity = None
        if (
            frame.context_mode == CONTEXT_AMBIGUOUS
            and query_rewrite.has_reference_tokens(question)
            and field_name in {"fee", "admission_cutoff", "branch", "requirements"}
            and not entity
        ):
            unresolved.append(clause)
            continue
        claims.append(ClaimRequirement(
            claim_id=f"claim_{len(claims) + 1}",
            surface_text=clause,
            canonical_field=field_name,
            entity=entity,
            scope=dict(claim_scope),
            answer_type=answer_type,
            time_state=time_state,
            retrieval_query=_claim_query(claim_text, entity, field_name),
            resolution_source=resolution_source,
            confidence=resolution.confidence if resolution else 1.0,
            resource_type=(
                "study_plan" if study_plan_resource
                else FIXED_SEMESTER_FEE_RESOURCE
                if requests_fixed_fee
                and not (self_described_entity or named_compound_target)
                else None
            ),
            entity_kind=(
                query_rewrite.study_plan_entity_kind(
                    question, program=plan_program,
                )
                if study_plan_resource else entity_kind_override
            ),
        ))
        if requests_fixed_fee and (
            self_described_entity or named_compound_target
        ):
            # طلبٌ واحد يحمل موردَين مستقلَّين: رسم الثوابت الجامعي ورسوم
            # ساعة كلية السائل. ادعاء مخصص لكل مورد يعطي كلًّا منهما حظّ
            # استرجاع محفوظاً بدل أن يزيحه الآخر من نافذة top-k.
            claims.append(ClaimRequirement(
                claim_id=f"claim_{len(claims) + 1}",
                surface_text=clause,
                canonical_field="fee",
                entity=None,
                scope=dict(scope),
                answer_type=answer_type,
                time_state=time_state,
                retrieval_query=_claim_query(
                    f"{clause} الرسوم الثابتة الفصلية", None, "fee",
                ),
                resolution_source="typed_fee_subtype",
                confidence=1.0,
                resource_type=FIXED_SEMESTER_FEE_RESOURCE,
            ))
        # سمات الكيان المطلوبة في البند نفسه (اسم/بريد/رابط) تُصبح ادعاءات
        # مستقلة باستعلاماتها: كل فرع يسترجع لنفسه بدل أن يبتلع أحدُهما الآخر.
        for facet_field, facet_answer_type in _clause_facets(clause, field_name):
            if any(
                existing.canonical_field == facet_field
                and existing.surface_text == clause
                for existing in claims
            ):
                continue
            claims.append(ClaimRequirement(
                claim_id=f"claim_{len(claims) + 1}",
                surface_text=clause,
                canonical_field=facet_field,
                # الشخص يُطلب بمنصبه لا بكيان البريد، والعكس: نترك ربط
                # الكيان لعقد الأدلة كما في مسار الأشخاص/التواصل.
                entity=None if facet_field in {"people", "contact"} else entity,
                scope=dict(scope),
                answer_type=facet_answer_type,
                time_state=time_state,
                retrieval_query=_claim_query(clause, None, facet_field),
                resolution_source="facet",
                confidence=1.0,
            ))
    # One surface clause can request several independent admission facts
    # without repeating an interrogative before each one.  Materialize those
    # facets as typed claims so a failed optional semantic planner cannot erase
    # a fee/cutoff/requirements/link request that code already understands.
    if admission_program and admission_fields:
        explicit_steps = any(
            marker in norm_question
            for marker in (
                "خطوه", "خطوات", "اجراءات", "طريقه التسجيل",
                "كيف اسجل", "كيف اقدم", "شو اعمل",
            )
        )
        if not explicit_steps:
            # «عشان أسجل» scopes the requested admission facts; it is not an
            # additional request for every procedural step.  Keeping that
            # incidental claim mixed application instructions into the exact
            # fee/cutoff bundle.
            claims = [
                claim for claim in claims
                if claim.canonical_field != "procedures"
            ]
            for index, claim in enumerate(claims, start=1):
                claim.claim_id = f"claim_{index}"
        for field_name in admission_fields:
            entity = None if field_name == "link" else admission_program
            existing = next((
                claim for claim in claims
                if claim.canonical_field == field_name
            ), None)
            retrieval_query = _claim_query(
                question.strip(), entity, field_name,
            )
            if existing is not None:
                existing.entity = entity
                existing.scope["degree_level"] = frame.degree_level
                existing.answer_type = _ADMISSION_BUNDLE_ANSWER_TYPES[
                    field_name
                ]
                existing.retrieval_query = retrieval_query
                existing.resolution_source = "corpus_program_admission"
                existing.confidence = 1.0
                continue
            claims.append(ClaimRequirement(
                claim_id=f"claim_{len(claims) + 1}",
                surface_text=question.strip(),
                canonical_field=field_name,
                entity=entity,
                scope=dict(scope),
                answer_type=_ADMISSION_BUNDLE_ANSWER_TYPES[field_name],
                time_state=time_state,
                retrieval_query=retrieval_query,
                resolution_source="corpus_program_admission",
                confidence=1.0,
            ))
    # استشارة اختيار بين بديلين مسمّيين («X أم Y .. أيهم أختار»): بنودها
    # المفردة كانت تبقى «غير محسومة» فيستوضح المخطط عن بديلين مذكورين
    # نصاً. ادعاء عام واحد على السؤال كله يوجّه الاسترجاع للبديلين معاً
    # ويترك الموازنة لتعليمات التوليد النصحية.
    if (
        not claims
        and unresolved
        and query_rewrite.is_comparison_choice(question)
    ):
        claims.append(ClaimRequirement(
            claim_id="claim_1",
            surface_text=question.strip(),
            canonical_field="general",
            entity=None,
            scope=dict(scope),
            answer_type="comparison_advice",
            time_state=time_state,
            retrieval_query=question.strip(),
            resolution_source="explicit",
            confidence=1.0,
        ))
        unresolved = []
    # «مفتاح التنسيق» بلا كلية = جدول كامل لا عتبة واحدة: نوع الادعاء
    # admission_threshold كان يدفع النموذج لانتقاء أبرز صف (الطب) رغم حقن
    # الجدول كاملاً في الأدلة (ثبت حياً T071) — النوع القائمي يوجّه العقد
    # والتوليد إلى السرد الكامل.
    if "تنسيق" in norm_question:
        for claim in claims:
            if claim.canonical_field == "admission_cutoff" and not claim.entity:
                claim.answer_type = "eligibility_or_list"
    return claims, unresolved, resolutions


def build_conversation_frame(question: str, history: list) -> ConversationFrame:
    context_mode = classify_context_mode(question, history)
    contextual_history = (
        history
        if context_mode in {
            CONTEXT_FOLLOWUP, CONTEXT_CORRECTION, CONTEXT_ASSISTANT_REFERENCE
        }
        else []
    )
    expanded = query_rewrite.with_history_context(question, contextual_history)
    positive = query_rewrite.positive_query(expanded)
    constraints = query_rewrite.latest_academic_constraints(
        question, contextual_history
    )
    domains = _domains(positive)
    requested_fields = _requested_fields(positive, domains)
    if "institution_type" in requested_fields:
        # «أهلية» هنا نوع المؤسسة، وليست أهلية الطالب للقبول.
        domains = ["general"]
    reference = _reference(question, contextual_history)
    has_reference = query_rewrite.has_reference_tokens(question)
    same_turn_reference = _has_same_turn_reference(question)
    followup = context_mode in {
        CONTEXT_FOLLOWUP, CONTEXT_CORRECTION, CONTEXT_ASSISTANT_REFERENCE
    }
    ambiguous = bool(
        context_mode == CONTEXT_AMBIGUOUS
        # A referential word inside an otherwise self-contained academic
        # question (e.g. «سعر هندسة الحاسوب وما المفتاح؟») is anchored by the
        # same turn and must not be mistaken for a missing conversation turn.
        or (
            has_reference
            and reference is None
            and not same_turn_reference
            and not _academic_context(positive)
            and not _names_an_institution(positive)
        )
        or (_transfer_scope(expanded) == "unspecified")
    )
    intent = domains[0] if len(domains) == 1 else "compound"
    return ConversationFrame(
        context_mode=context_mode,
        intent=intent,
        active_topic=_active_topic(positive, contextual_history),
        reference=reference,
        degree_level=constraints.get("degree"),
        branch=constraints.get("branch"),
        rate=constraints.get("rate"),
        rate_type=_rate_type(positive, domains),
        transfer_scope=_transfer_scope(positive),
        requested_fields=requested_fields,
        exclusions=query_rewrite.extract_exclusions(question),
        domains=domains,
        ambiguous=ambiguous,
        followup=followup,
    )


def build_query_plan(
    question: str,
    history: list,
    *,
    retrieval_question: str | None = None,
) -> tuple[ConversationFrame, QueryPlan]:
    seed = retrieval_question or question
    planning_question = query_rewrite.effective_conversation_question(
        question,
        seed,
    )
    frame = build_conversation_frame(planning_question, history)
    advantage_request = _asks_for_host_university_advantages(
        planning_question
    )
    admission_program, admission_fields, inferred_new_student = (
        _program_admission_bundle(
            planning_question,
            degree_level=frame.degree_level,
        )
    )
    if admission_program and frame.degree_level is None:
        # The corpus resolver used the product's existing bachelor default.
        # Persist it in typed scope so same-named graduate programmes cannot
        # leak their fee or requirements into the answer.
        frame.degree_level = "bachelor"
    if advantage_request:
        frame.domains = ["general"]
        frame.requested_fields = ["general"]
        frame.intent = "general"
        frame.ambiguous = False
    unanchored_bare_reference = bool(
        frame.context_mode == CONTEXT_AMBIGUOUS
        and query_rewrite.is_bare_pronominal_reference(planning_question)
    )
    contextual_history = (
        history
        if frame.context_mode in {
            CONTEXT_FOLLOWUP, CONTEXT_CORRECTION, CONTEXT_ASSISTANT_REFERENCE
        }
        else []
    )
    standalone_base = query_rewrite.with_history_context(
        seed, contextual_history
    )
    standalone_base = query_rewrite.positive_query(standalone_base)
    standalone = query_rewrite.add_canonical_terms(standalone_base)
    claims, unresolved_clauses, concept_resolutions = _build_claims(
        planning_question,
        contextual_history,
        frame,
        retrieval_context=seed,
        admission_program=admission_program,
        admission_fields=admission_fields,
    )
    validated_reference_program = None
    if (
        query_rewrite.is_study_plan_reference(planning_question)
        and any(claim.canonical_field == "link" for claim in claims)
    ):
        validated_reference_program = _latest_validated_program_anchor(
            contextual_history,
            degree_level=frame.degree_level or "bachelor",
        )
        if validated_reference_program:
            frame.reference = validated_reference_program
            frame.active_topic = validated_reference_program
            standalone_base = f"رابط خطة {validated_reference_program}"
            standalone = query_rewrite.add_canonical_terms(standalone_base)
            for claim in claims:
                if claim.canonical_field != "link":
                    continue
                claim.entity = validated_reference_program
                claim.resource_type = "study_plan"
                claim.entity_kind = "program"
                claim.resolution_source = "validated_active_reference"
                claim.scope["degree_level"] = frame.degree_level or "bachelor"
        else:
            # A possessive plan expression is a reference, never a programme
            # name.  Without a validated user-authored anchor, retrieval must
            # not select an arbitrary programme URL.
            claims = []
            unresolved_clauses = [question.strip()]
    if _is_incomplete_link_fragment(planning_question):
        # Current-turn text has priority over history.  A one/two-character
        # unfinished subject is not enough to replace or confirm the previous
        # resource, so preserve it as genuine ambiguity.
        claims = []
        unresolved_clauses = [question.strip()]
    # غموض «التسجيل» (فصلي أم التحاق طالب جديد؟) يهم الأسئلة الإجرائية
    # وحدها؛ سؤال «متى فتح التسجيل؟» موعدٌ يجيب عنه التقويم أياً كانت
    # المرحلة، وكان تعميم البوابة يمسح ادعاءَي تاريخ صحيحين ويستوضح عبثاً.
    procedural_focus = not claims or any(
        claim.canonical_field in {"procedures", "general"} for claim in claims
    )
    effective_registration_stage = query_rewrite.registration_stage(
        standalone_base
    )
    if inferred_new_student:
        effective_registration_stage = "new_student_application"
    if (
        procedural_focus
        and not advantage_request
        and effective_registration_stage == "ambiguous_registration"
    ):
        claims = []
        unresolved_clauses = [question.strip()]
    # «كم ساعة الهندسة؟» has two common, materially different meanings:
    # credit-hour price and total plan hours.  With neither price nor plan
    # stated, retrieving either number is a guess; ask one short clarification.
    norm_question = normalize_arabic(planning_question)
    bare_hour_question = bool(
        re.fullmatch(r"\s*كم\s+ساع(?:ه|ة)\s+.+?[؟?]?\s*", norm_question)
        and not any(marker in norm_question for marker in (
            "سعر", "رسوم", "تكلف", "خطه", "الخطة", "عدد", "معتمده", "معتمدة",
        ))
    )
    if bare_hour_question:
        claims = []
        unresolved_clauses = [question.strip()]
    # A follow-up claim must search with its user-authored anchor; a
    # personalized student query must retain both the literal wording and the
    # student's major.  The surface clause remains untouched for diagnostics.
    if (
        frame.followup
        or normalize_arabic(seed) != normalize_arabic(question)
    ):
        for claim in claims:
            claim.retrieval_query = _claim_query(
                standalone_base, None, claim.canonical_field
            )
    claim_fields = list(dict.fromkeys(
        claim.canonical_field
        for claim in claims
        if claim.canonical_field not in {"general", "account_access"}
    ))
    if claim_fields:
        frame.requested_fields = claim_fields
    field_domains = {
        "institution_type": "general",
        "fee": "fees",
        "admission_cutoff": "admissions",
        "branch": "admissions",
        "requirements": "admissions",
        "scholarships": "scholarships",
        "scholarship_rate": "scholarships",
        "scholarship_retention": "scholarships",
        "faculties": "faculties",
        "programs": "programs",
        "procedures": "procedures",
        "date": "deadlines",
        "documents": "documents",
        "link": "contacts",
        "contact": "contacts",
        "source": "general",
        "people": "people",
    }
    derived_domains = [
        field_domains[field_name]
        for field_name in claim_fields
        if field_name in field_domains
    ]
    if derived_domains:
        # Claims describe what this turn asks for; inherited history may help
        # identify the entity but may not add old requested fields/domains.
        frame.domains = list(dict.fromkeys(derived_domains)) or ["general"]
    if unresolved_clauses:
        frame.ambiguous = True
    frame.intent = (
        frame.domains[0] if len(frame.domains) == 1 else "compound"
    )

    # Canonical terminology is appended only *after* the surface expression
    # has been resolved.  Thus a password/country key can never accidentally
    # pull admission documents merely because it contains «مفتاح».
    canonical_additions = []
    for claim in claims:
        expansion = _query_expansion(
            claim.canonical_field,
            claim.surface_text,
        )
        if expansion and expansion not in canonical_additions:
            canonical_additions.append(expansion)
    if canonical_additions:
        standalone += " (" + "؛ ".join(canonical_additions) + ")"
    registration_stage = effective_registration_stage
    if registration_stage == "new_student_application":
        registration_anchor = "تقديم طلب الالتحاق للطالب الجديد"
        for claim in claims:
            if (
                claim.canonical_field in {"procedures", "link"}
                and normalize_arabic(registration_anchor)
                not in normalize_arabic(claim.retrieval_query)
            ):
                claim.retrieval_query += f" ({registration_anchor})"
    constraints = []
    # Only inherited constraints are appended.  Constraints stated in the
    # current question are already present and appending them caused a needless
    # second raw search for clear questions.
    if frame.followup:
        if frame.branch:
            constraints.append(f"الفرع: {frame.branch}")
        if frame.rate is not None:
            constraints.append(f"المعدل: {frame.rate:g}%")
        if frame.degree_level:
            constraints.append(f"المرحلة: {frame.degree_level}")
    if constraints:
        standalone += " (" + "، ".join(constraints) + ")"

    inherited_list = frame.followup and any(
        query_rewrite.wants_complete_list(turn)
        for turn in _fresh_user_turns(contextual_history)
    )
    # بند مفاتيح بلا كلية = جدولٌ بطبيعته: إما «مفتاح التنسيق» عارياً، أو
    # سؤالٌ يطلب المفاتيح «لكل كلية». الأول كان يُجاب بصف واحد والثاني
    # بإنكار وجود الجدول أصلاً (ثبت حياً T071 وT093).
    norm_full_question = normalize_arabic(planning_question)
    bare_cutoff_table_claim = (
        "تنسيق" in norm_full_question
        or any(marker in norm_full_question for marker in _OPEN_LIST_MARKERS)
    ) and any(
        claim.canonical_field == "admission_cutoff" and not claim.entity
        for claim in claims
    )
    is_list = (
        query_rewrite.wants_complete_list(planning_question)
        or inherited_list
        or bare_cutoff_table_claim
    )
    is_compound = (
        query_rewrite.is_multi_part_question(planning_question)
        or len(claims) + len(unresolved_clauses) > 1
        or len(frame.requested_fields) > 1
    )
    exact = query_rewrite.requires_direct_evidence(planning_question)
    advanced = frame.ambiguous or frame.followup or is_list or is_compound or exact
    route = "advanced_rag" if advanced else "fast_rag"
    expected = (
        "multipart"
        if is_compound
        else claims[0].answer_type
        if len(claims) == 1
        else _EXPECTED_BY_DOMAIN.get(frame.domains[0], "text")
    )
    needs_semantic_planner = False if unanchored_bare_reference else bool(
        unresolved_clauses
        or frame.ambiguous
        or any(item.source == "semantic" for item in concept_resolutions)
        # A compound question whose clauses were all converted into explicit
        # deterministic claims does not need an LLM merely to repeat that
        # plan.  Missing coverage after retrieval still invokes the bounded
        # planner below, so agentic recovery is preserved where it adds value.
        # الادعاء النصحي المركّب (comparison_advice) مقصودٌ عاماً — دعوة
        # المخطط له كانت تعيد فتح باب «clarify» عن بديلين مسمّيين نصاً.
        or (is_compound and any(
            claim.canonical_field == "general"
            and claim.answer_type != "comparison_advice"
            for claim in claims
        ))
    )
    requires_clarification = bool(unresolved_clauses and not claims)
    live_policy = (
        "dated_caveat"
        if any(claim.time_state == "live" for claim in claims)
        else "indexed"
    )
    plan_entities = {
        "degree_level": frame.degree_level,
        "branch": frame.branch,
        "rate": frame.rate,
        "rate_type": frame.rate_type,
        "transfer_scope": frame.transfer_scope,
        "topic": frame.active_topic,
    }
    if validated_reference_program:
        plan_entities["program"] = validated_reference_program
    # ربطُ وصف السائل نفسه («طالب آداب») عبر قاموس الأسماء يصبح فتحةً
    # مكتوبة في الخطة، فتعمل بها مطابقة الأدلة والفلاتر بنوعها (faculty/
    # program) لا كنصٍّ حر.
    typed_bindings: dict[str, str] = {}
    for claim in claims:
        kind = getattr(claim, "entity_kind", None)
        if claim.entity and kind in {"faculty", "program"}:
            typed_bindings.setdefault(kind, claim.entity)
    for kind, value in typed_bindings.items():
        plan_entities.setdefault(kind, value)
    plan = QueryPlan(
        original_question=question,
        standalone_query=standalone,
        context_mode=frame.context_mode,
        intent=frame.intent,
        domains=frame.domains,
        entities=plan_entities,
        expected_answer_type=expected,
        is_followup=frame.followup,
        is_ambiguous=frame.ambiguous,
        is_compound=is_compound,
        is_list_question=is_list,
        route=route,
        needs_reranking=(advanced and not is_list and not query_rewrite.has_admission_intent(standalone)),
        needs_query_expansion=(frame.ambiguous or exact),
        claims=claims,
        unresolved_clauses=unresolved_clauses,
        concept_resolutions=concept_resolutions,
        needs_semantic_planner=needs_semantic_planner,
        requires_clarification=requires_clarification,
        live_policy=live_policy,
        preferred_collections=(
            ["admissions_and_registration"]
            if admission_program and admission_fields
            else ["university_profile"]
            if advantage_request
            else []
        ),
        # سؤال «كم تخصص في كلية الهندسة؟» يسأل عن المجموعة، وسجلّ القائمة
        # وحده يعرف حجمها: البرامج المفردة تعيد دائماً عدداً ناقصاً لأن
        # الاسترجاع يعيد شريحةً منها (14 سجلاً مفرداً مقابل قائمةٍ تذكر 15).
        # تفضيلٌ ليّن لا مرشِّح: ترتيبٌ فقط، وكل المرشحين يبقون.
        preferred_record_types=(
            ["program_catalog"]
            if query_rewrite.wants_program_roster(planning_question)
            else []
        ),
    )
    return frame, plan


__all__ = [
    "ConversationFrame",
    "ClaimRequirement",
    "ConceptResolution",
    "QueryPlan",
    "build_conversation_frame",
    "build_query_plan",
    "classify_context_mode",
    "split_request_clauses",
    "CONTEXT_INDEPENDENT",
    "CONTEXT_FOLLOWUP",
    "CONTEXT_CORRECTION",
    "CONTEXT_ASSISTANT_REFERENCE",
    "CONTEXT_AMBIGUOUS",
]
