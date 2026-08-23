"""
Retrieval-query rewriting — pure string operations, zero extra LLM calls.

The retrieval layer only ever sees the literal question text, which fails in
two recurring ways:

  1. Self-references: «رئيس قسمي» carries no department name, so the search
     can't rank the student's own department above any other.
  2. Anaphora / follow-ups: «كم رسوم هذا الطلب» carries none of the words of
     the previous turn («تأجيل الفصل»), so the search fetches the wrong topic.

Both are fixed by REWRITING THE RETRIEVAL QUERY ONLY — the question shown to
the LLM (and stored in history) stays exactly what the student typed.
"""

import re
from typing import Optional

from app import config, name_vocabulary
from app.sessions import is_fresh
from app.text_norm import fold_phrase_variants, normalize_arabic, tokenize

# ── 1. self-references → student profile ─────────────────────────────────────
# First-person possessives whose referent lives in the student's profile.
# Matched on NORMALIZED tokens (see text_norm: ة→ه, أ/إ→ا ...).
#
# The BARE definite forms «القسم»/«الكليه» count too: a logged-in student
# saying «رئيس القسم» means HIS department (proven live — Basem's «كيف ممكن
# اتواصل مع رئيس القسم؟» found nothing). A named faculty tokenizes WITHOUT
# the article on the marker («قسم هندسة الحاسوب» → قسم, هندسه, …), so these
# exact tokens never fire when another faculty is spelled out.
_SELF_REF_TOKENS = {
    "قسمي", "تخصصي", "كليتي", "برنامجي", "دراستي", "مساقاتي", "موادي",
    "قسمنا", "كليتنا",
    "القسم", "الكليه",
}


def expand_self_references(question: str, major: Optional[str]) -> str:
    """Append the student's major when the question points at «my …» so the
    hybrid search can rank the right department's chunks. Appending (not
    substituting) keeps the original wording for dense retrieval."""
    if not major:
        return question
    tokens = set(tokenize(question))
    if tokens & _SELF_REF_TOKENS and not set(tokenize(major)) <= tokens:
        return f"{question} — {major}"
    return question


# Topics that are implicitly about the student's OWN faculty even without a
# possessive marker: a CS student asking «كيف انجز التدريب الميداني» means his
# faculty's training, not any faculty's. Substrings of NORMALIZED text.
_IMPLICIT_PERSONAL_TOPICS = ("تدريب", "مشروع التخرج", "الخطه الدراسيه")

# … unless the question explicitly names a faculty/department of its own
# choosing («التدريب الميداني في كلية الطب») — then we must not override it.
_EXPLICIT_FACULTY_MARKERS = ("كليه", "قسم", "تخصص")
_SELF_FACULTY_FORMS = ("كليتي", "قسمي", "تخصصي")


def personalize_implicit_topics(question: str, major: Optional[str]) -> str:
    """Append the student's major when the topic is inherently faculty-bound
    but the question names no faculty, so retrieval prefers HIS faculty's
    chunks (when they exist) over another faculty's."""
    if not major:
        return question
    norm = normalize_arabic(question)
    if not any(topic in norm for topic in _IMPLICIT_PERSONAL_TOPICS):
        return question
    names_a_faculty = any(m in norm for m in _EXPLICIT_FACULTY_MARKERS)
    says_my_faculty = any(s in norm for s in _SELF_FACULTY_FORMS)
    if names_a_faculty and not says_my_faculty:
        return question
    if set(tokenize(major)) <= set(tokenize(question)):
        return question  # major already present (e.g. via expand_self_references)
    return f"{question} — {major}"


def personalize_query(question: str, major: Optional[str]) -> str:
    """Single entry point: possessive self-references + implicit topics."""
    return personalize_implicit_topics(
        expand_self_references(question, major), major
    )


# ── canonical academic terms ─────────────────────────────────────────────────
# Students ask with colloquial VERBS («كيف اجل الفصل؟») while the corpus
# stores formal NOUNS («رسوم طلب تأجيل الدراسة»). BM25 has no Arabic stemming,
# so the verb form never matches lexically and dense retrieval drifts to the
# nearest topic («ثوابت الفصل الدراسي»). Appending the canonical noun anchors
# both retrievers. Verb sets are written in NORMALIZED form (أ→ا, ة→ه).
_CANONICAL_TERMS = {
    "تأجيل الدراسة": {"اجل", "اجلت", "باجل", "ناجل", "ياجل", "تاجل", "اجيل"},
    "انسحاب": {"انسحب", "اسحب", "بنسحب", "ينسحب", "انسحبت"},
    # «أي تخصص يقبلني؟» — سؤال طالب الثانوية عن مفاتيح القبول، لا عن المنح
    "معدلات القبول": {"يقبلني", "تقبلني", "بقبلني", "بتقبلني", "انقبل", "بنقبل", "قبولي"},
    # «ما برامج كلية العلوم؟» كانت تسقط على سجلات الماجستير لأن عناصر
    # التخصصات مصوغة بكلمة «تخصصات» — المرادف يجسر الفجوة المعجمية (ثبت Q257)
    "تخصصات": {"برامج", "البرامج", "برنامج", "البرنامج"},
    # المتابعة «أنا أقصد عمداءهم» كانت تبحث بكلمة صرفية لا تطابق «عميد»
    # الموجودة في السجلات؛ إضافة الاسم المؤسسي تحسن dense وBM25 معاً.
    # نضمّن المفرد أيضاً لأن سجلات الأشخاص تقول «عميد كلية ...»، بينما
    # السؤال الدارج يأتي غالباً بالجمع «عمداءهم». وجود الصيغتين في استعلام
    # الاسترجاع أنقذ الدليل من مرتبة متأخرة من دون مسار إجابة مخصص.
    "عميد كلية عمداء الكليات": {
        "عمداء", "عمداءهم", "العمداء", "عميد", "العميد",
    },
    # «مفتاح التنسيق» هي التسمية الوزارية الدارجة لمعدل القبول — السجلات
    # تقول «الحد الأدنى/معدل القبول» فلا تطابق معجمياً؛ والخطأ الإملائي
    # «متفاح» شائع على الجوال (ثبت حياً في اختبار الضغط 2026-07-24).
    "مفتاح القبول الحد الادنى لمعدل القبول": {
        "التنسيق", "تنسيق", "متفاح", "المتفاح", "مفاتيح", "المفاتيح",
    },
    # الطلبة يسمّونها IT — السجلات تقول «تكنولوجيا المعلومات».
    "تكنولوجيا المعلومات": {"it", "اي تي", "آي تي"},
}

_REGISTRATION_VERBS = frozenset({
    "اسجل", "بسجل", "نسجل", "يسجل", "سجلت", "التسجيل", "تسجيل",
})
_COURSE_REGISTRATION_MARKERS = (
    "مساق", "مساقات", "ماده", "مواد", "جدول", "التسجيل الفصلي",
    "الفصل الحالي", "الفصل الدراسي", "المودل", "مودل", "moodle",
)
_NEW_STUDENT_REGISTRATION_MARKERS = (
    "طالب جديد", "طالبه جديده", "الطلبه الجدد", "طلب الالتحاق",
    "تقديم طلب", "التحاق", "القبول", "توجيهي", "ثانويه",
    "اسجل بالجامعه", "اسجل في الجامعه", "التسجيل بالجامعه",
    "التسجيل في الجامعه",
)

_EXACT_URL_RE = re.compile(r"https?:/{1,2}[^\s<>{}\[\]\"']+", re.IGNORECASE)
_EXACT_EMAIL_RE = re.compile(
    r"[\w.%+-]+@[\w.-]+\.[A-Za-z\u0600-\u06ff]{2,}"
)
_EXACT_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+|00)?\d[\d\s().-]{7,}\d(?!\d)"
)

# التواريخ بأصنافها (ISO وميلادي المختصر) تشبه شكل الهاتف؛ تُحمى مؤقتاً
# كي لا يجتذبها حاجب الهواتف فيُفرغ سجلات التقويم من قيمها
# («الدراسة: إلى ؛» — ثبت حياً L3-05/L3-01 بتاريخ 2026-08-23).
_EXACT_DATE_GUARD_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{4}\b"
    r"|\b\d{4}/\d{1,2}/\d{1,2}\b"
)

_ADMISSION_PROFILE_FIELD_MARKERS = {
    "cutoff": ("معدل", "مفتاح القبول", "الحد الادني", "اقل معدل"),
    "fee": ("رسوم", "سعر", "تكلف"),
    "requirements": ("شروط", "شرط", "متطلبات"),
    "link": ("رابط", "بوابه", "صفحه"),
}
_STUDY_PLAN_RESOURCE_KEYS = frozenset({
    "study_plan_url", "study_plan_link", "plan_url", "plan_link",
})


def _is_admission_profile_registration(query: str) -> bool:
    """Whether ``أسجل`` is scoped by a new-student fact bundle.

    A cutoff/requirements bundle belongs to programme admission, not to
    semester course registration.  The rule resolves only that lifecycle; it
    does not select a programme or provide any of the requested values.
    """
    norm = normalize_arabic(query)
    fields = {
        field_name
        for field_name, markers in _ADMISSION_PROFILE_FIELD_MARKERS.items()
        if any(normalize_arabic(marker) in norm for marker in markers)
    }
    return bool(
        len(fields) >= 2
        and fields.intersection({"cutoff", "requirements"})
    )


def _without_study_plan_resource_lines(chunk: str) -> str:
    """Hide plan URLs from a request whose exact resource is application."""
    kept: list[str] = []
    for raw_line in str(chunk).splitlines():
        line = raw_line.strip()
        normalized = normalize_arabic(line)
        key = ""
        if ":" in line:
            key = (
                line.split(":", 1)[0].strip().lower().replace(" ", "_")
                .rsplit(".", 1)[-1]
            )
        is_plan_resource = bool(
            key in _STUDY_PLAN_RESOURCE_KEYS
            or (
                ("http://" in line.lower() or "https://" in line.lower())
                and "خطه" in normalized
            )
        )
        if not is_plan_resource:
            kept.append(raw_line)
    return "\n".join(kept).strip()


def registration_stage(query: str) -> str | None:
    """Resolve colloquial ``أسجل`` without assuming course registration."""
    norm = normalize_arabic(query)
    tokens = set(tokenize(query))
    has_registration = bool(tokens & _REGISTRATION_VERBS) or any(
        marker in norm for marker in ("اسجل", "بسجل", "التسجيل")
    )
    if not has_registration:
        return None
    if any(
        normalize_arabic(marker) in norm
        for marker in _COURSE_REGISTRATION_MARKERS
    ):
        return "course_registration"
    if any(
        normalize_arabic(marker) in norm
        for marker in _NEW_STUDENT_REGISTRATION_MARKERS
    ):
        return "new_student_application"
    if _is_admission_profile_registration(query):
        return "new_student_application"
    return "ambiguous_registration"


def is_new_student_application_query(query: str) -> bool:
    return registration_stage(query) == "new_student_application"


def prefer_registration_stage_chunks(
    query: str, chunks: list[str]
) -> tuple[list[str], bool]:
    """Narrow evidence to the requested registration stage when safe."""
    stage = registration_stage(query)
    if stage not in {"new_student_application", "course_registration"}:
        return list(chunks), False
    admission_profile = bool(
        stage == "new_student_application"
        and _is_admission_profile_registration(query)
    )
    if stage == "new_student_application":
        asks_payment = any(
            marker in normalize_arabic(query)
            for marker in ("دفع", "المستحقات", "الرسوم", "المبلغ")
        )
        wanted = (
            "طالب جديد", "طلب الالتحاق", "عمليه الالتحاق",
            "الحصول على رقم الطالب", "الحصول على الرقم الجامعي",
            "تعبئه بيانات طلب", "اعتماد الطلب", "بعد القبول",
            "الطلب مجاني", "المبلغ المطلوب",
        )
        rejected = (
            "التسجيل الفصلي", "تسجيل فصلي", "تسجيل المساقات", "تسجيل المواد",
            "سحب جدول", "الدراسه الخاصه", "الدراسة الخاصة", "علي مسئوليته",
            "على مسئوليته", "منصه التعليم",
            "المودل", "moodle", "مساق بديل", "امتحان الشامل",
            "اجسر على الدبلوم",
        )
        if not asks_payment:
            # Payment is a later lifecycle stage.  A broad "how do I apply?"
            # question should not pull amounts and post-acceptance operations
            # into the application instructions merely because the same record
            # also mentions submitting the application.
            rejected += (
                "خطوات دفع المستحقات",
                "تنفيذ المستحقات",
                "شاشة المستحقات",
            )
    else:
        wanted = (
            "التسجيل الفصلي", "تسجيل المساقات", "المساقات المسجله",
            "رقم الفصل", "الجدول الدراسي",
        )
        rejected = (
            "طالب جديد", "طلب الالتحاق", "الحصول على رقم الطالب",
        )
    kept = []
    for chunk in chunks:
        norm_chunk = normalize_arabic(chunk)
        has_wanted = any(
            normalize_arabic(marker) in norm_chunk for marker in wanted
        )
        has_rejected = any(
            normalize_arabic(marker) in norm_chunk for marker in rejected
        )
        if admission_profile:
            # Programme fee/cutoff records are lifecycle-neutral and must stay
            # beside the application record.  Drop only course-only evidence,
            # and remove study-plan URLs: «رابط التسجيل» cannot be fulfilled
            # by a neighbouring plan resource from the same programme row.
            if has_rejected and not has_wanted:
                continue
            projected = _without_study_plan_resource_lines(chunk)
            if projected:
                kept.append(projected)
        elif has_wanted and not has_rejected:
            kept.append(chunk)
    # A single strong stage-specific record is preferable to several records
    # from the wrong lifecycle stage.  The markers above are procedural, not
    # generic registration words, so this remains narrower than keyword-only
    # filtering while supporting small or newly published collections.
    if admission_profile:
        original = list(chunks)
        return (kept, kept != original) if kept else (original, False)
    return (kept, True) if kept else (list(chunks), False)


def project_requested_exact_resources(
    chunks: list[str], requested_fields: list[str] | set[str]
) -> tuple[list[str], int]:
    """Hide exact identifiers that the user did not request.

    This keeps procedural text while preventing a malformed or unrelated URL,
    email address, or phone number from leaking into generation.
    """
    fields = {str(value) for value in requested_fields}
    keep_links = "link" in fields
    keep_contacts = bool(fields & {"contact", "contacts"})
    if keep_links and keep_contacts:
        return list(chunks), 0

    projected: list[str] = []
    removed = 0
    for chunk in chunks:
        lines: list[str] = []
        for raw_line in str(chunk).splitlines():
            line = raw_line
            guards: dict[str, str] = {}

            def _guard_date(match: "re.Match[str]") -> str:
                key = f"\x00d{len(guards)}\x00"
                guards[key] = match.group(0)
                return key

            line = _EXACT_DATE_GUARD_RE.sub(_guard_date, line)
            if not keep_links:
                line, count = _EXACT_URL_RE.subn("", line)
                removed += count
            if not keep_contacts:
                line, count = _EXACT_EMAIL_RE.subn("", line)
                removed += count
                line, count = _EXACT_PHONE_RE.subn("", line)
                removed += count
            for key, token in guards.items():
                line = line.replace(key, token)
            cleaned = re.sub(r"[ \t]{2,}", " ", line).strip()
            if cleaned in {"", "المصدر:", "الرابط:", "البريد:", "الهاتف:"}:
                continue
            lines.append(cleaned)
        value = "\n".join(lines).strip()
        if value:
            projected.append(value)
    return projected, removed


_SELF_DISCLAIMER_RE = re.compile(
    r"(?:هذا\s+)?السجل\s+لا\s+(?:يحدد|يجيب\s+عن)\s+([^.\n؛]+)"
)
_SELF_DISCLAIMER_STOPWORDS = {
    "هذا", "السجل", "يحدد", "يجيب", "عن", "جهة", "خطوات", "اصل",
}


def remove_self_disclaimed_chunks(
    question: str,
    chunks: list[str],
) -> tuple[list[str], int]:
    """Drop evidence that explicitly says it does not answer this topic.

    Neighboring guardrail FAQs are valuable recall candidates, but a record
    can also contain a scoped disclaimer such as «هذا السجل لا يحدد جهة
    معادلة المساقات».  If at least two meaningful terms from that disclaimer
    occur in the current question, keeping the record invites the model to
    replace an exact procedure with the neighboring general policy.
    """
    question_terms = {
        token
        for token in tokenize(normalize_arabic(question))
        if len(token) >= 3 and token not in _SELF_DISCLAIMER_STOPWORDS
    }
    if not question_terms:
        return list(chunks), 0
    kept: list[str] = []
    removed = 0
    for chunk in chunks:
        disclaims_topic = False
        normalized = normalize_arabic(chunk)
        for match in _SELF_DISCLAIMER_RE.finditer(normalized):
            disclaimer_terms = {
                token
                for token in tokenize(match.group(1))
                if len(token) >= 3
                and token not in _SELF_DISCLAIMER_STOPWORDS
            }
            if len(question_terms & disclaimer_terms) >= 2:
                disclaims_topic = True
                break
        if disclaims_topic:
            removed += 1
        else:
            kept.append(chunk)
    return kept, removed


# اتجاه الإجراء جزء من معنى الاستعلام لا من الجواب. «اعمل/أنشئ طلب» لا
# يجوز أن يغذّي التوليد بسجل موضوعه الوحيد «قدمت الطلب بالخطأ وأريد إلغاءه».
# المطابقة عامة لكل أنواع الطلبات، ولا تحتوي أسماء خدمات أو canonical IDs.
_REQUEST_TOKENS = frozenset({"طلب", "الطلب", "طلبات", "الطلبات"})
_REQUEST_CREATION_PREFIXES = (
    "اعمل", "بعمل", "اسوي", "انشئ", "انشاء", "افتح", "اقدم",
    "قدم", "تقديم", "اعبي", "امل", "ارفع",
)
_NORMALIZED_REQUEST_CREATION_PREFIXES = tuple(
    normalize_arabic(prefix) for prefix in _REQUEST_CREATION_PREFIXES
)
_REQUEST_CANCELLATION_MARKERS = (
    "الغي", "الغاء", "الغائه", "الغيه", "احذف", "حذف",
    "اسحب الطلب", "سحب الطلب", "اتراجع عن الطلب",
)
_CANCELLATION_EVIDENCE_MARKERS = (
    "ارغب بالغائه", "ارغب في الغائه", "يمكنك الغاء",
    "بامكانك الغاء", "الغاء الطلب", "لالغائه", "لطلب الغائه",
)
_CREATION_EVIDENCE_MARKERS = (
    "يمكنك تقديم طلب", "تقديم طلب من خلال", "قم بتقديم طلب",
    "انشاء طلب", "اختر طلب", "تعبئه الطلب",
)


def request_action_direction(question: str) -> str | None:
    """Return creation/cancellation for an explicit administrative request."""
    norm = normalize_arabic(question)
    tokens = {
        re.sub(r"^ا{2,}", "ا", token) for token in tokenize(question)
    }
    if not tokens.intersection(_REQUEST_TOKENS):
        return None
    if any(normalize_arabic(marker) in norm for marker in _REQUEST_CANCELLATION_MARKERS):
        return "cancellation"
    if any(
        token.startswith(_NORMALIZED_REQUEST_CREATION_PREFIXES)
        for token in tokens
    ):
        return "creation"
    return None


def filter_request_action_chunks(
    question: str,
    chunks: list[str],
) -> tuple[list[str], int]:
    """Remove evidence whose sole action direction contradicts the request.

    Creation questions drop cancellation-only FAQs. Mixed records that also
    document how to submit/create the request remain available. Cancellation
    questions keep the cancellation evidence unchanged.
    """
    if request_action_direction(question) != "creation":
        return list(chunks), 0
    kept: list[str] = []
    removed = 0
    for chunk in chunks:
        norm = normalize_arabic(chunk)
        cancellation_only = (
            any(normalize_arabic(marker) in norm for marker in _CANCELLATION_EVIDENCE_MARKERS)
            and not any(normalize_arabic(marker) in norm for marker in _CREATION_EVIDENCE_MARKERS)
        )
        if cancellation_only:
            removed += 1
        else:
            kept.append(chunk)
    return kept, removed


# نية القبول قد تأتي بلا فعل «يقبلني»: «التخصصات المتاحة لمعدلي 85» —
# اجتماع (معدل + تخصص/كلية) يكفي دليلاً أن المقصود مفاتيح القبول. فحص احتوائي
# على النص المطبَّع كي تصمد أمام حروف الجر الملتصقة (لمعدلي، بالتخصصات...).
# «جبت ٩٠ بالتوجيهي» عامية «حصلت على معدل ٩٠» — غيابها كان يمنع نية القبول
# في القصص السردية فلا يُحقن جدول المفاتيح.
_GRADE_MARKS = ("معدل", "جبت", "جايب", "جبتي", "حصلت على", "نسبتي")
_MAJOR_MARKS = ("تخصص", "كليه", "كليات", "برنامج", "برامج", "قبول", "خيار")
_BRANCH_MARKS = ("علمي", "ادبي", "شرعي", "صناعي", "تجاري", "فرعي")
# أسماء الكليات كموضوع أكاديمي ذاتي: «وكم للطب؟» بعد نقاش المفاتيح موضوعها
# كلية وإن خلت من كلمة تخصص/كلية (ثبت Q093 — الصيغة الطويلة لا ترث بالقصر)
_FACULTY_MARKS = ("طب", "هندس", "تمريض", "قباله", "علوم", "اداب", "تربيه",
                  "شريعه", "اقتصاد", "تكنولوجيا", "اصول الدين")
_ELIGIBILITY_MARKS = (
    "احقق", "يحقق", "يقبلني", "تقبلني", "يمكنني", "يمكنك",
    "التقديم", "دخول", "قبولي", "الخيارات الممكنه", "الخيارات المتاحه",
    # صيغ الطموح العامية: «هل بقدر اتخصص طب؟» و«بيقدر يفوت هندسة؟» نية
    # أهلية صريحة — غيابها كان يمنع حقن جدول المفاتيح في القصص السردية.
    "اتخصص", "يتخصص", "ادرس", "يدرس", "افوت", "يفوت", "تفوت",
    "بقدر", "بيقدر",
    # أفعال الالتحاق: «اريد ان اقدم ع الجامعة معدلي 44» نية قبول صريحة —
    # غيابها كان يترك الاسترجاع لسجل الفصل من القسم («تدني المعدل») بدل
    # جدول المفاتيح، فيُجاب طالبُ التحاقٍ جديد بسياسة فصلٍ وتحويل.
    "اقدم", "اتقدم", "اسجل", "انتسب", "التحاق",
)


def has_admission_intent(query: str) -> bool:
    """«أي التخصصات تقبلني بمعدلي؟» — مقارنة معدل الثانوية بمفاتيح القبول.
    تحتاج تغطية استرجاع أعرض من المعتاد (كل جدول المفاتيح لا مقطعاً منه)."""
    norm = normalize_arabic(query)
    tokens = set(tokenize(query))
    # «معدل استمرار منحة تخصص الكيمياء» uses معدل + تخصص but asks about
    # scholarship retention, not high-school admission.  Without an explicit
    # admission verb/term, do not inject the full admissions table.
    if (
        any(mark in norm for mark in ("منحه", "منح", "اعفاء"))
        and "استمرار" in norm
        and not any(mark in norm for mark in ("قبول", "يقبل", "تقبل", "ثانويه"))
    ):
        return False
    if tokens & _CANONICAL_TERMS["معدلات القبول"]:
        return True
    grade_admission = (
        any(g in norm for g in _GRADE_MARKS)
        and any(
            m in norm
            for m in _MAJOR_MARKS + _FACULTY_MARKS + _ELIGIBILITY_MARKS
        )
    )
    branch_admission = (
        any(branch in norm for branch in _BRANCH_MARKS)
        and any(mark in norm for mark in _MAJOR_MARKS + ("متاح", "يقبل"))
    )
    # «كم مفتاح التنسيق لتخصص الهندسة؟» — لا «معدل» ولا فعل قبول، لكن
    # (مفتاح/تنسيق + تخصص أو اسم كلية) نية مفاتيح قبول صريحة (ثبت حياً:
    # كانت تُجاب «غير وارد» رغم وجود المفتاح في الجدول).
    cutoff_admission = (
        # الجمع «مفاتيح» ليس نصاً فرعياً من «مفتاح» (ترتيب حروف مختلف)،
        # فكان «أعطني مفاتيح القبول لجميع الكليات» يفلت من نية القبول كلها
        # ويُصنَّف سؤالَ عدد كليات (ثبت حياً).
        any(mark in norm for mark in ("مفتاح", "مفاتيح", "متفاح", "تنسيق"))
        and any(m in norm for m in _MAJOR_MARKS + _FACULTY_MARKS)
    )
    # «مفتاح التنسيق» عارياً بلا كلية = طلب جدول المفاتيح كاملاً — «تنسيق»
    # مفردة قبول لا لبس فيها بخلاف «المفتاح» وحدها التي تبقى غامضة عمداً.
    bare_cutoff_table = "تنسيق" in norm and any(
        mark in norm for mark in ("مفتاح", "مفاتيح", "متفاح")
    )
    return (
        grade_admission or branch_admission or cutoff_admission
        or bare_cutoff_table
    )


def inherits_admission_intent(raw_question: str, base: str, expanded: str) -> bool:
    """هل تستحق نية القبول أن تُورَّث من سياق المحادثة؟ السؤال بنيته الذاتية
    أولاً، وإلا فالوراثة لحالتين مثبتتين حياً: (١) متابعة قصيرة/إحالة
    («وكم للطب؟» بعد نقاش المفاتيح)، (٢) سؤال يحمل موضوعاً أكاديمياً
    (تخصصات/كلية/قبول) وسياقه يحمل المعدل («أنا بسأل عن تخصصات» بعد
    «معدلي 85»). أما «وشو الرسوم؟» بلا موضوع أكاديمي ذاتي فلا تُجرّ له
    جداول المفاتيح عبثاً."""
    if has_admission_intent(base):
        return True
    if expanded == base or not has_admission_intent(expanded):
        return False
    if asks_if_prior_admission_options_are_exhaustive(raw_question):
        return True
    if is_pure_reference(raw_question) or len(tokenize(raw_question)) <= _SHORT_QUESTION_TOKENS:
        return True
    norm_base = normalize_arabic(base)
    return any(m in norm_base for m in _MAJOR_MARKS + _FACULTY_MARKS)


def official_name_addition(query: str) -> str | None:
    """The records' own spelling for a name the question spelled differently.

    A student asks about «الملتيميديا» and the records file the program under
    «الوسائط المتعددة»; the two share no word, so dense retrieval lands
    elsewhere and BM25 has nothing to match at all — the one record holding the
    answer never becomes a candidate.  The table above is hand-written per verb,
    which cannot cover names; this reads the vocabulary the corpus built from
    its own records, so every documented name is covered and no undocumented
    name can be introduced.  The user's own words are kept either way.
    """
    vocabulary = name_vocabulary.installed()
    if not vocabulary:
        return None
    canonical = vocabulary.longest_name_in(query)
    if not canonical:
        return None
    # A faculty is reachable without this: every record inside it carries
    # scope.faculty, so the metadata filter binds it by canonical identity and
    # restating the name in the query only perturbs the dense vector — measured
    # at 11 → 4 chunks for «كلية التجارة», which drops the roster.  A program is
    # reached by its text, so an alias sharing no word with the records' name
    # («الملتيميديا» / «الوسائط المتعددة») leaves it unreachable by dense and
    # lexical search alike.
    if vocabulary.kind_of(canonical) != "program":
        return None
    official = vocabulary.official_name(canonical)
    if not official or normalize_arabic(official) in normalize_arabic(query):
        return None
    return official


def add_canonical_terms(query: str) -> str:
    # الاسترجاع الكثيف يقرأ النص كما هو (لا يمرّ بالتطبيع)، فصيغةُ السائل
    # «الذكاء الصناعي» كانت تبعده عن سجل «هندسة الذكاء الاصطناعي» بينما
    # BM25 والكيانات تلتقيان بعد التطبيع. توحيد الرسم هنا يجعل المسارين
    # الثلاثة يرون التسمية المؤسسية نفسها (ثبت حياً: نفس السؤال بصيغتين،
    # أُجيبت واحدة وأُنكرت الأخرى).
    query = fold_phrase_variants(query)
    tokens = set(tokenize(query))
    additions = [
        noun for noun, verbs in _CANONICAL_TERMS.items()
        if tokens & verbs and not set(tokenize(noun)) <= tokens
    ]
    official = official_name_addition(query)
    if official:
        additions.append(official)
    stage = registration_stage(query)
    if stage == "course_registration":
        additions.append("تسجيل المساقات")
    elif stage == "new_student_application":
        additions.append("تقديم طلب الالتحاق للطالب الجديد")
    norm = normalize_arabic(query)
    if has_admission_intent(query) \
            and "معدلات القبول" not in additions and "معدلات القبول" not in norm:
        additions.append("معدلات القبول")
    if not additions:
        return query
    return f"{query} ({' ، '.join(additions)})"


# ── وعي المرحلة الأكاديمية والاستبعاد ────────────────────────────────────────
# جذر ~10 أخطاء في تقييم الـ90: 65 سجل رسوم دراسات عليا غنية بكلمات
# «برامج/تخصصات» كانت تبتلع استرجاع أسئلة البكالوريوس («ما برامج كلية
# العلوم؟» أجاب بماجستير، ونفى وجود الدكتوراه لسؤال الدرجات).
_PHD_MARKS = ("دكتوراه", "دكتوراة")
_MASTERS_MARKS = ("ماجستير", "ماستر", "دراسات عليا")
_BACHELOR_MARKS = ("بكالوريوس", "توجيهي", "ثانويه")


def detect_degree_level(text: str) -> str | None:
    """المرحلة الأكاديمية المقصودة صراحةً: bachelor/masters/phd — أو None
    (لم تُذكر، أو ذُكرت أكثر من مرحلة كسؤال «الدرجات التي تمنحونها؟» فلا
    يصح ترشيح أي مرحلة عندها)."""
    norm = normalize_arabic(text)
    found = set()
    if any(m in norm for m in _PHD_MARKS):
        found.add("phd")
    if any(m in norm for m in _MASTERS_MARKS):
        found.add("masters")
    if any(m in norm for m in _BACHELOR_MARKS):
        found.add("bachelor")
    return found.pop() if len(found) == 1 else None


_ACADEMIC_STUDY_PLAN_MARKERS = (
    "دراسيه", "برنامج", "تخصص", "مساق", "ماده", "مقرر",
    "بكالوريوس", "ماجستير", "دكتوراه",
)
_STUDY_PLAN_COURSE_MARKERS = ("مساق", "ماده", "مقرر")
_STUDY_PLAN_LINK_MARKERS = (
    "رابط", "وين", "اين", "الاقي", "بلاقي", "اجد",
)
_STUDY_PLAN_SURFACE_RE = re.compile(r"(?<!\w)((?:ال)?خط[ةه])(?!\w)")
_STUDY_PLAN_REFERENCE_RE = re.compile(
    r"(?<!\w)(?:ال)?خط(?:تها|ته|تهم|تهن)(?!\w)"
)
_STUDY_PLAN_SUBJECT_NOISE = frozenset({
    "دراسه", "الدراسه", "دراسيه", "الدراسيه", "برنامج", "البرنامج",
    "تخصص", "التخصص", "رابط", "الرابط", "رسمي", "رسميه", "الرسمي",
    "الرسميه", "مرحله", "المرحله", "بكالوريوس", "البكالوريوس",
    "ماجستير", "الماجستير", "دكتوراه", "الدكتوراه",
})


def _study_plan_subject(text: str) -> str | None:
    """The words after ``خطة`` that may name a programme resource."""
    normalized = normalize_arabic(text)
    match = _STUDY_PLAN_SURFACE_RE.search(normalized)
    if not match:
        return None
    tail = normalized[match.end():]
    tail = re.split(r"\s+في\s+(?:كليه|قسم)(?:\s|$)", tail, maxsplit=1)[0]
    values: list[str] = []
    for token in tokenize(tail):
        value = normalize_arabic(token)
        if value.startswith("لل") and len(value) > 3:
            value = "ال" + value[2:]
        if value in _STUDY_PLAN_SUBJECT_NOISE or value in values:
            continue
        values.append(value)
    return " ".join(values).strip() or None


def resolve_study_plan_program(
    text: str, *, degree_level: str | None = None,
) -> str | None:
    """Resolve the programme behind a plan request without global aliases.

    Full official names keep the existing vocabulary path.  A shortened name
    is considered only for programme plans (not course plans), inside an
    explicit/default degree, and only when the corpus-specific resolver proves
    it is unique or the general parent of one documented programme family.
    """
    normalized = normalize_arabic(text)
    if any(marker in normalized for marker in _STUDY_PLAN_COURSE_MARKERS):
        return None
    vocabulary = name_vocabulary.installed()
    official = vocabulary.official_name_in_as(text, "program")
    if official:
        return official
    subject = _study_plan_subject(text)
    if not subject:
        return None
    resolved = vocabulary.unique_program_fragment_in_scope(
        subject,
        degree=degree_level or detect_degree_level(text) or "bachelor",
    )
    if resolved:
        return resolved
    return vocabulary.unique_program_approximate_in_scope(
        subject,
        degree=degree_level or detect_degree_level(text) or "bachelor",
    )


def is_study_plan_reference(text: str) -> bool:
    """Whether the current turn refers to an already named academic plan."""
    return bool(_STUDY_PLAN_REFERENCE_RE.search(normalize_arabic(text)))


def study_plan_entity_kind(
    text: str, *, program: str | None = None,
) -> str | None:
    """Return the typed owner of an academic-plan resource when known."""
    normalized = normalize_arabic(text)
    if any(marker in normalized for marker in _STUDY_PLAN_COURSE_MARKERS):
        return "course"
    if program or resolve_study_plan_program(text):
        return "program"
    return None


def is_academic_study_plan_request(text: str) -> bool:
    """Whether ``خطة`` names a programme/course academic-plan resource."""
    norm = normalize_arabic(text)
    plan_reference = is_study_plan_reference(text)
    if "خطه" not in norm and not plan_reference:
        return False
    if plan_reference:
        return any(marker in norm for marker in _STUDY_PLAN_LINK_MARKERS)
    if any(marker in norm for marker in _ACADEMIC_STUDY_PLAN_MARKERS):
        return True
    return bool(resolve_study_plan_program(text))


def is_study_plan_query(text: str) -> bool:
    """Compatibility predicate for existing study-plan retrieval behavior."""
    norm = normalize_arabic(text)
    return bool(
        is_academic_study_plan_request(text)
        or (
            "خطه" in norm
            and any(marker in norm for marker in _STUDY_PLAN_LINK_MARKERS)
        )
    )


def canonicalize_study_plan_request(question: str) -> str:
    """Expose the stored study-plan URL intent to planning, not to the user."""
    if not is_academic_study_plan_request(question):
        return question
    if "رابط" in normalize_arabic(question):
        return question
    return _STUDY_PLAN_SURFACE_RE.sub(r"رابط \1", question, count=1)


_BRANCH_ALIASES = (
    ("علمي", "علمي"),
    ("ادبي", "أدبي"),
    ("شرعي", "شرعي"),
    ("صناعي", "صناعي"),
    ("تجاري", "تجاري"),
)
_RATE_NEAR_GRADE_RE = re.compile(
    # «جبت ٩٠ بالتوجيهي» عامية «معدلي ٩٠» — بدونها لا يُستخرج المعدل من
    # القصص السردية فتتعطل مقارنات الأهلية.
    r"(?:معدل(?:ي|ك|ه|ها|هم)?|نسبت(?:ي|ك|ه|ها)?|جبت|جايب|جبتي|حصلت علي)"
    r"[^0-9\u0660-\u0669\u06f0-\u06f9]{0,18}"
    r"([0-9\u0660-\u0669\u06f0-\u06f9]{2,3}(?:[.,][0-9]+)?)"
)
_ARABIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_BARE_GUEST_ADMISSION_RATE_RE = re.compile(
    r"\s*(?:معدلي|نسبتي)\s*(?:هو|هي)?\s*[:=]?\s*"
    r"([0-9]{2,3}(?:[.,][0-9]+)?)"
    r"\s*(?:%|٪|بالمئه)?\s*[؟?!.،]*\s*"
)


def is_bare_admission_rate_statement(question: str) -> bool:
    """A guest supplied only a percentage, with no competing GPA topic.

    This deliberately excludes «معدلي الجامعي», scholarship retention, and
    any longer question. The role-aware caller may safely expose the implied
    programme-options intent to both planning and the LLM while retaining the
    literal user turn in history.
    """
    normalized = normalize_arabic(question).translate(_ARABIC_DIGITS)
    match = _BARE_GUEST_ADMISSION_RATE_RE.fullmatch(normalized)
    if not match:
        return False
    try:
        value = float(match.group(1).replace(",", "."))
    except ValueError:
        return False
    return 0 <= value <= 100


def expand_guest_admission_rate(question: str) -> str:
    """Expand the common implied programme-options question for the RAG turn."""
    if not is_bare_admission_rate_statement(question):
        return question
    base = question.strip().rstrip("؟?!.، ")
    return f"{base} شو التخصصات المتاحة إلي؟"


def effective_conversation_question(
    question: str,
    retrieval_question: str | None,
) -> str:
    """Expose only validated implicit intent to planning and conversation."""
    study_plan_question = canonicalize_study_plan_request(question)
    if study_plan_question != question:
        return study_plan_question
    if retrieval_question and is_bare_admission_rate_statement(question):
        return retrieval_question
    return question


def latest_academic_constraints(question: str, history: list) -> dict:
    """استخرج أحدث فرع/معدل/مرحلة من الحوار، بلا توليد جواب.

    في الحوار اللولبي قد يذكر المستخدم «علمي» ثم يصحح في الدور التالي إلى
    «أدبي» ثم يقول «رتبهم». تمرير السجل كله وحده يترك النموذج يختار القيد
    الأقدم. نقرأ من الحالي إلى الأقدم ونثبت أول قيمة لكل حقل؛ وبذلك الأحدث
    يلغي الأقدم، مع بقاء الاسترجاع والجواب قائمين على البيانات لا resolver.
    """
    result = {"branch": None, "rate": None, "degree": None}
    texts = [question]
    for turn in reversed(history[-5:]):
        if not is_fresh(turn):
            continue
        previous = str(turn.get("user") or "").strip()
        if previous:
            texts.append(previous)

    for text in texts:
        norm = normalize_arabic(text)
        if result["branch"] is None:
            # Exact normalized tokens only: «مواد علمية» describes subjects,
            # not the student's high-school branch.  Substring matching used
            # to treat «علمية» as «علمي» and silently impose a false branch.
            norm_tokens = set(tokenize(text))
            for marker, label in _BRANCH_ALIASES:
                if marker in norm_tokens:
                    result["branch"] = label
                    break
        if result["rate"] is None:
            match = _RATE_NEAR_GRADE_RE.search(norm)
            if match:
                try:
                    value = float(
                        match.group(1).translate(_ARABIC_DIGITS).replace(",", ".")
                    )
                except ValueError:
                    value = -1
                if 0 <= value <= 100:
                    result["rate"] = value
        if result["degree"] is None:
            if "بكالوريوس فقط" in norm:
                result["degree"] = "bachelor"
            elif "ماجستير فقط" in norm or "دراسات عليا فقط" in norm:
                result["degree"] = "masters"
            elif "دكتوراه فقط" in norm or "دكتوراة فقط" in norm:
                result["degree"] = "phd"
            else:
                result["degree"] = detect_degree_level(text)
        if all(value is not None for value in result.values()):
            break
    return result


_PROGRAMS_INTENT = ("تخصص", "برامج", "برنامج", "خيارات اكاديمي", "خيار اكاديمي",
                    "اقسام", "قسم اكاديمي")


def wants_academic_programs(question: str) -> bool:
    """سؤال عن التخصصات/البرامج/الخيارات الأكاديمية — افتراضه البكالوريوس
    ما لم تُذكر مرحلة أعلى صراحةً."""
    norm = normalize_arabic(question)
    return any(m in norm for m in _PROGRAMS_INTENT)


_PERSONALIZED_PROGRAM_TAIL_RE = re.compile(
    r"(?:المتاحه|المناسبه)\s+(?:الي|لي)"
    r"(?:\s+(?:اذا|حسب(?:\s+معدلي)?))?\s*[؟?!.،]*$"
)


def asks_personalized_program_options(question: str) -> bool:
    """A programme-options question whose missing value belongs to the user.

    «الي» is also a dialect spelling of the relative «اللي», so it is accepted
    only at the tail («التخصصات المتاحة الي»), not inside a self-contained
    question such as «التخصصات المتاحة الي في كلية العلوم».
    """
    norm = normalize_arabic(question)
    if not wants_academic_programs(norm):
        return False
    return bool(
        _PERSONALIZED_PROGRAM_TAIL_RE.search(norm)
        or any(mark in norm for mark in ("تناسبني", "بتناسبني"))
    )


def needs_academic_constraint_context(question: str, history: list) -> bool:
    """Inherit only a fresh rate/branch for personalized programme options."""
    if not asks_personalized_program_options(question):
        return False
    constraints = latest_academic_constraints("", history)
    return (
        constraints.get("rate") is not None
        or constraints.get("branch") is not None
    )


# ── شكل الإجابة وتكلفة الاسترجاع ────────────────────────────────────────────
# هذه ليست Resolvers لإجابات بعينها؛ هي إشارات عامة لشكل السؤال. القوائم
# الشاملة تحتاج سياقاً أوسع، بينما الـreranker pointwise قد يرفع أفضل عنصر
# ويُسقط بقية العناصر (ثبت في إعادة اختبار Q018/Q020).
_COMPLETE_LIST_PHRASES = (
    "ما هي التخصصات المتاحه",
    "ما التخصصات المتاحه",
    "شو التخصصات المتاحه",
    "جميع التخصصات",
    "كل التخصصات",
    "القائمه الكامله",
    "قائمه كامله",
    "اعمل لي قائمتين",
    "رتبهم",
    "رتبها",
    "اذكرهم",
    "اذكرها",
    "عددهم",
    "عدديهم",
    "اسماء الكليات",
    "اسماء البرامج",
)
_COMPLETE_LIST_TOKENS = {"جميع", "كافه", "كافة", "كامل", "كامله", "كاملة"}
_FACULTY_CATALOG_EXCLUSIONS = (
    "عميد", "عمداء", "رئيس", "رؤساء", "برنامج", "برامج", "تخصص",
    "تخصصات", "مسار", "مسارات", "قسم", "اقسام", "أقسام", "رسوم",
    "سعر", "قبول", "معدل", "منح", "منحة",
)


def is_faculty_catalog_query(question: str) -> bool:
    norm = normalize_arabic(question)
    if "كليات" not in norm:
        return False
    return not any(
        normalize_arabic(marker) in norm
        for marker in _FACULTY_CATALOG_EXCLUSIONS
    )


def wants_faculty_catalog(question: str) -> bool:
    tokens = set(tokenize(question))
    return is_faculty_catalog_query(question) and not tokens.intersection(
        {"كم", "عدد", "العدد"}
    )


# الفئات المعدودة التي يسأل عنها السائل كمجموعة: «كم تخصص»، «ما الأقسام».
# اسم الفئة وحده لا يعني طلب قائمة؛ يلزمه عاملٌ يحكمه (انظر أدناه).
_SET_CATEGORY_NOUNS = frozenset({
    "تخصص", "تخصصات", "برنامج", "برامج", "قسم", "اقسام", "كليه", "كليات",
    "مساق", "مساقات", "مسار", "مسارات", "شعبه", "شعب", "خيار", "خيارات",
    "درجه", "درجات", "دبلوم", "دبلومات",
})
# العوامل التي تحوّل اسم الفئة إلى طلب مجموعة كاملة: عدٌّ، أو استيعاب،
# أو أمرٌ بالسرد، أو استفهامٌ عن الهوية.
_SET_OPERATORS = frozenset({
    "كم", "قديش", "كام", "عدد", "احص",
    "كل", "جميع", "كافه", "سائر", "مختلف", "شتي",
    "اذكر", "اذكري", "اسرد", "اسردي", "اعطني", "اعطيني", "عددي", "عدديهم",
    "ما", "شو", "ايش", "وش", "وشو", "ماهي", "مالتخصصات",
})
# ما يجوز أن يفصل العامل عن اسم الفئة من دون أن يغيّر ما يحكمه العامل.
_SET_CONNECTORS = frozenset({
    "لي", "لنا", "لك", "هي", "هو", "هيا", "عدد", "اسماء", "اسامي",
    "قائمه", "لائحه", "من", "في", "بكل", "كل", "جميع", "كافه",
})


def _governs_set_category(question: str) -> bool:
    """هل يحكم عاملُ تعدادٍ اسمَ فئةٍ معدودة؟

    الجدولان أعلاه كانا قائمة عبارات جاهزة، فكان «كم تخصص في كلية الهندسة؟»
    سؤالاً عن قيمة واحدة فيُجاب من البرامج التي صادفها الاسترجاع لا من سجل
    القائمة نفسه.  القاعدة هنا تركيبية: العامل يجب أن يحكم اسم الفئة فعلاً —
    تمييزُ العدد في «كم تخصص»، والمضافُ إليه في «جميع البرامج» — فيبقى «كم
    رسوم الساعة في كلية الهندسة؟» سؤالاً عن قيمة واحدة لأن العامل يحكم
    «رسوم» لا «تخصص».
    """
    tokens = [_strip_article(token) for token in tokenize(question)]
    for index, token in enumerate(tokens):
        if token not in _SET_OPERATORS:
            continue
        for offset in (1, 2, 3):
            if index + offset >= len(tokens):
                break
            candidate = tokens[index + offset]
            if candidate in _SET_CATEGORY_NOUNS:
                return True
            if candidate not in _SET_CONNECTORS:
                break
    return False


def _strip_article(token: str) -> str:
    normalized = normalize_arabic(token)
    if normalized.startswith("ال") and len(normalized) > 4:
        return normalized[2:]
    return normalized


def wants_complete_list(question: str) -> bool:
    """هل طلب السائل تغطية/قائمة كاملة لا مجرد مثال؟"""
    norm = normalize_arabic(question)
    tokens = set(tokenize(question))
    normalized_tokens = {normalize_arabic(token) for token in _COMPLETE_LIST_TOKENS}
    return (
        wants_faculty_catalog(question)
        or _governs_set_category(question)
        or bool(tokens & normalized_tokens)
        or any(
            normalize_arabic(phrase) in norm for phrase in _COMPLETE_LIST_PHRASES
        )
    )


def wants_program_roster(question: str) -> bool:
    """طلبُ مجموعةِ برامجَ كاملة، لا خاصيةٍ في برنامجٍ واحد.

    سجلّ القائمة (``program_catalog``) هو وحده ما يعرف حجم المجموعة؛ سجلات
    البرامج المفردة تُجيب دائماً بعددٍ ناقص لأن الاسترجاع يعيد شريحةً منها.
    """
    return wants_academic_programs(question) and (
        _governs_set_category(question) or wants_complete_list(question)
    )


def add_coverage_terms(query: str) -> str:
    """مرساة بحث عامة لطلبات القوائم، من دون اسم ملف أو إجابة مبرمجة."""
    norm = normalize_arabic(query)
    if "القائمه الكامله" in norm:
        return query
    if is_faculty_catalog_query(query):
        return f"{query} (القائمة الكاملة لأسماء كليات الجامعة وعددها)"
    if wants_academic_programs(query) or "كليه" in norm or "كليات" in norm:
        return f"{query} (القائمة الكاملة للتخصصات مرتبة حسب الكلية)"
    return f"{query} (القائمة الكاملة لجميع العناصر)"


def is_multi_part_question(question: str) -> bool:
    """طلب مركّب يحتاج الإجابة عن أجزاء مستقلة بعناوين منفصلة."""
    norm = normalize_arabic(question)
    if "وافصل" in norm or "كل جزء" in norm or "قائمتين" in norm:
        return True
    # الفاصلة المنقوطة غالباً تفصل نيتين، بخلاف الفاصلة العربية التي تكثر
    # داخل السؤال البسيط والقوائم الاسمية.
    if "؛" in question and len(tokenize(question)) >= 8:
        return True
    interrogatives = (
        "ما ", "ماذا", "كيف", "هل ", "مين", "متى", "وين", "اين",
        "أين", "كم ", "شو ",
    )
    return sum(norm.count(normalize_arabic(mark)) for mark in interrogatives) >= 2


_RERANK_EXACT_MARKS = (
    "رابط", "صفحه", "بوابه", "بريد", "ايميل", "رقم", "مصدر", "فقرة",
)
_RERANK_REPAIR_MARKS = (
    "اقصد", "قصدي", "مش ", "ليس ", "بدل", "نفسه", "نفسها",
)


def should_use_reranker(
    raw_question: str,
    search_question: str,
    *,
    admission_intent: bool = False,
) -> bool:
    """بوابة رخيصة للـreranker.

    لا يُستخدم للقوائم الشاملة أو جداول القبول لأنها تحتاج تغطية لا اختيار
    أفضل مقطع واحد. يُستخدم للمتابعات/التصحيحات والبحث عن مورد دقيق فقط.
    """
    if admission_intent or wants_complete_list(raw_question) \
            or is_multi_part_question(raw_question):
        return False
    norm = normalize_arabic(raw_question)
    context_expanded = normalize_arabic(search_question) != norm
    exact_lookup = any(mark in norm for mark in _RERANK_EXACT_MARKS)
    repair = any(mark in norm for mark in _RERANK_REPAIR_MARKS)
    return context_expanded or exact_lookup or repair


_DIRECT_EVIDENCE_MARKS = (
    "رابط", "صفحه", "بوابه", "بريد", "ايميل", "رقم هاتف", "مصدر",
    "مرجع", "وصف المساق", "وصف المساقات", "وين الاقي", "اين اجد",
)


def requires_direct_evidence(question: str) -> bool:
    """طلب مورد/مكان/حقل دقيق لا يجوز إكماله من معلومة مجاورة.

    هذه إشارة لصياغة البرومت فقط وليست resolver: لا تُنتج جواباً ولا تعرف
    أسماء ملفات أو روابط. فائدتها منع تحويل «رابط دليل الخطوات» إلى «رابط
    نموذج الطلب»، أو استنتاج وجود وصف المساق من مجرد وجود كتب على Moodle.
    """
    norm = normalize_arabic(question)
    return any(normalize_arabic(mark) in norm for mark in _DIRECT_EVIDENCE_MARKS)


_OVERLAP_STOPWORDS = {
    "ما", "ماذا", "هل", "من", "في", "على", "عن", "الى", "إلى", "شو",
    "كيف", "كم", "هذا", "هذه", "انا", "أنا", "بدي", "ممكن", "لو", "ولا",
    "مش", "ليس", "نفس", "بس", "فقط",
}


def candidates_support_query(query: str, chunks: list[str]) -> bool:
    """حارس recall قبل دفع كلفة الـreranker.

    الـreranker لا يستطيع استحضار وثيقة غير موجودة في مرشحي المرحلة الأولى.
    نطلب تطابق جذرين دلاليين على الأقل في أحد المرشحين؛ وإلا نبقي RRF ونوفر
    النداء البطيء. نزيل «الـ» ولواحق الجمع الشائعة وحروف المد ثم نقارن
    بهيكل خفيف؛ فهذا يجمع صيغاً مثل «عمداء/عميد» و«كليات/كلية» دون نموذج
    صرفي إضافي.
    """
    query_tokens = {
        token for token in tokenize(query)
        if len(token) >= 4 and token not in _OVERLAP_STOPWORDS
    }
    if not query_tokens or not chunks:
        return False
    def _stem(token: str) -> str:
        bare = token[2:] if token.startswith("ال") and len(token) > 5 else token
        for suffix in ("يات", "اتهم", "ات", "ون", "ين", "هم", "ها", "ه"):
            if bare.endswith(suffix) and len(bare) - len(suffix) >= 3:
                bare = bare[:-len(suffix)]
                break
        skeleton = "".join(char for char in bare if char not in "اوي")
        return (skeleton or bare)[:3]

    query_stems = {_stem(token) for token in query_tokens}
    for chunk in chunks:
        chunk_stems = {
            _stem(token) for token in tokenize(chunk)
            if len(token) >= 4 and token not in _OVERLAP_STOPWORDS
        }
        if len(query_stems & chunk_stems) >= 2:
            return True
    return False


def prefer_exact_role_chunks(query: str, chunks: list[str]) -> tuple[list[str], bool]:
    """قدّم سجلات الدور المؤسسي المطابق حرفياً عندما تكون وفيرة.

    دليل الأشخاص يحوي «عميد كلية»، «نائب عميد»، و«عميد شؤون/مركز» في الملف
    نفسه. إذا كان الاستعلام يطلب عمداء الكليات ووجدنا عدة سجلات حرفية
    `degree_or_request: عميد كلية ...` نستخدمها وحدها؛ فهذا ترشيح حقلي عام
    لا يولّد أسماء ولا يجيب السؤال، ويمنع الضجيج الإداري من إزاحة الكليات.
    """
    norm = normalize_arabic(query)
    if "عميد كليه" not in norm and not (
        "عمداء" in norm and ("كليه" in norm or "كليات" in norm)
    ):
        return list(chunks), False
    exact = []
    for chunk in chunks:
        normalized_chunk = normalize_arabic(chunk)
        if "degree_or_request: عميد كليه" not in normalized_chunk:
            continue
        if "degree_or_request: نايب عميد" in normalized_chunk:
            continue
        exact.append(chunk)
    if len(exact) < 3:
        return list(chunks), False
    return exact, True


def file_degree_level(file_name: str) -> str | None:
    """مرحلة ملف المعرفة من اسمه (ترويسة [ملف: X] في كل مقطع) — None للعام."""
    norm = normalize_arabic(file_name)
    if any(m in norm for m in _PHD_MARKS):
        return "phd"
    if any(m in norm for m in _MASTERS_MARKS):
        return "masters"
    if "بكالوريوس" in norm:
        return "bachelor"
    return None


# «مش منح»، «بدون رسوم»، «لا تحكيلي عن تأجيل» — السائل استبعد موضوعاً صراحةً
# لكن البحث الدلالي كان يلتقطه لأنه الأبرز لفظياً (ثبت في Q097 وQ340).
# Topic exclusions are deliberately lexicon-bound.  Generic negation such as
# «بلا مصدر»، «بدون ما تضمن»، or «مش رقم محفوظ» describes HOW the user wants
# the answer; it must not silently ban the following word from retrieval or
# from the final answer.  Only explicit discourse exclusions of known topics
# are removed from the retrieval query.
_EXCLUSION_TOPICS = (
    "الصفحة الرئيسية",
    "الهندسة",
    "المنح",
    "ماجستير",
    "دكتوراه",
    "تأجيل",
    "رسوم",
    "منح",
)
_EXCLUSION_TOPIC_PATTERN = "|".join(
    re.escape(normalize_arabic(topic))
    for topic in sorted(_EXCLUSION_TOPICS, key=len, reverse=True)
)
_EXCLUSION_RE = re.compile(
    rf"(?:\bمش\s+عن\b|\bمو\s+عن\b|\bليس\s+عن\b|"
    rf"\bمش\b|\bمو\b|\bما\s+بدي\b|لا\s+تحكيلي\s+عن|"
    rf"لا\s+تعطيني|خلينا\s+من)\s+({_EXCLUSION_TOPIC_PATTERN})"
    rf"(?=$|[\s،,؛;.!؟:()])"
)
# مواضيع معروفة → آثارها في أسماء الملفات (بعضها بالإنجليزية)
_EXCLUSION_TOPIC_FILES = {
    "منح": ("منح", "scholarship"),
    "المنح": ("منح", "scholarship"),
    "ماجستير": ("ماجستير",),
    "دكتوراه": ("دكتوراه",),
    "تأجيل": ("تأجيل",),
    "الهندسه": ("هندسه",),
    "الهندسة": ("هندسه",),
}


def extract_exclusions(question: str) -> list[str]:
    """Return only explicit, known topic exclusions.

    This intentionally does not interpret «بدون/بلا + word» as a topic ban;
    those forms commonly express an answer constraint rather than a subject
    switch (for example «لا تذكر مبلغاً بلا مصدر»).
    """
    norm = normalize_arabic(question)
    tokens = [m.group(1).strip("؛،,.!؟:()\"'») ") for m in _EXCLUSION_RE.finditer(norm)]
    return list(dict.fromkeys(t for t in tokens if t))


def exclusion_file_markers(excluded: list[str]) -> set[str]:
    """آثار المواضيع المستبعدة في أسماء الملفات (للترشيح الرخيص)."""
    markers: set[str] = set()
    for token in excluded:
        markers.update(_EXCLUSION_TOPIC_FILES.get(token, ()))
        if len(token) >= 4:  # الاسم نفسه قد يطابق اسم ملف مباشرة
            markers.add(token)
    return markers


def positive_query(question: str) -> str:
    """Return the positive retrieval intent with explicit exclusions removed.

    The original user message is never changed for the LLM or history.  This
    helper is retrieval-only: phrases such as «خلينا من الهندسة» otherwise
    contain a strong lexical/dense signal that can dominate the actual request
    («شو منح المتفوقين؟»).  Exclusions are retained separately in QueryPlan and
    applied as filters/instructions, while the search query keeps only what the
    user positively asked for.
    """
    if not question:
        return question
    normalized = normalize_arabic(question)
    # Do not treat repair phrases («مش قصدي ...») as a bare excluded topic; the
    # conversation frame handles them as corrections using the latest user turn.
    cleaned = _EXCLUSION_RE.sub(" ", normalized)
    cleaned = re.sub(r"^[\s،,؛;:.-]+|[\s،,؛;:.-]+$", "", cleaned)
    cleaned = re.sub(r"[\s،,؛;:.-]{2,}", " ", cleaned).strip()
    return cleaned or normalized


# ── 2. anaphora / follow-ups → previous turn ─────────────────────────────────
# Standalone tokens that signal the question leans on the previous turn.
_ANAPHORA_TOKENS = {
    "هذا", "هذه", "ذلك", "تلك", "هاي", "هيك",          # demonstratives
    "نفس", "المذكور", "السابق", "سابقا",                # same/aforementioned
    "اقصد", "قصدي", "قصدت", "يعني",                     # "I mean …" repairs
    "كمان", "ايضا", "برضه", "برضو",                     # "also …" continuations
    "اذكرهم", "اذكرها", "اذكرهما", "ذكرتهم", "ذكرتها", "ذكرته",
    "عددهم", "عدديهم",   # «اذكرهم/عدّدهم» — enumerate-them
    "رتبهم", "رتبها", "سمهم", "سميهم", "وضحهم", "اشرحهم",
    "الثانيه", "والثانيه", "الثالثه", "والثالثه",
    "واحد", "واحده", "فيهم", "منهم",
    "القايمه",                                            # «تتغير القائمة؟»
    "الرقم", "رقمه", "رقمها", "مكانه", "مكانها",
    "شروطه", "شروطها", "رسومه", "رسومها", "رابطه", "رابطها",
    # التطبيع يحوّل «هؤلاء» إلى «هولاء»؛ والصيغتان الدارجتان في غزة
    # «هذول/هدول» إحالة صريحة إلى قائمة الدور السابق.
    "الطلبات", "هؤلاء", "هولاء", "هذول", "هدول",
}

# حروف الجر/العطف تُلصق باسم الإشارة في العربية: «بهذه الكلية»،
# «لهذا التخصص»، «وهذه الخطة». tokenizer يعيدها كلمة واحدة، لذلك لا تكفي
# مطابقة «هذا/هذه» المجردة لاكتشاف اعتمادها على الدور السابق.
_PREFIXED_DEMONSTRATIVES = frozenset({
    "بهذا", "بهذه", "لهذا", "لهذه", "وهذا", "وهذه",
    "فهذا", "فهذه", "كهذا", "كهذه",
})

# Arabic frequently attaches the referential pronoun to a noun or verb
# (``صفحته``, ``قبوله``, ``برامجها``) instead of emitting a standalone
# demonstrative.  Enumerating every possible head word is brittle, while
# normalizing first loses the distinction between an original ``ة`` and the
# possessive ``ه``.  Inspect the original script and recognize the productive
# clitic shape conservatively: an explicit preposition+pronoun, or a long
# non-definite word with an attached third-person suffix.
_ATTACHED_REFERENCE_CLITICS = frozenset({
    "له", "لها", "لهم", "لهن", "لهما",
    "فيه", "فيها", "فيهم", "فيهن", "فيهما",
    "منه", "منها", "منهم", "منهن", "منهما",
    "عنه", "عنها", "عنهم", "عنهن", "عنهما",
    "به", "بها", "بهم", "بهن", "بهما",
    "عليه", "عليها", "عليهم", "عليهن", "عليهما",
})
_ATTACHED_REFERENCE_SUFFIXES = ("هما", "هم", "هن", "ها", "ه")
_RAW_ARABIC_WORD_RE = re.compile(r"[\u0600-\u06ff]+")
_ELLIPTICAL_SUBJECT_VERBS = frozenset({
    "تضم", "بتضم", "تشمل", "بتشمل", "تحتوي", "بتحتوي",
    "يضم", "بيضم", "يشمل", "بيشمل",
})


def has_attached_pronominal_reference(question: str) -> bool:
    """Detect productive Arabic third-person clitics without topic lists.

    Definite words are excluded from the generic suffix rule so ordinary
    nouns such as ``الفقه`` are not mistaken for possessive references.  An
    original taa marbuta also cannot trigger it (``الجامعة`` ends in ``ة``),
    which is why this check intentionally runs on the raw script.
    """
    raw_words = [
        value.strip("؟،؛")
        for value in _RAW_ARABIC_WORD_RE.findall(str(question or ""))
        if value.strip("؟،؛")
    ]
    for raw_word in raw_words:
        word = normalize_arabic(raw_word)
        if word in _ATTACHED_REFERENCE_CLITICS:
            return True
    if not raw_words:
        return False
    raw_word = raw_words[-1]
    word = normalize_arabic(raw_word)
    if word in _ELLIPTICAL_SUBJECT_VERBS and len(raw_words) <= 6:
        return True
    # Limit the productive suffix rule to the final lexical word.  This
    # avoids treating a self-contained phrase such as «البرامج التي تضمها
    # الجامعة» as a cross-turn reference merely because it contains an object
    # clitic in the middle.
    if len(raw_word) >= 5 and not raw_word.startswith("ال"):
        for suffix in _ATTACHED_REFERENCE_SUFFIXES:
            if raw_word.endswith(suffix) and len(raw_word) - len(suffix) >= 3:
                return True
    # كانت القاعدة أعلاه تُقيّد الكلمة الأخيرة وحدها، فتفوت ضمائرُ متصلةٍ
    # في وسط السؤال («وإيمتى امتحاناتها النهائية؟» آخر كلمة مُعرّفة
    # بالـال). التوسعة: أي كلمة غير معرّفة تحمل لصيقةً منتجية، بشرط ألا
    # تكون قاعدتها مذكورة توكناً مستقلاً قبلها في نفس الرسالة — فحينئذ
    # المرجع محليّ (نفس الدور) لا عابرٌ للأدوار.
    normalized_seen = []
    # جملة موصولة («البرامج اللي تضمها الجامعة») سياقٌ أكاديمي مكتمل
    # ذاتياً ولو حملت لصيقة وسطية — لا تعابُر الأدوار.
    if not any(tok in _RELATIVE_CLAUSE_TOKENS for tok in raw_words):
        for position, candidate in enumerate(raw_words[:-1]):
            word = normalize_arabic(candidate)
            if word in _ATTACHED_REFERENCE_CLITICS:
                return True
            if len(candidate) >= 5 and not candidate.startswith("ال"):
                for suffix in _ATTACHED_REFERENCE_SUFFIXES:
                    if candidate.endswith(suffix):
                        base_len = len(candidate) - len(suffix)
                        if base_len < 3:
                            continue
                        base = candidate[:base_len]
                        earlier = {
                            normalize_arabic(value)
                            for value in raw_words[:position]
                        }
                        if base in earlier:
                            break  # مرجعها مقيدّ محلياً في نفس الرسالة
                        # موضوعٌ صريح مسمّى قبل اللصيقة في الرسالة نفسها
                        # («برنامج الطب رسومه…») يقيد إحالتها محلياً أيضاً،
                        # فلا تفتح سجل حوارٍ لا علاقة له بالموضوع المذكور.
                        if _same_turn_named_subject(
                            raw_words[:position]
                        ):
                            break
                        return True
            normalized_seen.append(word)
    return False


# موضوع أكاديمي صريح مذكور قبل الضمير المتصل في الرسالة نفسها يقيد
# إحالته محلياً: «برنامج الطب رسومه…»، «علوم البحار مقرراتها…»،
# «الهندسة المعمارية خطتها…». الحكم على ما يسبق اللفظة الحاملة للصيقة
# مباشرةً (آخر كلمتين دالتين ضمن نافذة ضيقة) لا على السؤال كله — لا
# اختصارٌ بسياقٍ أكاديمي عام يلتقط كل جملة فيها كلمة جامعية.
_SAME_TURN_SUBJECT_HEADS = frozenset(
    normalize_arabic(value) for value in (
        "برنامج", "تخصص", "كلية", "قسم", "مسار",
        "بكالوريوس", "ماجستير", "دكتوراه", "دبلوم",
    )
)
_SAME_TURN_NON_NAMES = frozenset(
    normalize_arabic(value) for value in (
        "في", "من", "على", "عن", "الى", "مع", "هذا", "هذه", "هذول",
        "كم", "شو", "وش", "ماذا", "مين", "اين", "وين", "متى",
        "كيف", "هل", "ايش", "ليش", "بدي", "اريد", "عند", "طيب",
        "تمام", "يعني", "اللي", "الذي", "التي", "ايضا", "كمان",
        "وايمتى", "فايمتى", "وقديش",
    )
)


def _same_turn_named_subject(prefix_words: list[str]) -> bool:
    """هل ذُكر قبل اللصيقة موضوعٌ أكاديمي مسمّى يقيّدها في نفس الرسالة؟

    القرينة موضعية ومقيدة: اسمٌ مدوَّن من المدونة، أو رأسُ طلبٍ أكاديمي
    («برنامج/تخصص/كلية…») متبوعاً باسم، أو اسمان متتاليان أحدهما بساقِ
    كيان أكاديمي («علوم البحار»). غيابها يعني أن الضمير قد يشير إلى دور
    سابق فيبقى عابراً للأدوار كما هو.
    """
    if not prefix_words:
        return False
    prefix_text = " ".join(str(value) for value in prefix_words)
    # اسم مدوَّن حقيقي قبل الضمير أقوى قرينة الإسناد المحلي.
    if name_vocabulary.installed().names_in(prefix_text):
        return True

    def _plausible_name(token: str) -> bool:
        return (
            len(token) >= 3
            and not token.isdigit()
            and token not in _SAME_TURN_NON_NAMES
        )

    def _entity_stemmed(token: str) -> bool:
        return any(mark in token for mark in _FACULTY_MARKS)

    window = [
        normalize_arabic(value)
        for value in prefix_words[-4:]
        if normalize_arabic(value) not in _SAME_TURN_NON_NAMES
    ]
    if len(window) >= 2:
        head, name_token = window[-2], window[-1]
        return bool(
            (
                head in _SAME_TURN_SUBJECT_HEADS
                and _plausible_name(name_token)
            )
            or (
                _plausible_name(head)
                and _plausible_name(name_token)
                and (
                    _entity_stemmed(head)
                    or head in _SAME_TURN_SUBJECT_HEADS
                )
            )
        )
    if len(window) == 1:
        return _plausible_name(window[0]) and _entity_stemmed(window[0])
    return False


# ضمير منفصل مع أداة سؤال، بلا أي موضوع صريح، لا يمكن أن يُفهم وحده:
# «ما هم؟/شو هي؟/هم؟».  لا نضيف «هم/هي/هو» إلى قائمة الإحالة العامة؛
# وجودها في سؤال مكتمل مثل «ما هي رسوم التسجيل؟» لا يبرر وراثة التاريخ.
_BARE_REFERENCE_PRONOUNS = frozenset({"هو", "هي", "هم", "هن", "هما"})
_BARE_REFERENCE_INTERROGATIVES = frozenset({
    "ما", "ماذا", "شو", "ايش", "مين", "من",
})
_BARE_REFERENCE_DISCOURSE_TAILS = frozenset({
    "بالضبط", "تحديدا", "طيب", "يعني",
})
_CONJOINED_REFERENCE_INTERROGATIVES = {
    "وما": "ما",
    "وماذا": "ماذا",
    "وشو": "شو",
    "وايش": "ايش",
    "ومين": "مين",
    "ومن": "من",
}


def is_bare_pronominal_reference(question: str) -> bool:
    """Return true only when the whole turn is an unanchored pronoun phrase.

    This deliberately recognizes a grammatical shape, not the mere presence
    of a pronoun.  Thus ``ما هم؟`` depends on dialogue context, while
    ``ما هي رسوم التسجيل؟`` and ``من هم عمداء الكليات؟`` remain independent.
    """
    tokens = [normalize_arabic(token) for token in tokenize(question)]
    while tokens and tokens[-1] in _BARE_REFERENCE_DISCOURSE_TAILS:
        tokens.pop()
    if not tokens:
        return False
    tokens[0] = _CONJOINED_REFERENCE_INTERROGATIVES.get(
        tokens[0], tokens[0]
    )
    if len(tokens) == 1:
        return tokens[0] in _BARE_REFERENCE_PRONOUNS
    if len(tokens) != 2:
        return False
    first, second = tokens
    return bool(
        (
            first in _BARE_REFERENCE_INTERROGATIVES
            and second in _BARE_REFERENCE_PRONOUNS
        )
        or (
            first in _BARE_REFERENCE_PRONOUNS
            and second in _BARE_REFERENCE_INTERROGATIVES
        )
    )


def asks_if_prior_list_is_complete(question: str) -> bool:
    """Whether this turn asks about the scope of the previously shown list."""
    norm = normalize_arabic(question)
    return (
        any(mark in norm for mark in ("ذكرتهم", "ذكرتها", "المذكور", "القائمه"))
        and any(mark in norm for mark in ("كل ", "كامل", "امثله", "مثال"))
    )


def asks_if_prior_admission_options_are_exhaustive(question: str) -> bool:
    """«بس هذول الي بقدر أفوتهم؟» asks about the prior eligibility list.

    The conjunction is intentionally strict: a dialect list demonstrative,
    an exclusivity marker, and an admission/enrolment verb must all be present.
    Merely saying «هذول» remains an ordinary contextual reference.
    """
    tokens = set(tokenize(question))
    has_list_reference = bool(tokens & {"هذول", "هدول", "هولاء"})
    has_exclusivity = bool(tokens & {"بس", "فقط"})
    has_enrolment = (
        "بقدر" in tokens
        and any(
            token.startswith(("افوت", "ادخل", "انقبل"))
            for token in tokens
        )
    )
    return has_list_reference and has_exclusivity and has_enrolment


def is_bounded_list_request(question: str) -> bool:
    """Detect a user-authored request for examples/a fixed number of items."""
    norm = normalize_arabic(question)
    if not any(
        mark in norm
        for mark in ("برنامج", "تخصص", "كليه", "قسم", "مثال")
    ):
        return False
    return bool(
        re.search(
            r"(?:^|\s)(?:\d+|برنامجين|تخصصين|كليتين|قسمين|مثالين)(?:\s|$)",
            norm,
        )
        or any(mark in norm for mark in ("بعض ", "امثله", "مثال "))
    )
_COMMON_REFERENCE_TOKENS = {
    "الخطه", "الموعد", "الرابط", "القائمه", "المبلغ", "الجهه",
    "الفرع", "والفرع", "الحد", "والحد", "الادنى",
    # «شو مفتاحه؟» إحالة حين يكون السؤال قصيراً فقط.  وجود الكلمة داخل
    # سؤال مكتمل («سعر هندسة الحاسوب وما المفتاح؟») لا يجعله تابعاً.
    "المفتاح", "مفتاحه", "مفتاحها",
}
# A follow-up is usually VERY short («كم هيكلفني؟», «وللماجستير؟»); at 4+
# tokens questions usually carry their own topic and prepending the previous
# turn only pollutes retrieval (proven live: «كيف بدي اجل الفصل» + a nursing
# turn returned nothing useful).
_SHORT_QUESTION_TOKENS = 3

# Arabic relative clauses commonly contain a clitic that points to a noun in
# the *same* message: «المنح اللي بحصل عليها» and «الوثائق التي أحتاجها».
# Treating that clitic as a cross-turn reference prepends an unrelated previous
# question and poisons every later retrieval stage.  Keep this list deliberately
# domain-shaped: generic phrases such as «الشيء اللي حكيت عنه» still need the
# conversation anchor.
_LOCAL_REFERENCE_HEADS = frozenset({
    "منحه", "المنحه", "منح", "المنح", "اعفاء", "الاعفاء",
    "شرط", "الشرط", "شروط", "الشروط", "متطلب", "المتطلب",
    "متطلبات", "المتطلبات", "وثيقه", "الوثيقه", "وثائق", "الوثائق",
    "ورقه", "الورقه", "اوراق", "الاوراق", "برنامج", "البرنامج",
    "برامج", "البرامج", "تخصص", "التخصص", "تخصصات", "التخصصات",
    "كليه", "الكليه", "كليات", "الكليات", "رسم", "الرسم",
    "رسوم", "الرسوم", "خطه", "الخطه", "موعد", "الموعد",
    "خطوه", "الخطوه", "خطوات", "الخطوات", "خدمه", "الخدمه",
    "خدمات", "الخدمات", "مساعده", "المساعده", "مساعدات", "المساعدات",
})
_RELATIVE_CLAUSE_TOKENS = frozenset({
    "الي", "اللي", "الذي", "التي", "اللذان", "اللتان", "الذين", "اللاتي",
})


def has_same_turn_reference_anchor(question: str) -> bool:
    """Return true when an attached pronoun is locally bound in the question.

    This is a conversation-isolation guard, not a general Arabic coreference
    resolver.  It recognizes an explicit university-domain head immediately
    before a relative clause and leaves genuinely elliptical questions such as
    «شو شروطها؟» dependent on history.
    """
    tokens = tokenize(question)
    if not has_attached_pronominal_reference(question):
        return False
    for index, token in enumerate(tokens):
        if token not in _RELATIVE_CLAUSE_TOKENS or index == 0:
            continue
        nearby_heads = tokens[max(0, index - 3):index]
        if any(head in _LOCAL_REFERENCE_HEADS for head in nearby_heads):
            return True
    return False


# أسماء الإحالة المملوكة بضمير («رسومه»، «شروطها») قد يكون مرجعُها موضوعاً
# مسمّى في الرسالة نفسه لا الدورَ السابق — تُخضع لقرينة الموضوع الصريح
# قبلها، بخلاف أسماء الإشارة وأفعال التعداد التي لا تُقيَّد محلياً.
_POSSESSIVE_ANAPHORA_NOUNS = frozenset({
    "الرقم", "رقمه", "رقمها", "مكانه", "مكانها",
    "شروطه", "شروطها", "رسومه", "رسومها", "رابطه", "رابطها",
})


def _anaphora_hit_locally_bound(hit: str, question: str) -> bool:
    if hit not in _POSSESSIVE_ANAPHORA_NOUNS:
        return False
    raw_words = [
        value.strip("؟،؛")
        for value in _RAW_ARABIC_WORD_RE.findall(str(question or ""))
        if value.strip("؟،؛")
    ]
    for index, value in enumerate(raw_words):
        if normalize_arabic(value) == hit:
            return _same_turn_named_subject(raw_words[:index])
    # لم تُعثر لللفظة موضعاً في التقسيم الخام: لا قرينة إسنادٍ محلي.
    return False


def has_reference_tokens(question: str) -> bool:
    """هل في السؤال إشارة عائدة («اذكرهم»، «هذا»...)؟ إجابة سؤال كهذا تعتمد
    على سياق محادثة صاحبه، فلا يجوز تخزينها في كاش مشترك يقدّمها لغيره
    (ثبت عملياً: أول زائر يسأل «اذكرهم» كان جوابه العشوائي يُكاش للجميع)."""
    tokens = tokenize(question)
    token_set = set(tokens)
    if is_bare_pronominal_reference(question):
        return True
    if (
        has_attached_pronominal_reference(question)
        and not has_same_turn_reference_anchor(question)
    ):
        return True
    anaphora_hits = token_set & (_ANAPHORA_TOKENS | _PREFIXED_DEMONSTRATIVES)
    if anaphora_hits and not all(
        _anaphora_hit_locally_bound(hit, question)
        for hit in anaphora_hits
    ):
        return True
    # Common nouns are referential only in short/elliptical questions.  A
    # self-contained query such as «أريد الخطة الدراسية لهندسة الحاسوب» must
    # not inherit an unrelated previous topic merely because it says الخطة.
    return len(tokens) <= 4 and bool(token_set & _COMMON_REFERENCE_TOKENS)


def is_pure_reference(question: str) -> bool:
    """سؤال إحالة خالص («اذكرهم»، «وشو تخصصه؟»): قصير وكل موضوعه في الدور
    السابق — البحث بنصه الخام ضجيج محض، والاستعلام الموسّع بالسياق هو
    الصواب وحده (عكس الأسئلة القصيرة ذات الموضوع الذاتي مثل «مين رئيس
    الجامعة؟» التي يجب أن يتقدم بحثها الخام)."""
    tokens = tokenize(question)
    return (
        0 < len(tokens) <= _SHORT_QUESTION_TOKENS
        and bool(
            set(tokens) & _ANAPHORA_TOKENS
            or is_bare_pronominal_reference(question)
        )
    )


# واو العطف الاستفهامية في أول السؤال («وكم للطب؟»، «وشو شروطها؟») إعلان
# استمرارٍ صريح على الموضوع السابق ولو طال السؤال بعدها — بدونها كانت
# «وكم للطب؟ بدي مصدر حديث مش رقم محفوظ قديم» (9 كلمات) لا تُسلسل فيضيع
# موضوع «معدل القبول» من الدور السابق (ثبت Q093).
_CONTINUATION_STARTS = {
    "وكم", "وما", "وشو", "وايش", "وماذا", "وهل", "ومين", "ومن", "ومتى", "ووين",
    "وأين", "واين", "وكيف", "وليش", "ولماذا", "وانا", "وأنا",
    # صيغ استفهام لهجية شائعة كانت تسقط من القائمة فتُصنَّف متابعةُ
    # «وإيمتى امتحاناتها النهائية؟» مستقلةً وتضيع إحالتها (ثبت حياً L3-05).
    "وايمتى", "فايمتى", "وقديش", "وش",
}
_CONTINUATION_PREFIXES = ("ولل", "وبالنسبه")

# tokenize يطبّع (ة→ه، إ→ا…) فلا تطابق «وايمتى» المكتوبة بالهمزة/التاء
# المربوطة توكنَ الإدخال المطبّع («وايمته») — تُقارن المجموعة مطبَّعةً أيضاً
# (ثبت حياً L3-05: متابعة «وايمتى…» صُنّفت مستقلة لهذا السبب تحديداً).
_CONTINUATION_STARTS_NORMALIZED = frozenset(
    normalize_arabic(value) for value in _CONTINUATION_STARTS
)
_ELLIPTICAL_COST_MARKS = ("هيكلف", "يكلفني", "تكلفني", "بكلف", "بتكلف")

# تصحيحات طويلة تحمل موضوعاً جزئياً لكنها تعتمد على الدور السابق لتحديد
# القيمة الناقصة («أنا بسأل عن تخصصات، مش منح» يحتاج المعدل والفرع السابقين).
# لا نجعل كل جملة فيها «مش» متابعة كي لا نلوث الأسئلة المستقلة المنفية.
_CORRECTION_STARTS = (
    "انا بسال عن", "انا بحكي عن", "سوالي عن", "سؤالي عن",
    "مش قصدي", "مو قصدي", "ليس قصدي", "لا اقصد", "بل اقصد",
    "تصحيح", "قصدي",
    # اعتراض صريح على نتيجة الدور السابق.  يبقى ضمن مسار التصحيح
    # الموجود (ذاكرة المستخدم فقط)، فلا يعاد حقن جواب المساعد الخاطئ
    # في البرومت ولا يتحول إلى حقيقة جديدة.
    "كلامك مش صحيح", "كلامك غير صحيح", "كلامك غلط",
    "ردك مش صحيح", "ردك غير صحيح", "ردك غير دقيق", "ردك غلط",
    "جوابك مش صحيح", "جوابك غير صحيح", "جوابك غير دقيق", "جوابك غلط",
    "اجابتك مش صحيحه", "اجابتك غير صحيحه", "اجابتك غير دقيقه",
    "اجابتك غلط", "الإجابة السابقة غير صحيحة", "الاجابه السابقه غلط",
    "المعلومه السابقه مش صحيحه", "المعلومه السابقه غير صحيحه",
    "المعلومه السابقه غير دقيقه", "المعلومه السابقه غلط",
    "هذا الرد مش صحيح", "هذا الرد غير صحيح", "هذا الكلام مش صحيح",
)

_CORRECTION_EXPLANATION_STARTS = (
    "بسبب ", "لان ", "والسبب ", "السبب ان ", "فعليا ",
    "في الواقع ", "المقصود ", "يعني ",
)

_ASSISTANT_OBJECTION_TARGETS = (
    "كلامك", "حكيك", "ردك", "جوابك", "اجابتك",
    "المعلومه السابقه", "الجواب السابق", "الرد السابق",
    "هذا الكلام", "هالكلام", "هذا الرد", "هالرد",
    "المعلومه اللي حكيتها", "اللي حكيته", "اللي حكيته قبل",
)
_ASSISTANT_OBJECTION_VERDICTS = (
    "مش صحيح", "مو صحيح", "غير صحيح", "غلط", "خاطئ", "خاطيه",
    "مش دقيق", "غير دقيق", "مش مضبوط", "غير مضبوط",
)

# كلمات خطاب/ربط لا تثبت وحدها استمرار الموضوع.  لا نعتمد embeddings أو
# LLM هنا: التطابق اللفظي المقيد يكفي لفتح سلسلة المستخدم الحديثة فقط.
_CONTEXT_OVERLAP_STOPWORDS = frozenset({
    "انا", "انت", "انتا", "انتي", "هو", "هي", "هذا", "هذه", "ذلك",
    "اللي", "الذي", "التي", "على", "عن", "في", "من", "الى", "مع",
    "بسبب", "لان", "السبب", "والسبب", "فعليا", "الواقع", "المقصود",
    "يعني", "اصبح", "صار", "صارت", "معظم", "كلامك", "ردك", "جوابك",
    "اجابتك", "صحيح", "صحيحه", "غلط", "غير", "دقيق", "دقيقه",
    "بخصوص", "طريقه", "السابق", "السابقه", "الجامعه", "الاسلاميه",
    "غزه", "بعد",
})

# عبارات أكاديمية يضيع معناها عند إسقاط حروف الجر أو فحص كلمة واحدة فقط.
# هذه ليست intents ولا حقائق؛ هي جسور سياق عامة بين تصحيح وتفسيره التالي.
_CONTEXT_ANCHOR_PHRASES = (
    "عن بعد", "طلب الالتحاق", "معدل القبول", "سعر الساعه",
    "كلمه المرور", "الخطه الدراسيه", "رقم الجلوس",
)


def is_correction(question: str) -> bool:
    """Whether the current turn explicitly repairs the preceding context."""
    norm = normalize_arabic(question)
    assistant_objection = bool(
        any(
            normalize_arabic(target) in norm
            for target in _ASSISTANT_OBJECTION_TARGETS
        )
        and any(
            normalize_arabic(verdict) in norm
            for verdict in _ASSISTANT_OBJECTION_VERDICTS
        )
    )
    explicit_replacement = bool(
        re.match(
            r"^لا[\s،,]+(?:انا\s+)?(?:اريد|بدي|قصدي|بل)\b",
            norm,
        )
        or re.match(
            r"^(?:مش|مو)\s+.+?[؛;,،]+\s*"
            r"(?:انا\s+)?(?:اريد|بدي|قصدي)\b",
            norm,
        )
    )
    return (
        any(
            norm.startswith(normalize_arabic(mark))
            for mark in _CORRECTION_STARTS
        )
        or explicit_replacement
        or assistant_objection
        or bool(re.match(r"^لا[\s،,]+قبل\b", norm))
    )


def continues_correction_context(question: str, history: list) -> bool:
    """A short explanation immediately continuing a fresh correction.

    The gate is deliberately conjunctive: the preceding user turn must be an
    explicit correction, the current turn must start as an explanation, and
    it must overlap a recent user-authored anchor.  Thus an unrelated factual
    statement after a correction cannot inherit the old topic.
    """
    if not history or not is_fresh(history[-1]):
        return False
    previous = str(history[-1].get("user") or "").strip()
    if not previous or not is_correction(previous):
        return False
    norm = normalize_arabic(question).strip()
    if not any(norm.startswith(start) for start in _CORRECTION_EXPLANATION_STARTS):
        return False

    current_terms = {
        token for token in tokenize(question)
        if len(token) >= 3 and token not in _CONTEXT_OVERLAP_STOPWORDS
    }
    current_phrases = {
        phrase for phrase in _CONTEXT_ANCHOR_PHRASES if phrase in norm
    }
    for turn in reversed(history[-4:]):
        if not is_fresh(turn):
            continue
        anchor = str(turn.get("user") or "").strip()
        if not anchor:
            continue
        anchor_norm = normalize_arabic(anchor)
        anchor_terms = {
            token for token in tokenize(anchor)
            if len(token) >= 3 and token not in _CONTEXT_OVERLAP_STOPWORDS
        }
        if current_terms.intersection(anchor_terms):
            return True
        if any(phrase in anchor_norm for phrase in current_phrases):
            return True
    return False


def is_assistant_response_reference(question: str) -> bool:
    """True only when the user explicitly points at the assistant's last text."""
    norm = normalize_arabic(question)
    answer_marks = (
        "اجابتك", "جوابك", "ردك", "النقطه السابقه", "النقطة السابقة",
        "ما قصدك", "ماذا تقصد", "اشرح كلامك", "وضح كلامك",
        # «وش قصدك؟/شو تقصد؟» تسائل معنى جواب المساعد بلفظٍ دارجٍ لا فصيح:
        # بلاها يسقط الدور في المتابعة العامة فيورث موضوع المستخدم بدل
        # البقاء إحالةً إلى ذلك الجواب.
        "شو قصدك", "وش قصدك", "ايش قصدك", "وايش قصدك",
        "شو تقصد", "وش تقصد", "ايش تقصد",
    )
    return any(normalize_arabic(mark) in norm for mark in answer_marks)


# ── اعتراض المستخدم على جواب البوت (كشف بنيوي) ──────────────────────────
# «كيف غير متوفرة وانت تقول 80؟» كان يُصنَّف سؤالاً مستقلاً: لا اسم برنامج
# فيه، ولا يبدأ بأي عبارة اعتراضٍ مسجّلة، فيُقطع عنه السجل ويصير دوراً بلا
# موضوع — فيخرج تحيةً. لا نُطيل قائمة العبارات: المستخدم يكتب «كيف هيك»
# و«بس انت قلت» و«مش صح» وصيغاً لا تُحصى. البنية وحدها تكفي:
#   (1) يوجد جوابُ مساعدٍ سابق طازج،
#   (2) الدور الحالي قصير ولا يسمّي كياناً جديداً في المدونة،
#   (3) وهو راجعٌ إلى ما قبله: يكرّر قيمةً أو لفظاً من الجواب السابق، أو
#       لا يحمل أيّ لفظٍ محتوى أصلاً (فلا شيء فيه يُبحث به).
_CHALLENGE_MAX_TOKENS = 14
_CHALLENGE_MIN_STANDALONE_TERMS = 1
_CHALLENGE_SHORT_TOKENS = 6
_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _numeric_literals(text: str) -> set[str]:
    """الأرقام المكتوبة في النص، موحَّدةً إلى الأرقام اللاتينية."""
    ascii_text = str(text or "").translate(_ARABIC_INDIC_DIGITS)
    values: set[str] = set()
    for raw in re.findall(r"\d+(?:[.,]\d+)?", ascii_text):
        try:
            values.add(f"{float(raw.replace(',', '.')):g}")
        except ValueError:
            values.add(raw)
    return values


def content_terms(text: str) -> set[str]:
    """ألفاظ المحتوى: ما يبقى بعد إسقاط أدوات الخطاب والربط القصيرة."""
    return {
        token for token in (normalize_arabic(raw) for raw in tokenize(text))
        if len(token) >= 3 and token not in _CONTEXT_OVERLAP_STOPWORDS
    }


# نُقلت من ``rag_preparation`` كما هي: الردّ المجرّد بنعم/لا يستعمله الآن
# مسارُ فكّ الاستيضاح وكاشفُ الاعتراض البنيوي معاً.
_AFFIRMATIVE_REPLIES = {
    "نعم", "نعمم", "اي", "ايه", "ايوه", "اه", "اها", "اكيد", "تمام",
    "طبعا", "بالتاكيد", "موافق", "yes", "ok", "okay", "y",
}
_NEGATIVE_REPLIES = {"لا", "لأ", "كلا", "مش", "no", "n"}


def is_bare_confirmation(question: str) -> bool:
    """«نعم» وحدها رداً على سؤال استيضاح طرحه البوت نفسه."""
    tokens = [
        token for token in normalize_arabic(str(question or "")).split()
        if token
    ]
    if not tokens or len(tokens) > 2:
        return False
    return all(
        token in _AFFIRMATIVE_REPLIES or token in _NEGATIVE_REPLIES
        for token in tokens
    )


def challenges_previous_answer(question: str, history: list) -> bool:
    """هل يعترض هذا الدور على جواب المساعد السابق أو يستفسر عنه؟

    القرار بنيويّ بحت — لا عبارة اعتراضٍ واحدة مكتوبة هنا — فيغطي الفصحى
    والعامية والأخطاء الإملائية وكل صيغةٍ لم تُكتب بعد.
    """
    if not config.CHALLENGE_TURN_STRUCTURAL_DETECTION:
        return False
    if not history:
        return False
    previous = history[-1] if isinstance(history[-1], dict) else None
    if not previous or not is_fresh(previous):
        return False
    answer = str(previous.get("assistant") or "").strip()
    if not answer:
        return False

    tokens = tokenize(question)
    if not tokens or len(tokens) > _CHALLENGE_MAX_TOKENS:
        return False
    # تحيةٌ أو ردٌّ مجرّد بنعم/لا ليس اعتراضاً: للأولى مسارُها الاجتماعي،
    # وللثاني مسارُ فكّ الاستيضاح. الكاشفان قائمان أصلاً — نُعيد استعمالهما.
    if is_social_greeting(question) or is_bare_confirmation(question):
        return False

    # (2) كيانٌ جديد = سؤالٌ جديد، لا اعتراض. الأسماء من مفردات المدونة.
    vocabulary = name_vocabulary.installed()
    prior_names = set(vocabulary.names_in(
        "\n".join([str(previous.get("user") or ""), answer])
    ))
    prior_names.update(
        str(item) for item in (previous.get("asserted_entities") or [])
    )
    if set(vocabulary.names_in(question)) - prior_names:
        return False

    # (3) الرجوع إلى ما قبله — بأيّ من ثلاثة مسالك بنيوية.
    current_terms = content_terms(question)
    if (
        len(current_terms) <= _CHALLENGE_MIN_STANDALONE_TERMS
        and len(tokens) <= 3
        # متابعةٌ إليبتيكية مُرساةٌ بموضوع المستخدم نفسه («شو شروطها؟» بعد
        # «احكي لي عن منحة الامتياز»، «وش عن الهندسة؟») تحمل آليةَ إحالةٍ
        # (ضميراً متصلاً/عطفاً استفهامياً) يعيد بوابةُ تاريخ المستخدم
        # التعرف عليها: مرجعُها دورُ المستخدم السابق لا جوابُ المساعد،
        # فلا يجوز لهذا الذراع الضعيفة أن تبتلعها. الاعتراض الصريح بلا
        # أي مرتكز مستخدم («ليش؟»، «ليش 80؟») يبقى هنا كما هو.
        and not needs_history_context(question)
    ):
        # دورٌ لا يحمل ما يُبحث به («ليش؟») لا يمكن أن يكون سؤالاً مستقلاً
        # ما دام قبله جوابُ مساعدٍ طازج: مرجعه الوحيد هو ذلك الجواب.
        return True
    answer_terms = content_terms(answer)
    if current_terms & answer_terms:
        # يعيد لفظاً من الجواب السابق («غير متوفرة») — أي يتكلم عنه.
        return True
    if len(tokens) <= _CHALLENGE_SHORT_TOKENS and any(
        normalize_arabic(token) in _NEGATIVE_REPLIES for token in tokens
    ):
        # نفيٌ قصيرٌ لا يسمّي شيئاً في المدونة («مش صح هاد الكلام») ليس
        # سؤالاً جديداً: لا موضوع فيه إلا الذي نُفي قبل سطر. أداة النفي
        # من القائمة المغلقة القائمة أصلاً — لا عبارة اعتراضٍ تُضاف هنا.
        return True
    question_numbers = _numeric_literals(question)
    if question_numbers & _numeric_literals(answer):
        # يعيد قيمةً أكّدها الجواب السابق («80») — وهذا هو محلّ الاعتراض.
        return True
    return False


def is_source_metadata_followup(question: str) -> bool:
    """هل يطلب الدور الحالي بيانات مصدر الإجابة السابقة لا موضوعاً جديداً؟"""
    norm = normalize_arabic(question)
    return (
        any(mark in norm for mark in ("مصدر", "مرجع"))
        and any(
            mark in norm
            for mark in ("تاريخ", "اسمه", "اسم المصدر", "اذكر")
        )
    )


# تحيات ومجاملات اجتماعية لا أسئلة معلومات: «كيفك» كانت تطابق علامة
# الإجراءات «كيف» كنص جزئي فتصير ادعاء خطوات بلا أدلة ويُجاب «غير موثق».
# قرار «البوت صديق الطالب» (17/07): يُرد عليها بودّ لا بالتوثيق.
_SOCIAL_GREETING_PHRASES = (
    "كيفك", "كيفكم", "كيف الحال", "كيف حالك", "كيف حالكم", "كيف الاحوال",
    "كيف صحتك", "كيف امورك", "كيف الاوضاع", "شو اخبارك", "شو الاخبار",
    "اخبارك", "عامل ايه", "اشلونك", "شلونك",
    "مرحبا", "اهلا", "هلا", "السلام عليكم", "سلام عليكم",
    "صباح الخير", "مساء الخير", "صباح النور", "مساء النور",
    "شكرا", "يسلمو", "تسلم", "يعطيك العافيه", "الله يعطيك العافيه",
    "تمام", "تحيه طيبه",
)
_SOCIAL_STRIP_PREFIXES = (
    "اقصد", "قصدي", "يعني", "طيب", "اه", "لا", "بس",
    # «طيب ما قلتلي انتا كيفك» — حشو المخاطبة قبل التحية نفسها.
    "ما", "قلتلي", "قلتيلي", "حكيتلي", "انتا", "انت", "انتي",
)


# «مين طوّرك؟» سؤالٌ عن المشروع نفسه لا عن الجامعة: لا دليل له في قاعدة
# المعرفة، فكان يُترك للنموذج يرتجل جواباً مختلفاً في كل مرة. الأنماط
# مقيّدة بضمير المخاطَب (ـك/انت) أو بذكر «البوت/المساعد» كي لا تُلتقط أسئلة
# مثل «من طوّر الخطة الدراسية؟» أو «مين المسؤول عن تطوير الجامعة؟».
_AUTHORSHIP_VERBS = (
    "طورك", "طوّرك", "برمجك", "صنعك", "عملك", "صممك", "انشاك", "أنشأك",
    "بناك", "سواك", "طورو", "برمجو", "صنعو",
)
_AUTHORSHIP_SUBJECTS = (
    "مطورك", "مطوريك", "صانعك", "مبرمجك", "مصممك",
    # صيغة الإضافة الدارجة: «مين المطور تبعك؟»
    "المطور تبعك", "مطور تبعك", "المبرمج تبعك", "المطورين تبعك",
    "فريق التطوير", "فريق تطويرك", "من طور البوت", "مين طور البوت",
    "من طور المساعد", "مين طور المساعد", "من صنع البوت", "مين صنع البوت",
    "من برمج البوت", "مين برمج البوت", "من صمم البوت", "مين صمم البوت",
    "who made you", "who developed you", "who created you", "who built you",
)
# فعل التطوير + المشروع نفسه بأي صيغة إشارة: «من صنع هذا البوت؟»، «مين عمل
# الشات بوت؟». النمط أعمّ من عدّ الصيغ واحدةً واحدة، ويبقى مقيّداً بذكر
# البوت/المساعد صراحةً فلا يلتقط «من طوّر الخطة الدراسية؟».
_AUTHORSHIP_TARGET_RE = re.compile(
    r"(?:طور|برمج|صنع|صمم|انشا|بني|بنى|عمل|سوي)\w*\s+"
    # اسم الإشارة وأداة التعريف مستقلان: «هذا البوت» تحمل الاثنين معاً.
    r"(?:(?:هذا|هاذا|هاد|هذه|هالـ?)\s+)?(?:ال)?"
    r"(?:بوت|شات|مساعد|تطبيق|نظام)"
)


def is_authorship_question(question: str) -> bool:
    """هل يسأل الدور عن الجهة التي طوّرت هذا المساعد؟"""
    norm = normalize_arabic(question).lower()
    if any(mark in norm for mark in _AUTHORSHIP_SUBJECTS):
        return True
    if any(verb in norm for verb in _AUTHORSHIP_VERBS):
        return True
    return bool(_AUTHORSHIP_TARGET_RE.search(norm))


def is_social_greeting(question: str) -> bool:
    """هل الدور كله تحية/مجاملة اجتماعية لا سؤال معلومات جامعي؟"""
    norm = normalize_arabic(question).strip(" ؟?!.،~")
    tokens = tokenize(norm)
    if not tokens or len(tokens) > 6:
        return False
    while tokens and tokens[0] in _SOCIAL_STRIP_PREFIXES:
        tokens = tokens[1:]
    if not tokens:
        return False
    candidate = " ".join(tokens)
    return any(
        candidate == normalize_arabic(phrase)
        or candidate.startswith(normalize_arabic(phrase) + " ")
        for phrase in _SOCIAL_GREETING_PHRASES
    )


# «هندسة ذكا صناعي أم هندسة الحاسوب .. أيهم أختار» — استشارة اختيار بين
# بديلين سمّاهما السائل بنفسه: البتّ فيها موازنةٌ نصحية لا استرجاع حقل
# واحد، وكان بندها يخرج «غير محسوم» فيستوضح المخطط «أي تخصص تقصد؟» عن
# بديلين مذكورين نصاً. «أيهم» وحدها إحالة جمعية تكفي مع كلمة تقييم.
_CHOICE_REFERENCE_TOKENS = frozenset({"ايهم", "ايهما", "ايهن"})
_CHOICE_EVAL_MARKS = (
    "افضل", "احسن", "انسب", "اختار", "اقوي", "احلي",
    "انصحني", "تنصحني", "محتار", "متردد",
)


def is_comparison_choice(question: str) -> bool:
    """هل السؤال موازنة اختيار بين بديلين («X أم Y أيهم أفضل/أختار»)؟"""
    tokens = set(tokenize(question))
    norm = normalize_arabic(question)
    if not any(mark in norm for mark in _CHOICE_EVAL_MARKS):
        return False
    if tokens & _CHOICE_REFERENCE_TOKENS:
        return True
    return (
        "ام" in tokens
        or "ولا" in tokens
        or (
            "بين" in tokens
            and any(mark in norm for mark in ("محتار", "متردد"))
        )
    )


# «لكن هندسة الحاسوب عامة أكثر... وبالتالي أعم وأشمل» — وجهة نظر جدلية لا
# طلب معلومات: تحويلها بنداً «غير محسوم» كان يردّ عليها «يرجى توضيح
# السؤال» البيروقراطية بدل محاورة السائل. الشرط ضيق عمداً: افتتاحٌ جدلي +
# كلمة موازنة/تقييم + خلوّ تام من أدوات السؤال وعلامته — كي لا تُبلع
# تصحيحات القيود («لكن انا فرعي ادبي») ولا الأسئلة الحذفية («لكن كم للماجستير؟»).
_OPINION_STARTS = (
    "لكن ", "بس ", "برايي", "براي ", "انا بشوف", "انا شايف",
    "اظن ", "اعتقد ", "بعتقد ", "مع انه ", "مع ان ",
)
_OPINION_EVAL_MARKS = (
    "اعم", "اشمل", "اوسع", "افضل", "احسن", "اقوي", "اهم",
    "اسهل", "اصعب", "اكثر من",
)
_QUESTION_WORD_TOKENS = frozenset({
    "كم", "كيف", "هل", "متي", "وين", "اين", "شو", "ايش",
    "ماذا", "لماذا", "ليش", "مين", "ايهم", "ايهما",
    # أفعال الطلب: «بس بدي افضل تخصص» طلبُ معلومات لا تعليق جدلي.
    "بدي", "اريد", "ابي", "ابغي", "اعطني", "اذكر", "اعرض",
})


def is_opinion_comment(question: str) -> bool:
    """هل الدور تعليق/وجهة نظر جدلية تُحاوَر ودياً لا سؤال يُسترجَع له؟"""
    if "؟" in question or "?" in question:
        return False
    tokens = tokenize(question)
    if len(tokens) < 3 or set(tokens) & _QUESTION_WORD_TOKENS:
        return False
    if is_correction(question):
        return False
    norm = normalize_arabic(question)
    if not any(norm.startswith(start) for start in _OPINION_STARTS):
        return False
    return any(mark in norm for mark in _OPINION_EVAL_MARKS)


def needs_history_context(question: str) -> bool:
    tokens = tokenize(question)
    if not tokens:
        return False
    norm = normalize_arabic(question)
    if tokens[0] in _CONTINUATION_STARTS_NORMALIZED or any(
        tokens[0].startswith(prefix) for prefix in _CONTINUATION_PREFIXES
    ):
        return True
    if tokens[0] == "طيب" and len(tokens) <= 7:
        return True
    if has_reference_tokens(question):
        return True
    if is_correction(question):
        return True
    if is_assistant_response_reference(question):
        return True
    # «اذكر اسم المصدر وتاريخه» سؤال metadata تابع بطبيعته: المصدر لأي
    # معلومة لا يُعرف إلا من الدور السابق. اقتران المصدر بالتاريخ/الاسم
    # يمنع جرّ سؤال مستقل مثل «ما مصدر الطاقة؟» إلى سياق قديم.
    if is_source_metadata_followup(question):
        return True
    if detect_degree_level(question) and len(tokens) <= 2:
        return True
    if "المعادله" in norm and any(
        norm.startswith(prefix)
        for prefix in ("هل ", "المعادله ", "طيب ", "وبالنسبه")
    ):
        return True
    if len(tokens) <= _SHORT_QUESTION_TOKENS and any(
        mark in norm for mark in _ELLIPTICAL_COST_MARKS
    ):
        return True
    # «والهندسة؟» بعد «كم مفتاح تنسيق الطب؟» متابعة حذفية: واو العطف +
    # كيان معرّف بأل، بلا أي أداة سؤال — كان يُصنف مستقلاً فيجيب عن
    # الكيان بموضوع جديد بدل وراثة موضوع الدور السابق. كلمات «وال» غير
    # العطفية (والله/والد…) مستثناة، والقاعدة محصورة بدورين قصيرين.
    if (
        len(tokens) <= 2
        and tokens[0].startswith("وال")
        and tokens[0] not in {
            "والله", "والد", "والدي", "والده", "والدتي", "والدك",
        }
    ):
        return True
    # «أيهم أفضل؟» بعد تسمية بديلين: «أيهم» إحالة جمعية صريحة إلى مذكورين
    # سابقين — بلا وراثة الموضوع كان الاسترجاع يلتقط كلمة «الأفضل...» من
    # سجل التحويل/رقم جديد فيجيب عن سؤالٍ لم يُسأل.
    if tokens[0] in _CHOICE_REFERENCE_TOKENS and len(tokens) <= 3:
        return True
    # Shortness alone is not proof of a follow-up.  «من رئيس الجامعة؟» is a
    # complete independent question even though it is only three tokens.
    return False


def with_history_context(question: str, history: list) -> str:
    """Prefix the previous user turn onto the retrieval query when the current
    question can't stand alone. BM25+RRF then ranks the shared topic («تأجيل»)
    above lexical noise, and dense retrieval sees the full intent.

    Chain hop: when previous turns are themselves follow-ups («التخصصات؟» ←
    «قصدي بكالوريوس» ← «وأنا علمي» ← «رتبهم»), climb until the first
    self-contained topic, at most four turns. This handles looping dialogue
    without a question-specific resolver.

    Freshness gate: chaining happens ONLY onto a turn from the CURRENT sitting
    (is_fresh) — the history is persistent across days, and without this gate
    today's «أذكرهم» inherited yesterday's department-heads topic."""
    academic_constraint_followup = needs_academic_constraint_context(
        question, history
    )
    correction_continuation = continues_correction_context(question, history)
    if not history or not (
        needs_history_context(question)
        or academic_constraint_followup
        or correction_continuation
    ):
        return question
    if not is_fresh(history[-1]):
        return question  # آخر دور من جلسة قديمة — لا وراثة موضوع
    parts = []
    index = len(history) - 1
    while index >= 0 and len(parts) < 4:
        turn = history[index]
        if not is_fresh(turn):
            break
        previous = str(turn.get("user") or "").strip()
        if not previous:
            break
        parts.insert(0, previous)
        if not needs_history_context(previous):
            break
        index -= 1
    if not parts:
        return question
    return " — ".join(parts + [question])


# ─── تنظيف كيانات القبول من كلمات النية ─────────────────────────────────────

_ENTITY_INTENT_TAILS = frozenset({
    "قبول", "القبول", "قبولها", "قبوله", "قبولهم", "قبولك",
    "معدل", "المعدل", "معدلها", "معدله", "معدلي",
    "نسبه", "النسبه", "نسبتها", "نسبته",
    "مفتاح", "المفتاح", "متفاح", "المتفاح", "تنسيق", "التنسيق",
    "مفاتيح", "المفاتيح",
    "سعر", "السعر", "رسوم", "الرسوم", "ساعه", "الساعه",
    # «مفتاح التنسيق الأكاديمي» — الوصف اللاصق بالمفهوم ليس كليةً: كيانٌ
    # كهذا كان يصفّر أدلة جدول المفاتيح كله فيُجاب «غير موثق» (ثبت حياً).
    "اكاديمي", "الاكاديمي", "اكاديميه", "الاكاديميه",
    # كلمات نطاق ومرحلة لا كيانات: «معدلات القبول بالبكالوريوس لكل كلية»
    # صنع الكيانَ الوهمي «معدلات البكالوريوس لكل» فصفّر جدول المفاتيح
    # وأُجيب السؤال بإنكار وجود الجدول أصلاً (ثبت حياً).
    "معدلات", "المعدلات", "بكالوريوس", "البكالوريوس", "ماجستير",
    "الماجستير", "دكتوراه", "الدكتوراه", "دبلوم", "الدبلوم",
    "لكل", "جميع", "لجميع", "كافه", "كل",
    # أوصاف الجمهور ليست جزءاً من اسم البرنامج: «الطب البشري للطلاب
    # والطالبات» يجب أن يطابق برنامج «الطب البشري» نفسه.
    "طلاب", "الطلاب", "طالبات", "الطالبات", "ذكور", "الذكور",
    "اناث", "الاناث",
})


def strip_admission_intent_tail(entity: str) -> str:
    """يزيل كلمات النية الملتصقة بكيان المخطط («الهندسه قبولها» → «الهندسه»).

    المخطط يدمج أحياناً ضمير/كلمة نية القبول أو الرسوم في الكيان نفسه،
    وفلتر المطابقة الكلي (_matches_specific_entity يشترط كل الكلمات)
    يجعل الكلمة الدخيلة تصفّر كل الأدلة — فيجيب الموديل «غير وارد»
    عن رسوم موجودة فعلاً (ثبت حياً بسؤال «كم سعر ساعة الهندسة ومعدل قبولها»).
    """
    tokens = []
    for token in normalize_arabic(str(entity or "")).lower().split():
        bare = token[1:] if token.startswith("و") and len(token) > 3 else token
        if bare in _ENTITY_INTENT_TAILS:
            continue
        tokens.append(_ENTITY_ALIASES.get(bare, token))
    return " ".join(tokens)


# كنى الكيانات الدارجة → التسمية المؤسسية في السجلات (مطابقة الأدلة كلية
# الكلمات، فالكنية غير المحلولة تصفّر الأدلة كما فعلت «it»).
_ENTITY_ALIASES = {
    "it": "تكنولوجيا المعلومات",
    "تقنيه المعلومات": "تكنولوجيا المعلومات",
}
