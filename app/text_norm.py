"""
Arabic-aware text normalization + tokenization, shared by lexical (BM25)
retrieval. Normalization folds the orthographic variants Arabic writers use
interchangeably (hamza forms, alef maqsura, ta marbuta, tatweel, diacritics)
so "الإدارة" and "الادارة" match the same lexical token.

On top of letter folding it also folds a small table of *phrase* variants:
concepts Arabic renders in two accepted spellings while the university files
commit to one («الذكاء الصناعي» in speech = «الذكاء الاصطناعي» in the records).
Folding them here — not in one caller — means the question side and the
evidence side meet in EVERY matcher at once: BM25, claim entities, coverage,
and the answer guards.
"""

import re
from typing import List

# Arabic diacritics (tashkeel) + superscript alef + Quranic marks.
# Written as explicit code points: the literal ranges are invisible combining
# marks that any editor/transfer can silently mangle into a class covering
# ordinary letters — which would erase Arabic text instead of its diacritics.
_DIACRITICS = re.compile(
    "[ؐ-ًؚ-ٰٟۖ-ۭ]"
)
_TATWEEL = "ـ"

# Fold interchangeable letter forms to a single canonical form.
_FOLD = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي",
    "ؤ": "و",
    "ة": "ه",
})

# A token is a run of Arabic letters or Latin letters/digits (keeps "CS202",
# "80", "2023" intact — exactly the exact-match terms lexical search rescues).
_TOKEN = re.compile(r"[0-9A-Za-zء-ي]+")

# ── صيغ المفاهيم الشائعة ──────────────────────────────────────────────────
# كل قاعدة: (نمط بعد التطبيع الحرفي، البديل المؤسسي). الأنماط مقيّدة بسياقها
# عمداً: «صناعي» وحدها تبقى كما هي («الهندسة الصناعية»، «الثانوية الصناعية»
# برامج وفروع حقيقية مختلفة)، ولا تُبدّل إلا حين تسبقها كلمة «ذكاء» — وهو
# الرسم الآخر المعتمد للمفهوم نفسه. الهمزة اختيارية لأن «ذكا» شائعة على
# الجوال. أضف صيغاً جديدة هنا وحدها؛ كل المطابِقات ترثها تلقائياً.
_PHRASE_VARIANTS = (
    (
        re.compile(r"(?P<lead>ال)?ذكا(?:ء)?\s+(?:ال)?صناعي(?:ه)?"),
        lambda match: (
            "الذكاء الاصطناعي" if match.group("lead") else "ذكاء اصطناعي"
        ),
    ),
)


# ── زلّة مفتاحٍ في كلمةٍ بنيويّة ──────────────────────────────────────────
# «جامعة» ليست كلمةً كأيّ كلمة في هذه المدوّنة: هي الكلمة التي تُخبر كلَّ طبقةٍ
# أنّ موضوع الجملة مؤسسةٌ، فعليها يقوم تمييزُ «جامعة الأزهر» من «الجامعة
# الإسلامية».  و«ج ح خ» رسمٌ واحد لا يفرّقه إلا النقط، وهي متجاورةٌ على لوحة
# المفاتيح، فزلّةٌ واحدة تُخرج «حامعة» — وهي ليست كلمةً عربيةً أصلاً.  مسحُ
# مونجو كلَّه (713 وثيقة) لم يجد «[حخ]امع» ولا مرّة، فالطيُّ لا يُتلف نصاً
# قائماً؛ وهذا شرطُ إدراج أيّ قاعدةٍ هنا: أن يكون الرسم الخاطئ غائباً عن
# المدوّنة وأن يكون الصحيح حاضراً فيها.  لذلك لا تُطوى «منحة/منجة» ولا
# «درجة/درحة»: لكلٍّ منها نظيرٌ قد يكون كلمةً حقيقية.
_TYPO_VARIANTS = (
    (re.compile(r"[حخ](امع(?:ه|ات))(?![ء-ي])"), r"ج\1"),
)
# القاعدةُ نفسها على السطح كما كتبه المستخدم: «ة» لم تُطوَ بعد إلى «ه»، ولا
# شيء آخر في النصّ يُمسّ.  التطبيعُ الكامل مطابقةٌ فقط ولا يصحّ أن يُرى، فلو
# دُفع ناتجُه إلى المطالبة لوصلت الهمزاتُ ممسوحةً؛ وهذا الإصلاحُ وحده يُرى.
_SURFACE_TYPO_VARIANTS = (
    (re.compile(r"[حخ](امع(?:[هة]|ات))(?![ء-ي])"), r"ج\1"),
)


def fold_phrase_variants(text: str) -> str:
    """Rewrite accepted spellings — and proven typos — to the records' form."""
    for pattern, replacement in _PHRASE_VARIANTS + _TYPO_VARIANTS:
        text = pattern.sub(replacement, text)
    return text


def repair_structural_typos(text: str) -> str:
    """Undo a proven keyboard slip in place, keeping the writer's spelling.

    A misspelt *structural* word is not a wrong answer waiting to be caught
    downstream — it is a word that stops meaning anything.  «حامعة» defeated
    the institution recogniser, defeated lexical retrieval, and then reached
    the model as a non-word it dutifully invented a meaning for («مسجد»).  One
    repair at the door leaves every later layer reading Arabic.  Restricted to
    the same rule ``_TYPO_VARIANTS`` proves against the corpus, so it can only
    ever turn a string that appears nowhere into one the records use.
    """
    if not text:
        return text
    for pattern, replacement in _SURFACE_TYPO_VARIANTS:
        text = pattern.sub(replacement, text)
    return text


def normalize_arabic(text: str) -> str:
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    return fold_phrase_variants(text.translate(_FOLD))


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(normalize_arabic(text.lower()))
