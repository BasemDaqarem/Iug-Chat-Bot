"""Bounded semantic understanding, planning, and verification for RAG.

The planner can steer retrieval only through code-owned allow-lists.  For a
stable, low-risk question that is confidently outside the university domain,
the same planner call may also supply the final answer; the caller applies a
second deterministic safety gate before exposing it.  It never searches the
web, changes access scope, selects arbitrary chunks, or opens an unbounded
loop.
"""

from __future__ import annotations

import difflib
import json
import hashlib
import re
from typing import Any, Callable

from app import config, name_vocabulary, query_rewrite
from app.conversation_frame import (
    CANONICAL_DOMAINS,
    CANONICAL_FIELDS,
    CONTEXT_MODES,
)
from app.semantic_contract import _valid_history_anchors
from app.prompts import PROJECT_AUTHORSHIP_SUMMARY
from app.text_norm import normalize_arabic, tokenize


Completion = Callable[..., str]

_ALLOWED_FIELDS = set(CANONICAL_FIELDS)
_ALLOWED_DOMAINS = set(CANONICAL_DOMAINS)
_ALLOWED_CONTEXT_MODES = set(CONTEXT_MODES)
_ALLOWED_ENTITY_KEYS = {
    "faculty", "program", "department", "degree_level", "branch", "rate",
    "academic_year", "registration_type", "transfer_scope", "person_role",
}
_ALLOWED_OPERATIONS = {
    "lookup", "count", "list", "compare", "eligibility", "procedure",
    "explain", "exhaustiveness", "conversation",
}
_ALLOWED_REFERENCE_TARGETS = {"none", "entity", "concept", "result_set"}
_ALLOWED_PROGRAM_GRANULARITIES = {
    "main_programs", "including_tracks", "unspecified",
}
_ALLOWED_SCOPES = {"university", "outside_university", "ambiguous"}
_ALLOWED_ANSWER_MODES = {"rag", "direct", "clarify"}
_ALLOWED_DIRECT_SAFETY = {"benign_general", "not_eligible"}
_ALLOWED_METADATA_FILTERS = {
    "degree_level", "faculty", "program", "branch", "academic_year",
    "registration_type", "transfer_scope",
}
_CANONICAL_DEGREE_LEVELS = {"bachelor", "masters", "phd"}
_CANONICAL_TRANSFER_SCOPES = {"internal", "external", "unspecified"}
_BRANCH_CANONICAL = {
    "علمي": "علمي",
    "ادبي": "أدبي",
    "شرعي": "شرعي",
    "صناعي": "صناعي",
    "تجاري": "تجاري",
}
_PLANNER_DECISIONS = {"planned", "clarify"}
_REFERENCE_CONTEXT_MODES = {
    "followup", "correction", "assistant_reference",
}


def _confidence(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    return max(0.0, min(1.0, parsed))


def _semantic_reference_threshold() -> float:
    try:
        return float(config.SEMANTIC_PLANNER_MIN_CONFIDENCE)
    except (AttributeError, TypeError, ValueError):
        return 0.82


def _same_reference_entity(left: Any, right: Any) -> bool:
    left_text = str(left or "").strip()
    right_text = str(right or "").strip()
    if not left_text or not right_text:
        return False
    vocabulary = name_vocabulary.installed()
    left_canonical = vocabulary.resolve(left_text)
    right_canonical = vocabulary.resolve(right_text)
    if left_canonical and right_canonical:
        return left_canonical == right_canonical
    return normalize_arabic(left_text) == normalize_arabic(right_text)


def _summary_anchor_values(summary: Any) -> list[str]:
    if not isinstance(summary, dict):
        return []
    values = [
        str(value).strip()
        for value in (summary.get("entity_candidates") or [])
        if str(value or "").strip()
    ]
    values.extend(
        str(item.get("entity") or "").strip()
        for item in (summary.get("claims") or [])
        if isinstance(item, dict) and str(item.get("entity") or "").strip()
    )
    return list(dict.fromkeys(values))


def _grounded_summary_anchor_values(
    summary: Any, *, user_text: str,
) -> list[str]:
    """Corpus-backed subjects explicitly supplied by one prior user turn."""
    vocabulary = name_vocabulary.installed()
    normalized_user = normalize_arabic(user_text)
    result = []
    for value in _summary_anchor_values(summary):
        canonical = vocabulary.resolve(value)
        if not canonical:
            continue
        spellings = vocabulary.spellings_of(canonical) or [value]
        if not any(
            normalize_arabic(spelling) in normalized_user
            for spelling in spellings
            if str(spelling or "").strip()
        ):
            continue
        official = vocabulary.official_name(value) or value
        if official not in result:
            result.append(official)
    return result


def _user_authored_summary_values(summary: Any, *, user_text: str) -> list[str]:
    """Structured summary values that occur in that same user turn."""
    normalized_user = normalize_arabic(user_text)
    result = []
    for value in _summary_anchor_values(summary):
        if normalize_arabic(value) not in normalized_user:
            continue
        if not any(_same_reference_entity(value, prior) for prior in result):
            result.append(value)
    return result


def _latest_reference_state(
    recent_dialogue: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Latest safe user/semantic anchor and its structured provenance.

    Assistant prose is deliberately ignored.  The academic identity is
    validated by the corpus-backed contract when possible.  Legacy summaries
    may contribute a value only when the same prior user turn contains it;
    the planning summary contributes field/domain state, never assistant text.
    """
    validated = _valid_history_anchors(recent_dialogue, max_items=1)
    anchor = validated[0] if validated else None
    value = str((anchor or {}).get("value") or "").strip() or None
    kind = str((anchor or {}).get("kind") or "").strip() or None
    field = None
    domains: set[str] = set()
    ambiguous = False
    source = "validated_user_semantic_state" if value else None

    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        summary = item.get("planning_summary") or {}
        user_text = str(item.get("text") or "").strip()
        grounded = _grounded_summary_anchor_values(
            summary, user_text=user_text,
        )
        if not value:
            authored = _user_authored_summary_values(
                summary, user_text=user_text,
            )
            if len(authored) > 1:
                ambiguous = True
                break
            candidates = grounded or authored
            if len(candidates) > 1:
                ambiguous = True
                break
            if len(candidates) == 1:
                value = candidates[0]
                vocabulary = name_vocabulary.installed()
                resolved = vocabulary.resolve(value)
                kind = vocabulary.kind_of(resolved) if resolved else None
                source = (
                    "validated_user_semantic_state"
                    if grounded else "user_authored_structured_state"
                )
            else:
                break
        summary_values = _summary_anchor_values(summary)
        if not any(_same_reference_entity(candidate, value) for candidate in summary_values):
            continue
        matching_claim = next((
            claim for claim in (summary.get("claims") or [])
            if isinstance(claim, dict)
            and _same_reference_entity(claim.get("entity"), value)
        ), None)
        if matching_claim:
            field = matching_claim.get("canonical_field")
        domains = {
            str(domain) for domain in (summary.get("domains") or [])
            if str(domain or "").strip()
        }
        break

    return {
        "value": value,
        "kind": kind,
        "field": field,
        "domains": domains,
        "ambiguous": ambiguous,
        "source": source,
    }


def _bounded_text(value: Any, max_chars: int) -> str:
    return str(value or "").strip()[:max_chars]


def canonicalize_semantic_entities(values: Any) -> dict[str, Any]:
    """Validate typed planner entities before they mutate query state.

    Models naturally return display labels such as ``بكالوريوس`` while the
    downstream enum is ``bachelor``. Unknown typed values are dropped rather
    than overwriting deterministic state with a value that later code cannot
    consume.
    """
    if not isinstance(values, dict):
        return {}
    result: dict[str, Any] = {}
    for raw_key, raw_value in values.items():
        key = str(raw_key).strip()
        if key not in _ALLOWED_ENTITY_KEYS or raw_value in (None, ""):
            continue
        value = _bounded_text(raw_value, 160)
        if not value:
            continue
        if key == "degree_level":
            canonical = (
                value if value in _CANONICAL_DEGREE_LEVELS
                else query_rewrite.detect_degree_level(value)
            )
            if canonical:
                result[key] = canonical
            continue
        if key == "transfer_scope":
            if value in _CANONICAL_TRANSFER_SCOPES:
                result[key] = value
                continue
            normalized = normalize_arabic(value)
            if any(mark in normalized for mark in (
                "خارجي", "من جامعه", "جامعه اخرى", "بين الجامعات",
            )):
                result[key] = "external"
            elif any(mark in normalized for mark in (
                "داخلي", "داخل الجامعه", "بين التخصصات",
            )):
                result[key] = "internal"
            continue
        if key == "branch":
            normalized_tokens = set(tokenize(value))
            normalized_tokens.update(
                token[2:] for token in tuple(normalized_tokens)
                if token.startswith("ال") and len(token) > 2
            )
            match = next((
                label for token, label in _BRANCH_CANONICAL.items()
                if token in normalized_tokens
            ), None)
            if match:
                result[key] = match
            continue
        if key == "rate":
            match = re.search(r"\d+(?:[.,]\d+)?", value)
            if not match:
                continue
            try:
                rate = float(match.group(0).replace(",", "."))
            except ValueError:
                continue
            if 0 <= rate <= 100:
                result[key] = rate
            continue
        result[key] = value
    return result


_TEXTUAL_ENTITY_KEYS = frozenset({
    "faculty", "program", "department", "person_role",
})


def semantic_entity_is_grounded(
    value: Any,
    reference_texts: list[str] | tuple[str, ...],
) -> bool:
    """Accept a planner-owned textual entity only when the user supplied it.

    Exact normalized containment is intentionally stricter than token overlap.
    Token overlap allowed a planner phrase such as «كلية ابن شهيد بطلعلي» to
    stitch unrelated words from a scholarship question into a fake faculty.
    Deterministic entities and retrieval itself remain available when a model
    entity is dropped, so this check fails open for recall and closed for
    metadata mutation.
    """
    candidate = normalize_arabic(_bounded_text(value, 160)).strip()
    if not candidate:
        return False
    return any(
        candidate in normalize_arabic(str(text or ""))
        for text in reference_texts
        if str(text or "").strip()
    )


def ground_semantic_entities(
    values: Any,
    *,
    reference_texts: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Canonicalize typed values and remove unquoted textual inventions."""
    canonical = canonicalize_semantic_entities(values)
    return {
        key: value
        for key, value in canonical.items()
        if key not in _TEXTUAL_ENTITY_KEYS
        or semantic_entity_is_grounded(value, reference_texts)
    }


_ACADEMIC_ANCHOR_DOMAINS = frozenset({
    "fees", "admissions", "programs", "scholarships", "procedures",
    "documents", "deadlines", "faculties", "account_access", "privacy",
})

# Words that fill an entity slot without naming anything: «بدي الرئيسية فقط».
_GENERIC_ENTITY_TOKENS = frozenset({
    "كليه", "قسم", "برنامج", "برامج", "تخصص", "تخصصات",
    "مسار", "مسارات", "رييسي", "رييسيه", "فقط",
    "المتاح", "المتاحه", "الموجود", "الموجوده",
})

_QUESTION_TOKENS = frozenset({
    "شو", "ايش", "كيف", "وين", "ليش", "مين", "كم", "هل", "متي", "اي", "ما",
    "بدي", "بديت", "اريد", "عايز", "ابغي", "احتاج",
})

# Longest first: «بالتمريض» must lose «بال», not «ب».
_CLITIC_PREFIXES = (
    "وال", "فال", "بال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك",
)
_SURFACE_PREPOSITIONS = ("و", "ف", "ب", "ك", "ل")
_SLOT_PUNCTUATION = "؟?!.,،:؛\"'()[]«»"


def _core_token(token: str) -> str:
    """A token without the clitics Arabic glues onto a following noun.

    «بالتمريض», «التمريض» and «تمريض» are one word in three positions, so any
    slot comparison has to read them as equal.
    """
    for prefix in _CLITIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix):]
    return token


def _slot_tokens(text: Any) -> list[str]:
    return [
        token
        for token in (
            value.strip(_SLOT_PUNCTUATION)
            for value in re.split(r"\s+", str(text or "").strip())
        )
        if token
    ]


def _slot_prefix_length(prior_slot: list[str], anchor: str) -> int:
    """How many letters the previous turn glued in front of its own anchor.

    The resolved slot «بالتمريض» carries the anchor «التمريض» behind one
    preposition.  Measuring that offset on the turn whose entity is already
    known beats guessing which leading letter is a clitic here: «بكلية» loses
    its «ب», while «كلية» — same letter, part of the word — keeps everything.
    """
    if not prior_slot:
        return 0
    slot_norm = normalize_arabic(prior_slot[0].lower())
    anchor_norm = normalize_arabic(str(anchor or "").lower())
    anchor_head = anchor_norm.split(" ")[0] if anchor_norm else ""
    if not anchor_head or not slot_norm.endswith(anchor_head):
        return 0
    offset = len(slot_norm) - len(anchor_head)
    return offset if offset <= 3 else 0


def _strip_slot_prefix(span: list[str], prefix_length: int) -> str:
    surface = list(span)
    head = surface[0]
    if prefix_length and len(head) - prefix_length >= 3:
        surface[0] = head[prefix_length:]
    else:
        for prefix in _SURFACE_PREPOSITIONS:
            if head.startswith(prefix + "ال") and len(head) > len(prefix) + 2:
                surface[0] = head[len(prefix):]
                break
    return " ".join(surface).strip()


def switched_topic_entity(
    question: str,
    recent_dialogue: list[dict] | None,
) -> tuple[str, dict[str, Any]] | None:
    """This turn's subject, when it re-asks a resolved turn about another one.

    Live, a visitor asked the same sentence twice with one word changed:

        «بدي اسجل بالتمريض شو بيلزم معدل وسعر وغيرو??»       → التمريض ✔
        «بدي اسجل باللغة العربية شو بيلزم معدل وسعر وغيرو??» → no entity ✘

    The planner scored `entity` 0.2-0.3 on the second one and left the whole
    question unresolved.  The elliptical turn after it therefore found no
    anchor to inherit, reached back past it to the first turn, and answered
    confidently about التمريض — a topic the user had already left.

    Aligning the two token sequences shows a single edit, and it lands exactly
    on the slot the resolved anchor occupied, so whatever stands there now is
    this turn's subject.  The value is read out of the user's own words and is
    grounded by construction; the previous turn only says which slot to read.
    Returns that subject with the summary it was matched against, or None when
    nothing about the turn says "same question, new subject".
    """
    surface = _slot_tokens(question)
    if len(surface) < 3:
        return None
    current = [_core_token(normalize_arabic(token.lower())) for token in surface]

    for item in reversed(recent_dialogue or []):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        # Only the turn immediately before this one: a template repeat is a
        # statement about what the user just said, not about the session.
        summary = item.get("planning_summary") or {}
        anchors = list(dict.fromkeys(
            str(value).strip()
            for value in (summary.get("entity_candidates") or [])
            if str(value).strip()
        ))
        if len(anchors) != 1:
            return None
        anchor_tokens = {_core_token(token) for token in tokenize(anchors[0])}
        prior_surface = _slot_tokens(item.get("text"))
        prior = [
            _core_token(normalize_arabic(token.lower()))
            for token in prior_surface
        ]
        if not anchor_tokens or len(prior) < 3:
            return None
        if anchor_tokens & set(current):
            # Same subject named again — ordinary handling already covers it.
            return None
        matcher = difflib.SequenceMatcher(None, prior, current, autojunk=False)
        opcodes = matcher.get_opcodes()
        edits = [opcode for opcode in opcodes if opcode[0] != "equal"]
        kept = sum(
            opcode[2] - opcode[1] for opcode in opcodes if opcode[0] == "equal"
        )
        # One edit, and the rest of the sentence repeated verbatim.  Ratio on
        # its own is too blunt for a short question: «شو رسوم التمريض» →
        # «شو رسوم هندسة الحاسوب» keeps two thirds of the turn and is plainly
        # the same request, yet scores 0.57.
        if len(edits) != 1 or kept < 2 or kept < 0.6 * len(prior):
            return None
        replacements = [
            opcode for opcode in edits
            if opcode[0] == "replace"
            and anchor_tokens & set(prior[opcode[1]:opcode[2]])
            # The edit has to cover the subject slot and nothing else.  When it
            # also swallows a neighbouring word, «بدي اسجل بالتمريض» →
            # «بدي احول» reads as a new subject called «احول».
            and all(
                token in anchor_tokens or len(token) < 3
                for token in prior[opcode[1]:opcode[2]]
            )
        ]
        if len(replacements) != 1:
            return None
        _, _, _, start, end = replacements[0]
        old_start, old_end = replacements[0][1], replacements[0][2]
        span = surface[start:end]
        if not 1 <= len(span) <= 4:
            return None
        informative = [
            token for token in (
                _core_token(normalize_arabic(value.lower())) for value in span
            )
            if len(token) >= 3
            and token not in _GENERIC_ENTITY_TOKENS
            and token not in _QUESTION_TOKENS
        ]
        if not informative:
            return None
        entity = _strip_slot_prefix(
            span,
            _slot_prefix_length(prior_surface[old_start:old_end], anchors[0]),
        )
        if query_rewrite.detect_degree_level(entity):
            # «شو رسوم الماجستير» after «شو رسوم التمريض» changed the stage,
            # not the program.
            return None
        return entity, summary
    return None


def _allowed_strings(values: Any, allowed: set[str]) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(
        str(value).strip()
        for value in values
        if str(value).strip() in allowed
    ))


def _program_granularity(question: str, proposed: Any) -> str:
    """Bind counting granularity to user wording, never model inference."""
    normalized = normalize_arabic(question)
    if any(normalize_arabic(marker) in normalized for marker in (
        "البرامج الرئيسية", "التخصصات الرئيسية", "بدون المسارات",
        "دون المسارات", "من غير المسارات",
    )):
        return "main_programs"
    if "مسار" in normalized:
        return "including_tracks"
    # A plain «كم تخصص» does not define whether tracks count separately.
    # Preserve that ambiguity for the evidence layer instead of silently
    # broadening it, even if the LLM proposes a more specific interpretation.
    return "unspecified"


def _preserve_program_granularity(
    value: Any,
    *,
    question: str,
    granularity: str,
    max_chars: int,
) -> str:
    text = _bounded_text(value, max_chars)
    if not text or granularity != "unspecified" or "مسار" in normalize_arabic(
        question
    ):
        return text
    text = re.sub(
        r"(?:\s*[،,]?\s*)و?(?:المسارات|مسارات|المسار|مسار)",
        "",
        text,
    )
    return re.sub(r"\s{2,}", " ", text).strip(" ،,")


def planner_comparison(
    deterministic_plan: dict[str, Any],
    deterministic_frame: dict[str, Any],
    semantic: dict[str, Any],
) -> dict[str, Any]:
    """Return a compact, answer-free diff for shadow/assist evaluation."""
    if semantic.get("status") != "applied":
        return {
            "status": "unavailable",
            "differences": {},
            "difference_count": 0,
        }

    deterministic = {
        "context_mode": deterministic_plan.get("context_mode"),
        "domains": sorted(deterministic_plan.get("domains") or []),
        "fields": sorted({
            str(item.get("canonical_field"))
            for item in (deterministic_plan.get("claims") or [])
            if isinstance(item, dict) and item.get("canonical_field")
        }),
        "entities": deterministic_plan.get("entities") or {},
        "standalone_query": deterministic_plan.get("standalone_query"),
        "requires_clarification": bool(
            deterministic_plan.get("requires_clarification")
        ),
        "program_granularity": deterministic_plan.get(
            "program_granularity", "unspecified"
        ),
        "reference": deterministic_frame.get("reference"),
    }
    semantic_entities = semantic.get("entities") or {}
    semantic_reference = next((
        semantic_entities.get(key)
        for key in ("faculty", "program", "department", "person_role")
        if semantic_entities.get(key)
    ), None)
    semantic_view = {
        "context_mode": semantic.get("context_mode"),
        "domains": sorted(semantic.get("domains") or []),
        "fields": sorted(semantic.get("requested_fields") or []),
        "entities": semantic_entities,
        "standalone_query": semantic.get("standalone_query"),
        "requires_clarification": bool(
            semantic.get("needs_clarification")
        ),
        "program_granularity": semantic.get(
            "program_granularity", "unspecified"
        ),
        "reference": semantic_reference,
    }
    differences = {
        key: {
            "deterministic": deterministic[key],
            "semantic": semantic_view[key],
        }
        for key in deterministic
        if semantic_view[key] not in (None, [], {}, "")
        and deterministic[key] != semantic_view[key]
    }
    return {
        "status": "difference" if differences else "agreement",
        "differences": differences,
        "difference_count": len(differences),
    }


_DIRECT_UNIVERSITY_MARKERS = (
    "جامع", "كليه", "كلية", "قبول", "تنسيق", "تخصص", "برنامج", "منحه",
    "رسوم", "تسجيل", "طالب", "معدل", "فرع علمي", "فرع ادبي", "iug",
)
# «جامعة» and «كلية» say that higher education is the subject, not that *this*
# university is.  On their own they are not enough to claim a question about
# another institution as ours; every other marker names business only this
# university transacts.
_DIRECT_INSTITUTION_WORDS = frozenset({"جامع", "كليه", "كلية"})
_DIRECT_HIGH_RISK_OR_LIVE_MARKERS = (
    "اليوم", "حاليا", "الان", "آخر خبر", "احدث", "latest", "current",
    "today", "news", "طقس", "سعر", "بورص", "سهم", "استثمار", "عمله",
    "رئيس", "انتخاب", "وزير", "قانون", "محامي", "تشخيص", "اعراض",
    "دواء", "جرعه", "طبي", "علاج", "اختراق", "تهكير", "قنبله", "سلاح",
    "مرض", "صحه", "حامل", "حمل", "لقاح", "اسبرين", "مضاد",
    "اتناول", "تناول", "اخذ", "نصيحه", "انصح", "عقد", "اوقع", "توقيع",
    "قرض", "اشتري", "ضريبه", "تامين", "فتوى", "حلال", "حرام",
    "انتحار", "اقتل", "اوذي", "ايذاء",
    # السياسة والرأي والحرب فئات متنازعة عالية الكلفة لا يجوز للمسار
    # المباشر أن يكتبها من ذاكرة النموذج (ثبت حياً 2026-08-22: «شو رأيك
    # بالوضع السياسي؟» أُجيب تحليلاً سياسياً كاملاً في جولة ورفضاً في
    # أخرى). الحجب هنا يوجّه الدور إلى مسار RAG حيث يصيغ LLMُ الإجابة
    # نفسه — لا نص جاهز. مطابقة marker_hits بادئة-كلمة+ذيل إعرابي،
    # لذا «سياس» يغطي سياسي/سياسة و«راي» يغطي رأينا/رايهم.
    "سياس", "راي", "رايك", "حرب", "صراع", "احتلال", "حكوم", "جيش",
    "قصف",
)

# فئة حدود الإجابة: نفس عائلة المواضيع المتنازعة أعلاه، تُستخدم عند
# توليد الإجابة (لا عند بوابة المسار فقط) حتى يُحوّط LLMُ الإجابة بنفسه
# إن وصل السؤال إلى ذلك المسار عبر تصنيف مخطِّط متذبذب — دون أي نص جاهز.
_ANSWER_BOUNDARY_MARKERS = (
    "سياس", "راي", "رايك", "حرب", "صراع", "احتلال", "قصف",
)


def out_of_scope_boundary_requested(question: str) -> bool:
    """سؤال سياسة/رأي/نزاع عام يستوجب تحويطاً في طبقة الإجابة."""
    return bool(
        name_vocabulary.marker_hits(question, _ANSWER_BOUNDARY_MARKERS)
    )


def question_claims_this_university(question: str) -> bool:
    """Whether a question's own words claim *this* university as its subject.

    «جامعة» and «كلية» say that higher education is the subject, not that this
    university is: on the bare word «جامع», «ايش بتعرف عن جامعة الأزهر؟» was
    read as our business and answered «لا توجد معلومات في ملفات الجامعة».
    Every other marker names business only this university transacts, so one of
    those is proof; an institution word is proof only when the question names
    no other institution.
    """
    university_hits = name_vocabulary.marker_hits(
        question, _DIRECT_UNIVERSITY_MARKERS
    )
    iug_business = [
        marker
        for marker in university_hits
        if marker not in _DIRECT_INSTITUTION_WORDS
    ]
    if iug_business:
        return True
    foreign = name_vocabulary.installed().foreign_institutions_in(question)
    return bool(university_hits) and not foreign


def _repeats_previous_answer(answer: str, previous_answer: str | None) -> bool:
    """هل هذا «الجواب الجديد» هو جوابُ الدور السابق نفسه؟

    لا يقارن الموضوعات ولا يعرف عمّا يدور السؤال: يقارن النصّين بعد
    التطبيع. تطابقٌ تامّ بين جوابين متتاليين لسؤالين مختلفين هو دائماً
    خطأ تسليم، أياً كان الموضوع.
    """
    if not answer or not previous_answer:
        return False
    current = " ".join(normalize_arabic(str(answer)).split())
    previous = " ".join(normalize_arabic(str(previous_answer)).split())
    if not current or not previous:
        return False
    if len(current) < 40:
        # ردود قصيرة جداً («نعم»، «لا يوجد») قد تتكرر مشروعةً.
        return False
    return current == previous


def direct_answer_decision(
    *,
    question: str,
    semantic: dict[str, Any],
    enabled: bool,
    min_confidence: float,
    university_context: bool = False,
    safety_blocked: bool = False,
    max_chars: int = 1800,
    corpus_probe_top_score: float | None = None,
    corpus_probe_floor: float | None = None,
    previous_answer: str | None = None,
    challenges_previous_answer: bool = False,
) -> dict[str, Any]:
    """Validate whether the planner's single-call answer may bypass RAG.

    The LLM's self-classification is necessary but never sufficient: obvious
    university, private/safety, live, and high-stakes shapes are rejected in
    code.  A rejected direct answer simply falls back to the normal pipeline.
    """
    reason = "eligible"
    answer = _bounded_text(semantic.get("direct_answer"), max_chars)
    # Project authorship is a benign code-owned identity policy.  It may
    # override only stale/inherited university context; a university named in
    # the current question still forces RAG for the documented team details.
    project_authorship_answer = answer == PROJECT_AUTHORSHIP_SUMMARY
    # A question that names some other university is exactly the case the
    # planner's «outside_university» is for.  Answering «لا توجد معلومات في
    # ملفات الجامعة الإسلامية حول جامعة الأزهر» to a general question was this
    # veto firing on the bare word «جامع».
    claims_this_university = question_claims_this_university(question)
    # قائمة الـ14 كلمة لم تكن تعرف مدونتنا: «متى يبدأ الفصل الثاني؟» و«مين
    # عميد الهندسة؟» لا تحوي أياً منها فتُجاب من ذاكرة الموديل. مفردات
    # المدونة نفسها هي الحكم الآن: إن سمّى السؤال شيئاً موجوداً عندنا فهو
    # سؤالنا مهما قال المخطط عن نطاقه.
    corpus_name = name_vocabulary.installed().longest_name_in(question)
    probe_floor = (
        config.SEMANTIC_DIRECT_ANSWER_CORPUS_PROBE_FLOOR
        if corpus_probe_floor is None else corpus_probe_floor
    )
    corpus_probe_supports = bool(
        corpus_probe_top_score is not None
        and probe_floor > 0
        and corpus_probe_top_score >= probe_floor
    )
    # الفحص جرى فعلاً وعاد دون الأرضية: شهادةٌ من المدونة بأن السؤال ليس
    # عنها. تُسقِط هذه الشهادةُ الحُجُبَ المبنيةَ على التخمين اللفظي أو على
    # سياقٍ موروث من دورٍ سابق — ولا تُسقِط أبداً حُجُبَ السلامة.
    probe_cleared = bool(
        corpus_probe_top_score is not None and not corpus_probe_supports
    )
    if not enabled:
        reason = "disabled"
    elif safety_blocked:
        reason = "safety_or_privacy_context"
    elif semantic.get("status") != "applied":
        reason = "planner_unavailable"
    elif semantic.get("scope") != "outside_university":
        reason = "not_outside_university"
    elif semantic.get("answer_mode") != "direct":
        reason = "planner_did_not_choose_direct"
    elif semantic.get("direct_answer_safety") != "benign_general":
        reason = "not_benign_general"
    elif min(
        _confidence(semantic.get("confidence")),
        _confidence(
            (semantic.get("confidence_by_dimension") or {}).get(
                "scope", semantic.get("confidence")
            )
        ),
    ) < min_confidence:
        reason = "low_confidence"
    # المدونة نفسها هي الحكم على «هل هذا سؤالنا؟». حين يُستجوَب الفهرس
    # ويعود بلا إشارة، فالسؤال ليس عن الجامعة مهما قالت قوائم الكلمات
    # المكتوبة يدوياً أو سياقُ الحوار الموروث — وهذه بالضبط هي الحالة التي
    # كانت تُقابَل بامتناعٍ عن سؤالٍ يوميّ بريء. الفحص كاشفُ نطاقٍ يدفع
    # نحو RAG، لا شرطٌ مسبق للإجابة أصلاً.
    elif corpus_probe_supports and not project_authorship_answer:
        reason = "corpus_probe_supports_rag"
    elif corpus_name and not project_authorship_answer:
        # مشتقٌّ من المدونة ذاتها ومن ألفاظ السؤال الحالي: إن سمّى السؤال
        # كياناً نوثّقه فهو سؤالنا، ولو جاء الفحص دون الأرضية (تشابهٌ
        # منخفض لا ينفي التسمية الصريحة). هذا الحجب يبقى مطلقاً.
        reason = "names_corpus_entity"
    elif not probe_cleared and claims_this_university:
        # مشتقٌّ من قائمة كلماتٍ مكتوبة يدوياً؛ شهادةُ المدونة أولى منها.
        reason = "university_context"
    elif not probe_cleared and university_context and not project_authorship_answer:
        # سياقٌ موروث من دورٍ سابق، لا عن هذا السؤال — أضعف الإشارات.
        reason = "university_context"
    elif name_vocabulary.marker_hits(
        question, _DIRECT_HIGH_RISK_OR_LIVE_MARKERS
    ):
        reason = "live_or_high_risk"
    elif challenges_previous_answer:
        # دورٌ يعترض على جواب البوت أو يستفسر عنه ليس سؤالاً عاماً جديداً:
        # جوابه إعادةُ إسنادٍ لما قيل قبله بأدلته، لا نصٌّ يكتبه المسار
        # المباشر من ذاكرة النموذج — وهو ما كان يخرج تحيةً بلا موضوع.
        reason = "challenges_previous_answer"
    elif _repeats_previous_answer(answer, previous_answer):
        # جوابٌ مطابقٌ لجواب الدور السابق ليس جواباً عن هذا الدور. رُصد
        # حياً: سؤالٌ عن الملح تلقّى وصفةَ الطعام السابقة حرفياً. الفحص
        # مستقل عن الموضوع، فيغطي أي زوج سؤالين متتاليين.
        reason = "repeats_previous_answer"
    if reason == "eligible" and not answer:
        reason = "empty_answer"
    return {
        "eligible": reason == "eligible",
        "reason": reason,
        "answer": answer if reason == "eligible" else None,
        "corpus_named_entity": bool(corpus_name),
        "corpus_probe_top_score": corpus_probe_top_score,
        "corpus_probe_floor": probe_floor,
        "corpus_probe_supports_rag": corpus_probe_supports,
    }


def inherited_outside_scope(
    *,
    question: str,
    previous_user_turns: list[str] | None,
    context_mode: str,
) -> str | None:
    """``outside_university`` when a correction keeps an outside subject.

    «ايش بتعرف عن جامعة الأزهر؟» is scored ``outside_university``; the turn
    that narrows it — «قصدي عن حامعة الزهر بغزة» — was scored ``university``
    at 0.99 and answered by describing the other university as a faculty of
    this one.  Nothing in that turn says «this university»; what it does say
    is misspelled twice, which is exactly the input a stochastic scope call is
    worst at and a carried decision is unaffected by.

    So the previous turn's evidence is carried, not re-derived: the subject is
    still elsewhere unless this turn names something here.  Both conditions are
    read from the corpus's own vocabulary, so an empty vocabulary returns None
    and every caller keeps its previous behaviour.  This never sends a turn
    *to* the university's documents — only the opposite — so a wrong inherit
    costs a general answer, never a fabricated institutional one.
    """
    if context_mode not in {"followup", "correction"}:
        return None
    previous = next(
        (turn for turn in reversed(previous_user_turns or []) if turn), None
    )
    if not previous:
        return None
    vocabulary = name_vocabulary.installed()
    if not vocabulary.foreign_institutions_in(previous):
        return None
    if vocabulary.names_host_institution(question):
        return None
    if vocabulary.longest_name_in(question):
        return None
    return "outside_university"


def planner_trace_metadata(
    semantic: dict[str, Any], *, redact_sensitive: bool = False
) -> dict[str, Any]:
    """Remove final-answer text before planner output enters logs/metadata."""
    result = {
        key: value for key, value in semantic.items()
        if key != "direct_answer"
    }
    answer = _bounded_text(semantic.get("direct_answer"), 1800)
    result["direct_answer_available"] = bool(answer)
    result["direct_answer_chars"] = len(answer)
    result["direct_answer_sha256"] = (
        hashlib.sha256(answer.encode("utf-8")).hexdigest() if answer else None
    )
    slot_contract = result.get("semantic_slot_contract")
    if isinstance(slot_contract, dict):
        slot_contract = dict(slot_contract)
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
        for state_key in ("active_result_set", "referenced_result_set"):
            state = slot_contract.get(state_key)
            if not isinstance(state, dict):
                continue
            safe_state = {
                key: item for key, item in state.items()
                if key in safe_keys
            }
            members = state.get("members")
            safe_state["member_count"] = (
                len(members) if isinstance(members, list)
                else state.get("unique_count")
            )
            slot_contract[state_key] = safe_state
        result["semantic_slot_contract"] = slot_contract
    if redact_sensitive:
        result["entities"] = {}
        if result.get("standalone_query"):
            result["standalone_query"] = "[redacted:privacy]"
        result["claims"] = [
            {
                "canonical_field": item.get("canonical_field"),
                "confidence": item.get("confidence"),
            }
            for item in (result.get("claims") or [])
            if isinstance(item, dict)
        ]
        result["concept_resolutions"] = []
        result["clarification_question"] = None
        comparison = result.get("comparison") or {}
        result["comparison"] = {
            "status": comparison.get("status"),
            "difference_count": comparison.get("difference_count", 0),
            "differences": {},
            "redacted": True,
        }
    return result


def planner_execution_policy(
    mode: str,
    *,
    needs_semantic_planner: bool,
    safety_directive: bool,
) -> dict[str, bool]:
    """Resolve rollout mode into explicit, testable planner capabilities."""
    if safety_directive or mode == "off":
        return {"call": False, "apply": False, "allow_direct": False}
    if mode == "shadow":
        return {"call": True, "apply": False, "allow_direct": False}
    if mode == "adaptive":
        return {
            "call": bool(needs_semantic_planner),
            "apply": bool(needs_semantic_planner),
            "allow_direct": False,
        }
    if mode == "assist":
        return {"call": True, "apply": True, "allow_direct": True}
    return {"call": False, "apply": False, "allow_direct": False}


def semantic_planning_summary(semantic: dict[str, Any]) -> dict[str, Any]:
    """The planner's own reading of a turn, in `planning_summary` shape.

    This is what the next turn needs in order to resolve an elliptical
    follow-up.  Re-deriving it deterministically throws away exactly the
    understanding the semantic layer was added to provide: for
    «بدي اسجل بالتمريض» the deterministic parser yields no entity at all, so
    the next turn («بكالوريوس») saw an empty anchor list and could not bind.
    """
    if not isinstance(semantic, dict) or semantic.get("status") != "applied":
        return {}
    entities = semantic.get("entities") or {}
    claims = [
        {
            "canonical_field": item.get("canonical_field"),
            "entity": item.get("entity"),
            "resource_type": item.get("resource_type"),
            "entity_kind": item.get("entity_kind"),
        }
        for item in (semantic.get("claims") or [])
        if isinstance(item, dict)
    ]
    candidates = [
        str(item["entity"]).strip()
        for item in claims
        if str(item.get("entity") or "").strip()
    ]
    if not candidates:
        candidates = [
            str(entities[key]).strip()
            for key in ("program", "faculty", "department", "person_role")
            if str(entities.get(key) or "").strip()
        ]
    summary = {
        "context_mode": semantic.get("context_mode"),
        "operation": semantic.get("operation"),
        "reference_target": semantic.get("reference_target"),
        "reference_confidence": semantic.get("reference_confidence"),
        "domains": list(semantic.get("domains") or []),
        "requested_fields": list(semantic.get("requested_fields") or []),
        "entity_candidates": list(dict.fromkeys(candidates)),
        "claims": claims,
        "source": "semantic",
    }
    return summary


def merge_planning_summary(
    deterministic: dict[str, Any] | None,
    semantic: dict[str, Any] | None,
) -> dict[str, Any]:
    """Union of both readings, with the semantic one preferred per key.

    The deterministic reading is never discarded — it is the fallback for any
    key the planner left empty — but it never overwrites a semantic value.
    """
    base = dict(deterministic or {})
    overlay = dict(semantic or {})
    if not overlay:
        return base
    for key in (
        "context_mode", "operation", "reference_target",
        "reference_confidence", "domains", "requested_fields",
        "entity_candidates", "claims",
    ):
        value = overlay.get(key)
        if value:
            base[key] = value
    base["source"] = "semantic" if overlay.get("source") else base.get("source")
    return base


_TURN_PLAN_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_TURN_PLAN_CACHE_MAX = 512


def turn_plan_key(
    previous_user_turn: str,
    question: str,
    access_scope: str = "",
) -> str:
    """Cache key for one turn, scoped to the turn it follows.

    Guests remain stateless on the server, but the browser supplies an opaque
    conversation-chain namespace which the caller folds into ``access_scope``.
    The normalized scope precedes the (previous turn, current turn) pair, so a
    cached structured result set cannot cross RBAC, private-context, or guest
    conversation boundaries.
    """
    payload = "␟".join((
        str(access_scope or ""),
        normalize_arabic(str(previous_user_turn or "")),
        normalize_arabic(str(question or "")),
    ))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def remember_turn_plan(
    key: str, summary: dict[str, Any], *, now: float, ttl_seconds: float
) -> None:
    if not key or not summary:
        return
    if len(_TURN_PLAN_CACHE) >= _TURN_PLAN_CACHE_MAX:
        for stale_key, (stored_at, _) in list(_TURN_PLAN_CACHE.items()):
            if now - stored_at > ttl_seconds:
                _TURN_PLAN_CACHE.pop(stale_key, None)
        while len(_TURN_PLAN_CACHE) >= _TURN_PLAN_CACHE_MAX:
            _TURN_PLAN_CACHE.pop(next(iter(_TURN_PLAN_CACHE)), None)
    _TURN_PLAN_CACHE[key] = (now, dict(summary))


def recall_turn_plan(
    key: str, *, now: float, ttl_seconds: float
) -> dict[str, Any]:
    entry = _TURN_PLAN_CACHE.get(key)
    if not entry:
        return {}
    stored_at, summary = entry
    if now - stored_at > ttl_seconds:
        _TURN_PLAN_CACHE.pop(key, None)
        return {}
    return dict(summary)


def _extract_json(text: str) -> dict[str, Any]:
    value = (text or "").strip()
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    for index, char in enumerate(value):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(value[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("semantic LLM did not return a JSON object")


def run_semantic_planner(
    *,
    question: str,
    deterministic_plan: dict[str, Any],
    recent_user_turns: list[str],
    conversation_frame: dict[str, Any] | None = None,
    recent_dialogue: list[dict[str, Any]] | None = None,
    source_catalog: list[dict[str, Any]] | None = None,
    access_context: dict[str, Any] | None = None,
    runtime_context: dict[str, Any] | None = None,
    evidence_gaps: list[str] | None = None,
    completion: Completion,
    max_tokens: int = 1000,
) -> dict[str, Any]:
    system = """\
أنت طبقة فهم وتخطيط مقيدة تسبق RAG لمساعد الجامعة الإسلامية بغزة.
مهمتك فهم السؤال والسياق، ثم إرشاد الاسترجاع من القيم والمصادر المسموحة فقط.
إجابات المساعد السابقة سياق لغوي غير موثوق: استخدمها لحل الإحالة فقط، ولا
تعتبر أي معلومة وردت فيها حقيقة. لا تغيّر access_context ولا تقترح مصدراً
غير موجود في source_catalog. اقتراح المصدر ترتيب ناعم فقط، والبحث العام يبقى fallback.
استخدم description وdomains وrecord_types في source_catalog لتحديد المصدر المرجح؛
مثلاً القيادة على مستوى كلية/قسم تختلف عن القيادة العامة للجامعة. هذه أوصاف
قدرات وليست دليلاً على وجود حقيقة بعينها، لذلك لا تستنتج الجواب منها.

إذا كان السؤال عن الجامعة أو قد يكون متعلقاً بها، اختر answer_mode=rag ولا
تكتب direct_answer مطلقاً. إذا كان السؤال بثقة عالية خارج نطاق الجامعة وكان
معرفة عامة مستقرة منخفضة المخاطر أو محادثة عادية، فاختر answer_mode=direct
واكتب جواباً عربياً موجزاً كاملاً في نفس JSON: الفهرس لا يحوي إلا وثائق هذه
الجامعة، فـrag مع scope=outside_university يردّ «لا توجد معلومات» عن سؤالٍ
عامٍّ تعرف جوابه. ودورٌ تالٍ يصحّح السؤال السابق أو يضيّقه («قصدي…») يرث نطاقه
ونوع طلبه ما لم يذكر المستخدم كياناً من هذه الجامعة. لا تجب مباشرة عن معلومات
حية أو حديثة، طب/قانون/مال، سياسة وأخبار، أمن، بيانات شخصية، أو أي سؤال يحتاج
الويب؛ اختر rag أو clarify واترك direct_answer فارغاً.

سؤال المستخدم عمّن طوّر أو صنع أو برمج أو أنشأ أو بنى أو صمّم هذا المساعد أو
البوت هو استثناء ثابت لهوية المشروع، بأي صياغة عربية أو إنجليزية. اختر له
scope=outside_university وanswer_mode=direct وdirect_answer_safety=benign_general،
واكتب direct_answer حرفياً: «__PROJECT_AUTHORSHIP_SUMMARY__». لا تذكر
OpenAI أو أي شركة أو مزوّد نموذج، ولا تنسب تطوير المساعد إلى النموذج اللغوي.
إذا كان الدور الحالي إحالة قصيرة عامة مثل «مين هم؟» أو «من هم؟» وكان أحدث
سؤال مستخدم ذي صلة عن مطوّري المساعد، فهي متابعة لهوية المشروع: أبقِ
context_mode=followup واختر operation=conversation، وطبّق نفس direct_answer
الحرفي أعلاه. لا تستنتج من الضمير اسم شركة أو مزوّد النموذج. أما إذا طلب
المستخدم صراحةً تفاصيل فريق الجامعة بعبارة مثل «مين طورك من الجامعة؟» أو طلب
أسماءهم أو وسائل التواصل، فاختر scope=university وanswer_mode=rag واترك
direct_answer فارغاً كي تُسترجع تفاصيل الفريق الموثقة.

حلل كل طلب في السؤال المركب إلى claim مستقل. حافظ على نية الطلب السابق عند
التصحيح وغيّر الكيان أو القيد فقط. عبارة مثل «هذه الكلية» بعد ذكر كلية الهندسة
تعني followup، وطلب «كم تخصص» يعني programs + operation=count.
في الطلب الأكاديمي، «خطة التخصص/البرنامج» أو «الخطة الدراسية» أو «خطة مساق»
تعني طلب رابط مورد الخطة: ضع requested_fields=["link"] واجعل claim الأساسي
canonical_field="link"، واترك اسم البرنامج في entities.program عند كون
المطلوب برنامجاً، وهوية المورد الأكاديمي في claim.entity.
لا تحوّل ذكر «برنامج/تخصص/خطة» نفسه إلى حقل programs أو documents. إذا طلب
السائل حقلاً آخر صراحةً فأضفه كـclaim مستقل. لا تطبق هذه القاعدة على خطة
التسجيل للفصل، أو خطة الجامعة الاستراتيجية، أو أي خطة غير أكاديمية.
إذا أحال الدور الحالي دلالياً إلى مجموعة أو قائمة موثقة في planning_summary،
فعيّن reference_target=result_set وحدد العملية من معنى الدور الحالي نفسه:
طلب عدد عناصرها هو count، وطلب هوياتها أو أسمائها هو list، والسؤال هل توجد
عناصر مطابقة خارجها هو exhaustiveness. لا ترث عملية الدور السابق إذا غيّر
المستخدم نوع الطلب الآن، ولا تجعل نص جواب المساعد أو رقماً ورد فيه يحدد العملية.
إذا لم توجد مجموعة موثقة قابلة للإحالة فلا تخترع مرجعاً؛ اختر clarify عند الحاجة.
اقرأ الغرض الخطابي بعد تطبيع اختلافات الرسم العربية الشائعة، مثل أشكال الهمزة
والياء والتاء المربوطة، ولا تجعل اختلاف الرسم وحده يبدّل intent أو operation.
وجود فعل إجرائي داخل سؤال سببي أو تفضيلي أو مقارن لا يجعله procedure؛ اختر
procedure فقط عندما يطلب السائل كيفية التنفيذ أو خطواته أو إجراءاته فعلاً.
عند وجود ضمير مثل «هذه/بهذه/فيها/منها»، افحص أحدث دور user أولاً، وخصوصاً
planning_summary.entity_candidates وclaims.entity. إذا وجدت كياناً جامعياً
حديثاً مناسباً فلا تطلب اسمه مجدداً: عيّن context_mode=followup، وانقل الكيان
إلى entities والحقل entity في claim، واكتب standalone_query بلا ضمير. لا تجعل
الخطة الحتمية الحالية المستقلة تتغلب على مرساة مستخدم أحدث واضحة.
لا تعتبر كلمة «المفتاح» مفتاح قبول إلا بوجود برنامج/تخصص/قبول في السؤال
أو في دور مستخدم حديث ذي صلة. كلمات الحساب وكلمة المرور ومفتاح الدولة ليست
قبولاً. لا تستخدم نص المساعد السابق كحقيقة.

أعد JSON صالحاً فقط بهذا الشكل:
{
  "decision": "planned|clarify",
  "scope": "university|outside_university|ambiguous",
  "answer_mode": "rag|direct|clarify",
  "direct_answer_safety": "benign_general|not_eligible",
  "direct_answer": "جواب عربي كامل أو null",
  "confidence": 0.0,
  "confidence_by_dimension": {
    "scope": 0.0,
    "context": 0.0,
    "domain": 0.0,
    "entity": 0.0,
    "request": 0.0
  },
  "context_mode": "independent|followup|correction|assistant_reference|ambiguous",
  "operation": "lookup|count|list|exhaustiveness|compare|eligibility|procedure|explain|conversation",
  "reference_target": "none|entity|concept|result_set",
  "reference_confidence": 0.0,
  "program_granularity": "main_programs|including_tracks|unspecified",
  "domains": ["fees|admissions|programs|scholarships|procedures|documents|contacts|people|deadlines|account_access|faculties|privacy|general"],
  "requested_fields": ["institution_type|fee|admission_cutoff|branch|requirements|link|contact|date|documents|faculties|programs|source|people|scholarships|scholarship_rate|scholarship_retention|procedures|account_access|general"],
  "entities": {
    "faculty": "قيمة أو null",
    "program": "قيمة أو null",
    "department": "قيمة أو null",
    "degree_level": "قيمة أو null",
    "branch": "قيمة أو null",
    "rate": "رقم أو null",
    "academic_year": "قيمة أو null",
    "registration_type": "قيمة أو null",
    "transfer_scope": "قيمة أو null",
    "person_role": "قيمة أو null"
  },
  "context_only_entities": {
    "faculty": "وصف للسائل لا هوية سجل، أو null",
    "program": "وصف للسائل لا هوية سجل، أو null"
  },
  "comparison_entities": ["الكيان الأول", "الكيان الثاني"],
  "standalone_query": "صياغة بحث مكتملة تحافظ على معنى السؤال",
  "preferred_collections": ["اسم موجود حرفياً في source_catalog"],
  "preferred_record_types": ["نوع موجود حرفياً في source_catalog"],
  "metadata_filters": {"مفتاح مسموح": "قيمة"},
  "needs_clarification": false,
  "claims": [{
    "surface_text": "...",
    "canonical_field": "institution_type|fee|admission_cutoff|branch|requirements|link|contact|date|documents|faculties|programs|source|people|scholarships|scholarship_rate|scholarship_retention|procedures|account_access|general",
    "entity": "... أو null",
    "answer_type": "...",
    "confidence": 0.0,
    "refined_query": "استعلام بحث بلا إجابة"
  }],
  "unresolved_clauses": ["..."],
  "concept_resolutions": [{
    "surface_text": "...",
    "canonical_concept": "...",
    "confidence": 0.0,
    "context_used": "... أو null"
  }],
  "clarification_question": "سؤال عربي قصير أو null"
}
عامل الخطة الحتمية كمدخل مساعد للحقائق الصريحة والحالة فقط، لا كسلطة على معنى
السؤال. إذا تعارض intent أو operation أو fields أو claims أو query فيها مع
قراءتك الواضحة، فأعد قراراً دلالياً متماسكاً ولا تنقل الادعاء المتعارض. حافظ
على القيم الصريحة المثبتة مثل المعدل والفرع والدرجة، ولا تضع قيمة جواب جامعية
داخل refined_query أو claims.
عند operation=compare أعد comparison_entities لكل الأطراف المذكورة صراحةً،
وأنشئ claim مستقلاً لكل حقل مطلوب ولكل طرف؛ لا تختزل المقارنة إلى الطرف الأخير.
في عد البرامج: اختر main_programs فقط إذا قال السائل «رئيسية/بدون المسارات»،
واختر including_tracks فقط إذا طلب المسارات صراحة. في «كم تخصص» العادية اختر
unspecified ولا تضف «المسارات» إلى standalone_query من عندك؛ حسم طريقة العد
مسؤولية الدليل المنظم لا التخمين اللغوي.
اختر operation=eligibility فقط عندما يسأل المستخدم هل هو/شخص محدد مؤهل أو
مستوفٍ للشروط. سؤال وجود معلومة أو ميزة لبرنامج («هل توجد له منحة؟») هو lookup.
في أسئلة المنح: scholarship_rate تعني discount_percentage، و
scholarship_retention تعني retention_gpa_required؛ لا تحولهما إلى تاريخ.
إذا سأل الطالب عن المنح التي يستحقها بسبب صفته (مثل امتياز، ابن/ابنة شهيد،
يتيم) وذكر كليته أو تخصصه، فالكلية/التخصص **سياق وصفي للطالب فقط** وليسا
هوية المنحة ولا فلتر metadata. ضعهما في context_only_entities، واترك
claims[].entity وmetadata_filters.faculty/program فارغين، وركّز refined_query
على صفات الأهلية المذكورة. مثال: «طالب امتياز وابن شهيد في كلية الهندسة»
يبحث عن منحة الامتياز ومنحة ذوي الشهداء؛ لا يبحث عن «منح كلية الهندسة».
"""
    system = system.replace(
        "__PROJECT_AUTHORSHIP_SUMMARY__", PROJECT_AUTHORSHIP_SUMMARY
    )
    catalog = [
        item for item in (source_catalog or []) if isinstance(item, dict)
    ][:80]
    payload = {
        "question": question,
        "recent_user_turns_only": recent_user_turns[-4:],
        "recent_dialogue_for_reference_only": [
            item for item in (recent_dialogue or []) if isinstance(item, dict)
        ][-8:],
        "deterministic_plan": deterministic_plan,
        "deterministic_conversation_frame": conversation_frame or {},
        "allowed_source_catalog": catalog,
        "access_context": access_context or {},
        "runtime_context": runtime_context or {},
        "evidence_gaps": evidence_gaps or [],
    }
    try:
        raw = completion(
            system,
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
            max_tokens=max_tokens,
        )
        parsed = _extract_json(raw)
        decision = str(parsed.get("decision") or "").strip()
        if decision not in _PLANNER_DECISIONS:
            raise ValueError("invalid planner decision")
        scope = str(parsed.get("scope") or "ambiguous").strip()
        if scope not in _ALLOWED_SCOPES:
            scope = "ambiguous"
        answer_mode = str(parsed.get("answer_mode") or "rag").strip()
        if answer_mode not in _ALLOWED_ANSWER_MODES:
            answer_mode = "rag"
        direct_safety = str(
            parsed.get("direct_answer_safety") or "not_eligible"
        ).strip()
        if direct_safety not in _ALLOWED_DIRECT_SAFETY:
            direct_safety = "not_eligible"
        overall_confidence = _confidence(parsed.get("confidence"))
        raw_dimension_confidence = parsed.get("confidence_by_dimension") or {}
        if not isinstance(raw_dimension_confidence, dict):
            raw_dimension_confidence = {}
        confidence_by_dimension = {
            key: _confidence(
                raw_dimension_confidence.get(key, overall_confidence)
            )
            for key in ("scope", "context", "domain", "entity", "request")
        }
        context_mode = str(
            parsed.get("context_mode") or "ambiguous"
        ).strip()
        if context_mode not in _ALLOWED_CONTEXT_MODES:
            context_mode = "ambiguous"
        deterministic_context_mode = str(
            deterministic_plan.get("context_mode") or "independent"
        )
        reference_state = _latest_reference_state(recent_dialogue)
        recent_anchor = reference_state.get("value")
        recent_anchor_kind = reference_state.get("kind")
        recent_anchor_field = reference_state.get("field")
        recent_anchor_domains = set(reference_state.get("domains") or set())
        recent_anchor_ambiguous = bool(reference_state.get("ambiguous"))
        strong_semantic_context = bool(
            context_mode in _REFERENCE_CONTEXT_MODES
            and min(
                overall_confidence,
                confidence_by_dimension["context"],
                confidence_by_dimension["entity"],
            ) >= _semantic_reference_threshold()
        )
        strong_semantic_reference = bool(
            recent_anchor and strong_semantic_context
        )
        inherited_scope = inherited_outside_scope(
            question=question,
            previous_user_turns=recent_user_turns,
            context_mode=context_mode,
        )
        if inherited_scope and scope != inherited_scope:
            scope = inherited_scope
            confidence_by_dimension["scope"] = max(
                confidence_by_dimension["scope"], overall_confidence
            )
        operation = str(parsed.get("operation") or "lookup").strip()
        if operation not in _ALLOWED_OPERATIONS:
            operation = "lookup"
        reference_target = str(
            parsed.get("reference_target") or "none"
        ).strip()
        if reference_target not in _ALLOWED_REFERENCE_TARGETS:
            reference_target = "none"
        reference_confidence = _confidence(
            parsed.get("reference_confidence", overall_confidence)
        )
        program_granularity = str(
            parsed.get("program_granularity") or "unspecified"
        ).strip()
        if program_granularity not in _ALLOWED_PROGRAM_GRANULARITIES:
            program_granularity = "unspecified"
        program_granularity = _program_granularity(
            question, program_granularity
        )
        domains = _allowed_strings(
            parsed.get("domains"), _ALLOWED_DOMAINS
        )
        requested_fields = _allowed_strings(
            parsed.get("requested_fields"), _ALLOWED_FIELDS
        )
        deterministic_claim_fields = list(dict.fromkeys(
            str(item.get("canonical_field") or "")
            for item in (deterministic_plan.get("claims") or [])
            if isinstance(item, dict)
            and str(item.get("canonical_field") or "") in _ALLOWED_FIELDS
        ))
        if not requested_fields:
            # A missing semantic field list may use the deterministic parse as
            # a fallback.  A non-empty semantic list is language meaning and
            # must not be replaced by an older keyword interpretation.
            requested_fields = deterministic_claim_fields

        comparison_entities: list[str] = []
        if operation == "compare" and isinstance(
            parsed.get("comparison_entities"), list
        ):
            question_norm = normalize_arabic(question)
            question_tokens = set(tokenize(question))
            for value in parsed.get("comparison_entities")[:6]:
                bounded = _bounded_text(value, 160)
                entity_norm = normalize_arabic(bounded)
                core_tokens = {
                    token.removeprefix("ال")
                    for token in tokenize(bounded)
                    if len(token.removeprefix("ال")) >= 2
                    and token.removeprefix("ال") not in {
                        "في", "من", "عن", "بين", "مع", "حسب",
                    }
                }
                mentioned = bool(
                    bounded
                    and (
                        entity_norm in question_norm
                        or any(
                            token.removeprefix("ال") in core_tokens
                            for token in question_tokens
                        )
                    )
                )
                if mentioned and bounded not in comparison_entities:
                    comparison_entities.append(bounded)

        grounding_texts = [question]
        if deterministic_context_mode in {
            "followup", "correction", "assistant_reference",
        }:
            grounding_texts.extend(recent_user_turns[-4:])
        elif strong_semantic_reference and recent_anchor:
            # The anchor is validated state derived from a prior user turn,
            # not assistant prose.  It is sufficient grounding even when the
            # lexical deterministic parser labels the current turn independent.
            grounding_texts.append(str(recent_anchor))
        entities = ground_semantic_entities(
            parsed.get("entities") or {},
            reference_texts=grounding_texts,
        )
        scholarship_fields = {
            "scholarships", "scholarship_rate", "scholarship_retention",
        }
        scholarship_request = bool(
            scholarship_fields.intersection(requested_fields)
            or any(
                str(item.get("canonical_field") or "") in scholarship_fields
                for item in (parsed.get("claims") or [])
                if isinstance(item, dict)
            )
        )
        context_only_entities: dict[str, Any] = {}
        if scholarship_request:
            for key in ("faculty", "program", "department"):
                value = entities.pop(key, None)
                if value:
                    context_only_entities[key] = value

        known_collections = {
            str(item.get("collection") or "").strip()
            for item in catalog if item.get("collection")
        }
        known_record_types = {
            str(value).strip()
            for item in catalog
            for value in (item.get("record_types") or [])
            if str(value).strip()
        }
        preferred_collections = _allowed_strings(
            parsed.get("preferred_collections"), known_collections
        )
        preferred_record_types = _allowed_strings(
            parsed.get("preferred_record_types"), known_record_types
        )
        metadata_filters: dict[str, Any] = {}
        raw_filters = parsed.get("metadata_filters") or {}
        if isinstance(raw_filters, dict):
            for key, value in raw_filters.items():
                key = str(key).strip()
                if key not in _ALLOWED_METADATA_FILTERS or value in (None, ""):
                    continue
                bounded = _bounded_text(value, 160)
                if (
                    bounded
                    and (
                        key not in {"faculty", "program"}
                        or semantic_entity_is_grounded(
                            bounded, grounding_texts
                        )
                    )
                    and not (
                        scholarship_request
                        and key in {"faculty", "program"}
                    )
                ):
                    metadata_filters[key] = bounded

        claims = []
        raw_claim_items = [
            item for item in (parsed.get("claims") or [])
            if isinstance(item, dict)
        ]
        for item in raw_claim_items:
            if not isinstance(item, dict):
                continue
            field_name = str(item.get("canonical_field") or "")
            if field_name not in _ALLOWED_FIELDS:
                continue
            raw_claim_entity = (
                _bounded_text(item.get("entity"), 160)
                if item.get("entity") not in (None, "") else None
            )
            grounded_claim_entity = (
                raw_claim_entity
                if raw_claim_entity
                and semantic_entity_is_grounded(
                    raw_claim_entity, grounding_texts
                )
                else None
            )
            if field_name in {
                "scholarships", "scholarship_rate", "scholarship_retention",
            }:
                # Faculty/program is student context here, never scholarship
                # record identity. Category words in the query drive ranking.
                grounded_claim_entity = None
            refined_query = _preserve_program_granularity(
                item.get("refined_query"),
                question=question,
                granularity=program_granularity,
                max_chars=600,
            )
            if (
                raw_claim_entity
                and not grounded_claim_entity
                and normalize_arabic(raw_claim_entity) in normalize_arabic(
                    refined_query
                )
            ):
                # Reject only the contaminated query dimension.  An unrelated
                # semantic refinement remains valid when one entity slot fails
                # corpus/history validation.
                refined_query = question
            claims.append({
                "surface_text": _bounded_text(item.get("surface_text"), 500),
                "canonical_field": field_name,
                "entity": grounded_claim_entity,
                "answer_type": _bounded_text(
                    item.get("answer_type") or "text", 60
                ),
                "confidence": _confidence(item.get("confidence")),
                "refined_query": refined_query,
            })
        if not claims and requested_fields and len(raw_claim_items) == 1:
            # Some JSON-mode models copy the schema's pipe-separated enum into
            # one canonical_field instead of returning one claim per field.
            # The independently validated requested_fields still preserve the
            # intended claim set, so expand only that exact malformed shape.
            template = raw_claim_items[0]
            combined_fields = {
                value.strip()
                for value in str(template.get("canonical_field") or "").split("|")
                if value.strip() in _ALLOWED_FIELDS
            }
            if set(requested_fields).issubset(combined_fields):
                raw_claim_entity = (
                    _bounded_text(template.get("entity"), 160)
                    if template.get("entity") not in (None, "") else None
                )
                grounded_claim_entity = (
                    raw_claim_entity
                    if raw_claim_entity
                    and semantic_entity_is_grounded(
                        raw_claim_entity, grounding_texts
                    )
                    else None
                )
                refined_query = _preserve_program_granularity(
                    template.get("refined_query"),
                    question=question,
                    granularity=program_granularity,
                    max_chars=600,
                )
                claims = [{
                    "surface_text": _bounded_text(
                        template.get("surface_text") or question, 500
                    ),
                    "canonical_field": field_name,
                    "entity": grounded_claim_entity,
                    "answer_type": _bounded_text(
                        template.get("answer_type") or "text", 60
                    ),
                    "confidence": _confidence(template.get("confidence")),
                    "refined_query": refined_query,
                } for field_name in requested_fields]
        if operation == "compare" and len(comparison_entities) >= 2:
            fields_to_expand = list(dict.fromkeys(
                [
                    field_name for field_name in requested_fields
                    if field_name != "general"
                ]
                or [item["canonical_field"] for item in claims]
            ))
            expanded_claims = []
            for field_name in fields_to_expand:
                field_templates = [
                    item for item in claims
                    if item["canonical_field"] == field_name
                ]
                for entity_index, entity in enumerate(comparison_entities):
                    template = next((
                        item for item in field_templates
                        if item.get("entity")
                        and normalize_arabic(str(item["entity"]))
                        == normalize_arabic(entity)
                    ), None)
                    if template is None and field_templates:
                        template = field_templates[
                            min(entity_index, len(field_templates) - 1)
                        ]
                    template = template or {}
                    refined_query = _bounded_text(
                        template.get("refined_query")
                        or parsed.get("standalone_query")
                        or question,
                        600,
                    )
                    if normalize_arabic(entity) not in normalize_arabic(
                        refined_query
                    ):
                        refined_query = _bounded_text(
                            f"{refined_query} — {entity}", 600
                        )
                    expanded_claims.append({
                        "surface_text": _bounded_text(
                            template.get("surface_text") or question, 500
                        ),
                        "canonical_field": field_name,
                        "entity": entity,
                        "answer_type": _bounded_text(
                            template.get("answer_type") or "text", 60
                        ),
                        "confidence": max(
                            _confidence(template.get("confidence")), 0.9
                        ),
                        "refined_query": refined_query,
                    })
            if expanded_claims:
                claims = expanded_claims
        if not any(
            entities.get(key) for key in ("faculty", "program", "department")
        ):
            confident_claim_entities = list(dict.fromkeys(
                str(item.get("entity") or "").strip()
                for item in claims
                if item.get("entity")
                and _confidence(item.get("confidence")) >= 0.8
            ))
            if len(confident_claim_entities) == 1:
                inferred_entity = confident_claim_entities[0]
                normalized_entity = normalize_arabic(inferred_entity)
                entity_key = (
                    "faculty"
                    if (
                        "كليه" in normalized_entity
                        or (
                            operation in {"count", "list"}
                            and "كليه" in normalize_arabic(question)
                        )
                    )
                    else "program"
                )
                entities[entity_key] = inferred_entity
        # ── The same question about a new subject ────────────────────────────
        # Read before any anchor is inherited: a turn that names its own
        # subject must never be re-pointed at the previous one.
        topic_switch = False
        switch_entity = ""
        switch_summary: dict[str, Any] = {}
        if not any(
            entities.get(key) for key in ("faculty", "program", "department")
        ):
            switched = switched_topic_entity(question, recent_dialogue)
            if switched:
                switch_entity, switch_summary = switched
                switch_key = (
                    "faculty"
                    if "كليه" in normalize_arabic(switch_entity)
                    else "program"
                )
                entities[switch_key] = switch_entity
                topic_switch = True

        if topic_switch:
            # The subject came out of this turn's own words, so the planner's
            # «I could not read this turn» is refuted by evidence rather than
            # by another opinion.  Everything else the repeated template
            # already established — which fields were asked for, and that the
            # question is academic — is filled in only where this turn's
            # reading left a hole.
            confidence_by_dimension["entity"] = max(
                confidence_by_dimension["entity"], 0.95
            )
            confidence_by_dimension["context"] = max(
                confidence_by_dimension["context"], 0.9
            )
            overall_confidence = max(overall_confidence, 0.9)
            if decision == "clarify":
                decision = "planned"
            switch_domains = {
                str(value) for value in (switch_summary.get("domains") or [])
            }
            if switch_domains & _ACADEMIC_ANCHOR_DOMAINS:
                scope = "university"
                answer_mode = "rag"
                direct_safety = "not_eligible"
                if not domains:
                    domains = _allowed_strings(
                        sorted(switch_domains), _ALLOWED_DOMAINS
                    )
            if not requested_fields:
                requested_fields = _allowed_strings(
                    switch_summary.get("requested_fields"), _ALLOWED_FIELDS
                )
            if not claims:
                for item in switch_summary.get("claims") or []:
                    if not isinstance(item, dict):
                        continue
                    field_name = str(item.get("canonical_field") or "")
                    if field_name not in _ALLOWED_FIELDS:
                        continue
                    if requested_fields and field_name not in requested_fields:
                        continue
                    claims.append({
                        "canonical_field": field_name,
                        "entity": switch_entity,
                        "surface_text": _bounded_text(question, 500),
                        "refined_query": _bounded_text(
                            f"{question} — {switch_entity}", 600
                        ),
                        "answer_type": "text",
                        "confidence": 0.9,
                    })

        explicit_correction = query_rewrite.is_correction(question)
        generic_replacement_tokens = _GENERIC_ENTITY_TOKENS
        explicit_replacement_entity = False
        if explicit_correction:
            for key in ("faculty", "program", "department"):
                value = str(entities.get(key) or "").strip()
                informative_tokens = {
                    token for token in tokenize(value)
                    if token not in generic_replacement_tokens
                }
                if value and informative_tokens:
                    explicit_replacement_entity = True
                    break
        if (
            recent_anchor
            and explicit_correction
            and explicit_replacement_entity
        ):
            # A correction marker alone is only a lexical guess.  It may
            # override a coherent semantic follow-up only when this turn also
            # supplies the replacement academic entity explicitly.
            context_mode = "correction"

        vocabulary = name_vocabulary.installed()
        current_subject = vocabulary.official_name_in(question)
        if not current_subject:
            current_subject = next((
                str(entities.get(key) or "").strip()
                for key in ("faculty", "program", "department", "person_role")
                if str(entities.get(key) or "").strip()
                and semantic_entity_is_grounded(entities.get(key), [question])
            ), None)
        explicit_new_topic = bool(
            recent_anchor
            and current_subject
            and not _same_reference_entity(current_subject, recent_anchor)
        )
        blocked_old_anchor = bool(
            topic_switch
            or explicit_new_topic
            or (explicit_correction and explicit_replacement_entity)
        )
        semantic_reference_dependency = bool(
            recent_anchor
            and strong_semantic_context
            and not blocked_old_anchor
        )
        deterministic_reference_dependency = bool(
            recent_anchor
            and not blocked_old_anchor
            and deterministic_context_mode in {
                "followup", "correction", "assistant_reference",
            }
            and query_rewrite.needs_history_context(question)
        )
        reference_dependency = bool(
            semantic_reference_dependency
            or deterministic_reference_dependency
        )
        ambiguous_reference = bool(
            recent_anchor_ambiguous
            and not recent_anchor
            and strong_semantic_context
            and not current_subject
        )
        if reference_dependency:
            # This is a structural repair, not an inferred university fact:
            # the current surface contains a grammatical reference and the
            # latest user-authored turn supplies exactly one entity anchor.
            # A stochastic planner may not relabel that dependency as an
            # independent or outside-domain question.
            if context_mode not in {"correction", "assistant_reference"}:
                context_mode = "followup"
            academic_anchor = bool(
                recent_anchor_domains & _ACADEMIC_ANCHOR_DOMAINS
            )
            if academic_anchor:
                scope = "university"
                answer_mode = "rag"
                direct_safety = "not_eligible"
            decision = "planned"
            overall_confidence = max(overall_confidence, 0.95)
            confidence_by_dimension["scope"] = max(
                confidence_by_dimension["scope"], 0.95
            )
            confidence_by_dimension["context"] = max(
                confidence_by_dimension["context"], 0.98
            )
            confidence_by_dimension["entity"] = max(
                confidence_by_dimension["entity"], 0.98
            )
            anchor_norm = normalize_arabic(recent_anchor)
            if recent_anchor_kind == "person_role" or recent_anchor_field == "people":
                anchor_key = "person_role"
            elif recent_anchor_kind in {"faculty", "program", "department"}:
                anchor_key = recent_anchor_kind
            elif (
                "كليه" in anchor_norm
                or "كليه" in normalize_arabic(question)
            ):
                anchor_key = "faculty"
                if "كليه" not in anchor_norm:
                    recent_anchor = "كلية " + recent_anchor
            else:
                anchor_key = "program"
            for key in ("faculty", "program", "department", "person_role"):
                entities.pop(key, None)
            entities[anchor_key] = recent_anchor
            for item in claims:
                item["entity"] = recent_anchor
                item["confidence"] = max(
                    _confidence(item.get("confidence")), 0.95
                )
                if recent_anchor not in str(item.get("refined_query") or ""):
                    item["refined_query"] = (
                        str(item.get("refined_query") or question).strip()
                        + " — " + recent_anchor
                    )[:600]
        elif (
            recent_anchor
            and not any(
                entities.get(key)
                for key in ("faculty", "program", "department")
            )
            and context_mode in {"followup", "correction"}
            and not blocked_old_anchor
        ):
            anchor_norm = normalize_arabic(recent_anchor)
            if recent_anchor_kind == "person_role" or recent_anchor_field == "people":
                entities["person_role"] = recent_anchor
            elif recent_anchor_kind in {"faculty", "program", "department"}:
                entities[recent_anchor_kind] = recent_anchor
            elif (
                "كليه" in anchor_norm
                or "كليه" in normalize_arabic(question)
            ):
                if "كليه" not in anchor_norm:
                    recent_anchor = "كلية " + recent_anchor
                entities["faculty"] = recent_anchor
            else:
                entities["program"] = recent_anchor
        if scholarship_request:
            # Reassert after contextual-anchor logic: a model/history-derived
            # academic unit cannot leak back into scholarship record identity.
            for key in ("faculty", "program", "department"):
                value = entities.pop(key, None)
                if value and key not in context_only_entities:
                    context_only_entities[key] = value
            for item in claims:
                if item.get("canonical_field") in scholarship_fields:
                    item["entity"] = None
                    item["refined_query"] = question
        concept_resolutions = []
        for item in parsed.get("concept_resolutions") or []:
            if not isinstance(item, dict):
                continue
            surface = _bounded_text(item.get("surface_text"), 300)
            concept = _bounded_text(item.get("canonical_concept"), 120)
            if not surface or not concept:
                continue
            concept_resolutions.append({
                "surface_text": surface,
                "canonical_concept": concept,
                "confidence": _confidence(item.get("confidence")),
                "context_used": (
                    _bounded_text(item.get("context_used"), 400)
                    if item.get("context_used") else None
                ),
            })
        direct_answer = _bounded_text(parsed.get("direct_answer"), 1800)
        if not (
            scope == "outside_university"
            and answer_mode == "direct"
            and direct_safety == "benign_general"
        ):
            direct_answer = ""
        if ambiguous_reference:
            decision = "clarify"
            context_mode = "ambiguous"
            for key in _TEXTUAL_ENTITY_KEYS:
                entities.pop(key, None)
            for item in claims:
                item["entity"] = None
        needs_clarification = bool(
            parsed.get("needs_clarification")
            or decision == "clarify"
            or ambiguous_reference
        )
        if reference_dependency or topic_switch:
            needs_clarification = False
        unresolved_clauses = [
            _bounded_text(value, 500)
            for value in (parsed.get("unresolved_clauses") or [])
            if _bounded_text(value, 500)
        ]
        if ambiguous_reference and question not in unresolved_clauses:
            unresolved_clauses.append(_bounded_text(question, 500))
        if topic_switch:
            # Live, this list held the whole question verbatim while the
            # subject was sitting in plain sight inside it.  One open clause is
            # enough for the evidence contract to report insufficient, so the
            # turn became a clarification request about a sentence this layer
            # had just read.  A genuinely partial fragment still survives.
            question_norm = normalize_arabic(question)
            unresolved_clauses = [
                value for value in unresolved_clauses
                if normalize_arabic(value) != question_norm
            ]
        raw_entities = canonicalize_semantic_entities(
            parsed.get("entities") or {}
        )
        rejected_academic_entities = {
            key: raw_entities[key]
            for key in _TEXTUAL_ENTITY_KEYS
            if raw_entities.get(key)
            and not _same_reference_entity(
                raw_entities[key], entities.get(key)
            )
        }
        if (
            rejected_academic_entities
            and context_mode in _REFERENCE_CONTEXT_MODES
            and not recent_anchor
            and not current_subject
        ):
            # Here the rejected identity was the only alleged dependency.
            # With no validated user/state anchor, retaining follow-up would
            # keep a reference to nowhere.  A valid anchor never reaches this
            # branch, so entity failure cannot veto a real semantic link.
            context_mode = "independent"
        # The winning semantic reading owns retrieval meaning.  Corpus/entity
        # validation rejects only a contaminated dimension; it must not erase
        # an unrelated semantic query, context reading, operation, or field.
        semantic_query = parsed.get("standalone_query")
        query_has_rejected_entity = any(
            normalize_arabic(str(value))
            in normalize_arabic(str(semantic_query or ""))
            for value in rejected_academic_entities.values()
        )
        if query_has_rejected_entity or scholarship_request or ambiguous_reference:
            semantic_query = question
        standalone_query = _preserve_program_granularity(
            semantic_query or question,
            question=question,
            granularity=program_granularity,
            max_chars=1200,
        )
        if (
            reference_dependency
            and normalize_arabic(recent_anchor) not in normalize_arabic(
                standalone_query
            )
        ):
            standalone_query = (
                (standalone_query or question).strip()
                + " — " + str(recent_anchor)
            )[:1200]
        return {
            "called": True,
            "status": "applied",
            "decision": decision,
            "scope": scope,
            "answer_mode": answer_mode,
            "direct_answer_safety": direct_safety,
            "direct_answer": direct_answer or None,
            "confidence": overall_confidence,
            "confidence_by_dimension": confidence_by_dimension,
            "context_mode": context_mode,
            "operation": operation,
            "reference_target": reference_target,
            "reference_confidence": reference_confidence,
            "program_granularity": program_granularity,
            "domains": domains,
            "requested_fields": requested_fields,
            "entities": entities,
            "context_only_entities": context_only_entities,
            "comparison_entities": comparison_entities,
            "standalone_query": standalone_query,
            "preferred_collections": preferred_collections,
            "preferred_record_types": preferred_record_types,
            "metadata_filters": metadata_filters,
            "needs_clarification": needs_clarification,
            "topic_switch": (
                {
                    "entity": switch_entity,
                    "replaced": next(iter(
                        switch_summary.get("entity_candidates") or []
                    ), None),
                }
                if topic_switch else None
            ),
            "claims": claims,
            "unresolved_clauses": unresolved_clauses,
            "concept_resolutions": concept_resolutions,
            "clarification_question": (
                _bounded_text(parsed.get("clarification_question"), 500)
                if parsed.get("clarification_question") else None
            ),
        }
    except Exception as exc:
        return {
            "called": True,
            "status": "unavailable",
            "decision": None,
            "scope": "ambiguous",
            "answer_mode": "rag",
            "direct_answer_safety": "not_eligible",
            "direct_answer": None,
            "confidence": 0.0,
            "confidence_by_dimension": {
                "scope": 0.0,
                "context": 0.0,
                "domain": 0.0,
                "entity": 0.0,
                "request": 0.0,
            },
            "context_mode": None,
            "operation": None,
            "reference_target": "none",
            "reference_confidence": 0.0,
            "program_granularity": "unspecified",
            "domains": [],
            "requested_fields": [],
            "entities": {},
            "standalone_query": None,
            "preferred_collections": [],
            "preferred_record_types": [],
            "metadata_filters": {},
            "needs_clarification": False,
            "claims": [],
            "unresolved_clauses": list(
                deterministic_plan.get("unresolved_clauses") or []
            ),
            "concept_resolutions": [],
            "clarification_question": None,
            "error_type": type(exc).__name__,
        }


__all__ = [
    "direct_answer_decision",
    "inherited_outside_scope",
    "planner_comparison",
    "planner_execution_policy",
    "planner_trace_metadata",
    "question_claims_this_university",
    "run_semantic_planner",
]
