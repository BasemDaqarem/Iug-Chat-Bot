"""Bounded integrity checks for Answer-LLM structured-result responses."""

from __future__ import annotations

import re
from typing import Any

from app.text_norm import normalize_arabic


_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _norm(value: Any) -> str:
    return normalize_arabic(str(value or ""))


_UNKNOWN = tuple(_norm(value) for value in (
    "غير محدد", "غير مذكور", "غير معروف", "لا أعرف",
    "لا يمكن تحديد العدد", "لا تتوفر معلومات عن العدد",
))
_COMPLETE = tuple(_norm(value) for value in (
    "لا توجد", "لا يوجد", "ما في", "المجموعة مكتملة",
    "هذه كل", "هؤلاء كل", "جميع البرامج", "فقط هذه",
))
_INCOMPLETE = tuple(_norm(value) for value in (
    "لا يمكن التحقق", "غير مكتملة", "غير مكتمل",
    "غير متحقق", "غير محسوم", "لا يمكن نفي",
))
# أقسام الاستبعاد/التردد المُلحقة من تلقاء نفسها فوق قائمة الأهلية.
_CUE_MARKERS = tuple(_norm(value) for value in (
    "غير متاحة", "غير متاح", "غير مقبول", "مستبعد", "استبعد",
    "غير محسوم", "بلا قاعدة", "قد توجد برامج أخرى",
))
_BRANCH_ALIASES = tuple(_norm(value) for value in (
    "علمي", "صناعي", "أدبي", "ادبي", "شرعي",
))


def _assign_value(
    item: str, normalized_values: list[str],
) -> str | None:
    """أطول قيمة موثقة بحدّ نهاية صحيح داخل بند القائمة.

    التطابق الاحتوائي وحده يجعل «الصحافة والإعلام» يطابق السطر الفاسد
    «الصحافة والإعلام / صحفة». لذلك لا نقبل مرشحاً أقصر إذا تبعته لاحقة
    تخصصية مثل ``/`` أو ``فرعي`` أو ``(...)``؛ الفواصل السياقية وحدها
    (مثل ``| الكلية``) مسموحة بعد القيمة.
    """
    best: str | None = None
    for value in normalized_values:
        if not value:
            continue
        search_from = 0
        while True:
            start = item.find(value, search_from)
            if start < 0:
                break
            tail = item[start + len(value):].lstrip()
            if not tail or tail.startswith(
                ("|", "،", ",", "؛", ";", ":", "-", "–", "—", ".")
            ):
                if best is None or len(value) > len(best):
                    best = value
                break
            search_from = start + len(value)
    return best


def _looks_like_member_row(
    line: str,
    normalized_contexts: list[str],
    normalized_values: list[str],
) -> bool:
    """Recognize an LLM list row even when it omitted the Markdown bullet.

    Live models sometimes emit ``كلية … – برنامج …`` on separate lines.  Such
    rows are list members, not prose; treating them as prose left a misspelled
    row in place and then appended the canonical member as a second row.
    Requiring a known member context plus a row delimiter keeps this narrower
    than arbitrary prose containing a programme name.
    """
    stripped = str(line).lstrip()
    if stripped.startswith(("- ", "• ")):
        return True
    normalized = _norm(stripped).casefold()
    has_delimiter = any(delimiter in stripped for delimiter in (" – ", " — ", " | "))
    return bool(
        has_delimiter
        and (
            any(
                context and context in normalized
                for context in normalized_contexts
            )
            or _assign_value(normalized, normalized_values) is not None
        )
    )


def _member_context_changed(
    line: str,
    assigned: str | None,
    context_by_value: dict[str, str],
) -> bool:
    """Detect a corrupted faculty label on an unbulleted faculty–programme row."""
    if assigned is None or str(line).lstrip().startswith(("- ", "• ")):
        return False
    expected_context = context_by_value.get(assigned, "")
    if not expected_context:
        return False
    normalized = _norm(line).casefold()
    return "كليه" in normalized and expected_context not in normalized


def _sentence_digit_tokens(sentence: str) -> set[int]:
    return {
        int(token) for token in re.findall(
            r"(?<!\d)\d+(?!\d)", str(sentence).translate(_DIGIT_TRANS)
        )
    }


def _allowed_numbers(contract: dict[str, Any]) -> set[int]:
    """الأرقام الموثقة الوحيدة المسموح تسربها لنثر قائمة موثقة."""
    allowed: set[int] = set()
    count = contract.get("unique_count")
    if isinstance(count, int):
        allowed.add(count)
    rate = (contract.get("filters") or {}).get("rate")
    try:
        allowed.add(int(float(rate)))
    except (TypeError, ValueError):
        pass
    return allowed


def _is_stale_filter_sentence(sentence: str, contract: dict[str, Any]) -> bool:
    """سطرٌ يعلن فرعَ/معدلَ مجموعةٍ خلاف العقد الحالي (رأسٌ قديم)."""
    normalized = _norm(sentence)
    filters = dict(contract.get("filters") or {})
    expected_branch = _norm(str(filters.get("branch") or ""))
    if "الفرع" in normalized:
        for alias in _BRANCH_ALIASES:
            if alias in normalized and alias != expected_branch:
                return True
    rate = filters.get("rate")
    if rate not in (None, "") and "معدل" in normalized:
        try:
            expected_rate = int(float(rate))
        except (TypeError, ValueError):
            expected_rate = None
        digits = _sentence_digit_tokens(sentence)
        if expected_rate is not None and digits and expected_rate not in digits:
            return True
    return False


def _has_unverifiable_number(sentence: str, allowed: set[int]) -> bool:
    digits = _sentence_digit_tokens(sentence)
    return bool(digits) and not digits <= allowed


def structured_answer_mismatches(
    answer: str, contract: dict[str, Any],
) -> list[str]:
    operation = str(contract.get("operation") or "")
    normalized = _norm(answer).casefold()
    reasons = []
    if operation == "count":
        value = int(contract.get("value") or 0)
        numbers = {
            int(item) for item in re.findall(
                r"(?<!\d)\d+(?!\d)", str(answer).translate(_DIGIT_TRANS)
            )
        }
        if numbers and value not in numbers:
            reasons.append("authoritative_count_changed")
        if any(marker in normalized for marker in _UNKNOWN):
            reasons.append("authoritative_count_reported_unknown")
    elif operation == "list":
        values = list(contract.get("values") or [])
        normalized_values = [_norm(value).casefold() for value in values]
        normalized_contexts = [
            _norm(record.get("context")).casefold()
            for record in (contract.get("member_records") or [])
            if str(record.get("context") or "").strip()
        ]
        context_by_value = {
            _norm(record.get("value")).casefold():
            _norm(record.get("context")).casefold()
            for record in (contract.get("member_records") or [])
            if str(record.get("value") or "").strip()
            and str(record.get("context") or "").strip()
        }
        policy = (
            contract.get("repair_policy")
            if isinstance(contract, dict) else None
        )
        member_only = bool(
            policy.get("member_only", True)
            if isinstance(policy, dict) else True
        )
        exclusion_requested = bool(
            policy.get("explicit_exclusion_requested", False)
            if isinstance(policy, dict) else False
        )
        multi_part = bool(
            policy.get("multi_part", False)
            if isinstance(policy, dict) else False
        )
        list_items = [
            _norm(
                line.lstrip()[2:]
                if line.lstrip().startswith(("- ", "• "))
                else line.lstrip()
            ).casefold()
            for line in str(answer).splitlines()
            if _looks_like_member_row(
                line, normalized_contexts, normalized_values,
            )
        ]
        if member_only and any(
            item and not any(value in item for value in normalized_values)
            for item in list_items
        ):
            reasons.append("non_authoritative_list_members_added")
        assignments = [
            _assign_value(item, normalized_values)
            for item in list_items
        ]
        if list_items:
            assigned_values = {
                assigned for assigned in assignments if assigned is not None
            }
            members_missing = any(
                value not in assigned_values for value in normalized_values
            )
        else:
            # Compatibility for compact prose verbalizations that contain no
            # recognizable rows. Row-shaped answers use exact assignments so
            # a parent name cannot be satisfied by a specialization/faculty.
            members_missing = any(
                value not in normalized for value in normalized_values
            )
        if members_missing:
            reasons.append("authoritative_members_missing_or_replaced")
        if any(
            assigned is not None and assignments.count(assigned) > 1
            for assigned in assignments
        ):
            reasons.append("authoritative_member_duplicated")
        list_rows = [
            line for line in str(answer).splitlines()
            if _looks_like_member_row(
                line, normalized_contexts, normalized_values,
            )
        ]
        if any(
            _member_context_changed(line, assigned, context_by_value)
            for line, assigned in zip(list_rows, assignments)
        ):
            reasons.append("authoritative_member_context_changed")
        prose_lines = [
            line for line in str(answer).splitlines()
            if not _looks_like_member_row(
                line, normalized_contexts, normalized_values,
            )
        ]
        prose_text = "\n".join(prose_lines)
        if (
            member_only
            and not exclusion_requested
            and any(
                marker in _norm(prose_text).casefold()
                for marker in _CUE_MARKERS
            )
        ):
            reasons.append("unsolicited_exclusion_content")
        allowed_numbers = _allowed_numbers(contract)
        prose_sentences = [
            sentence
            for line in prose_lines
            for sentence in re.split(r"(?<=[.!؟?])\s+", line)
            if sentence.strip()
        ]
        if any(
            _is_stale_filter_sentence(sentence, contract)
            for sentence in prose_sentences
        ):
            reasons.append("stale_constraint_header")
        if member_only and not multi_part and any(
            _has_unverifiable_number(sentence, allowed_numbers)
            for sentence in prose_sentences
            if not _is_stale_filter_sentence(sentence, contract)
        ):
            reasons.append("unverifiable_numeric_claims")
        if member_only and any(marker in normalized for marker in _UNKNOWN):
            reasons.append("authoritative_members_reported_unknown")
    elif operation == "exhaustiveness":
        if contract.get("completeness_verified"):
            if any(marker in normalized for marker in _UNKNOWN):
                reasons.append("verified_completeness_reported_unknown")
            if any(marker in normalized for marker in _INCOMPLETE):
                reasons.append("verified_completeness_contradicted")
        elif any(marker in normalized for marker in _COMPLETE):
            reasons.append("unverified_completeness_overstated")
    return list(dict.fromkeys(reasons))


def _drop_sentences(answer: str, markers: tuple[str, ...]) -> str:
    """أسقط الجُمل الحاملة لعلامة، واحفظ بنية الأسطر كما هي.

    كانت الدالة تقسم على ``\\n+`` أيضاً ثم تجمع بمسافة، فيتحول كل سطر جديد
    إلى مسافة وتنهار القائمة المبنية بعناية في ``bounded_structured_repair``
    إلى فقرة واحدة متصلة. عقد هذه الدالة «أسقط الجُمل» لا «أعد التنسيق»،
    فالتصفية تجري داخل كل سطر على حدة والأسطر تُجمع بفواصلها الأصلية.
    """
    kept_lines: list[str] = []
    for line in str(answer).splitlines():
        # الإزاحة جزء من البنية: القائمة المجمَّعة بالكلية تعتمد عليها.
        indent = line[:len(line) - len(line.lstrip())]
        parts = re.split(r"(?<=[.!؟?])\s+", line)
        kept = " ".join(
            part.strip() for part in parts
            if part.strip()
            and not any(marker in _norm(part).casefold() for marker in markers)
        ).strip()
        if kept:
            kept_lines.append(indent + kept)
        # السطر الذي أُسقط كله لا يترك سطراً فارغاً مكانه.
    return "\n".join(kept_lines).strip()


def _record_repair_skip(contract: dict[str, Any], answer: str) -> None:
    """أثر لكل حالة امتنع فيها الإصلاح — لا إسقاط صامت ولا إلحاق صامت."""
    try:
        from app.retrieval import record_trace
    except Exception:  # pragma: no cover
        return
    record_trace({
        "scope": "structured_repair_skipped",
        "reason": "answer_unrelated_to_result_set",
        "operation": contract.get("operation"),
        "set_kind": contract.get("kind"),
        "member_count": len(contract.get("member_records") or []),
        "answer_chars": len(str(answer or "")),
    })


def _answer_concerns_the_set(answer: str, contract: dict[str, Any]) -> bool:
    """هل هذا الجواب أصلاً عن هذه المجموعة؟

    الإصلاح المحدود يفترض أن الجواب محاولةٌ لعرض المجموعة، فيصحح قيمها.
    حين لا يشترك الجواب مع المجموعة في عضوٍ واحد ولا في كيانها، فهو ليس
    عنها: إلحاقُ الأعضاء عندئذٍ ليس إصلاحاً بل تأليفُ جوابٍ آخر وإلصاقُه
    بجواب المستخدم (ثبت حياً: سؤال «ايش اطبخ» رجع بقائمة برامج الهندسة
    ملحقةً بوصفة طعام). هذا الفحص مستقل عن الموضوع فيغطي أي زوجٍ منهما.
    """
    normalized_answer = _norm(str(answer)).casefold()
    if not normalized_answer:
        return False
    for record in contract.get("member_records") or []:
        value = _norm(str(record.get("value") or "")).casefold()
        if value and value in normalized_answer:
            return True
    entity = _norm(str(contract.get("entity") or "")).casefold()
    if entity and entity in normalized_answer:
        return True
    return False


def bounded_structured_repair(
    answer: str, contract: dict[str, Any],
) -> str:
    """Repair only contradicted values using the validated result set."""
    operation = str(contract.get("operation") or "")
    count = int(contract.get("unique_count") or 0)
    if operation == "count":
        repaired = re.sub(
            r"(?<!\d)\d+(?!\d)", str(count), str(answer).translate(_DIGIT_TRANS)
        )
        repaired = _drop_sentences(repaired, _UNKNOWN)
        return (
            repaired if str(count) in repaired
            else (repaired + f" العدد الموثق هو {count}.").strip()
        )
    if operation == "list":
        # إلحاقُ الأعضاء هو الفرع الوحيد القادر على تأليف جوابٍ كامل من
        # العدم، فهو وحده يشترط أن يكون الجواب عن هذه المجموعة أصلاً.
        # فرعا العدّ والاكتمال يعدّلان قيمةً أو يُلحقان جملةً واحدة، ولهما
        # أجوبةٌ مشروعة لا تسمّي أي عضو («العدد غير محدد في الأدلة»).
        if not _answer_concerns_the_set(answer, contract):
            _record_repair_skip(contract, answer)
            return str(answer).strip()
        values = [
            str(record.get("value") or "").strip()
            for record in (contract.get("member_records") or [])
            if str(record.get("value") or "").strip()
        ]
        normalized_values = [_norm(value).casefold() for value in values]
        normalized_contexts = [
            _norm(record.get("context")).casefold()
            for record in (contract.get("member_records") or [])
            if str(record.get("context") or "").strip()
        ]
        context_by_value = {
            _norm(record.get("value")).casefold():
            _norm(record.get("context")).casefold()
            for record in (contract.get("member_records") or [])
            if str(record.get("value") or "").strip()
            and str(record.get("context") or "").strip()
        }
        allowed_numbers = _allowed_numbers(contract)
        policy = (
            contract.get("repair_policy")
            if isinstance(contract, dict) else None
        )
        member_only = bool(
            policy.get("member_only", True)
            if isinstance(policy, dict) else True
        )
        exclusion_requested = bool(
            policy.get("explicit_exclusion_requested", False)
            if isinstance(policy, dict) else False
        )
        multi_part = bool(
            policy.get("multi_part", False)
            if isinstance(policy, dict) else False
        )
        # طرحٌ محدود فقط: يُبقى نصُّ النموذج كما كتبه، وتُسقط منه الأسطر/الجمل
        # المخالفة للعقد (رأس قيود قديم، عضو مكرر، بند أعجمي، قسم استبعادٍ
        # ملحق، رقم غير موثق)، ثم تُلحق حقائق الأعضاء الناقصة وحدها.
        # شرطا الاستبعاد الصريح والسؤال المركّب يعطلان مسارَ القسم الملحق
        # والأرقام؛ يظل رأسُ القيود القديم والتكرار مخالفةً عقديةً دائماً.
        kept_lines: list[str] = []
        seen_members: set[str] = set()
        for line in str(answer).splitlines():
            stripped = line.lstrip()
            indent = line[:len(line) - len(stripped)]
            if _looks_like_member_row(
                line, normalized_contexts, normalized_values,
            ):
                item = _norm(
                    stripped[2:]
                    if stripped.startswith(("- ", "• "))
                    else stripped
                ).casefold()
                assigned = _assign_value(item, normalized_values)
                if assigned is None:
                    if not member_only:
                        kept_lines.append(line)
                    continue
                if _member_context_changed(
                    line, assigned, context_by_value,
                ):
                    continue
                if assigned in seen_members:
                    continue
                seen_members.add(assigned)
                kept_lines.append(line)
                continue
            kept_sentences = []
            for sentence in re.split(r"(?<=[.!؟?])\s+", stripped):
                if not sentence.strip():
                    continue
                if (
                    member_only
                    and not exclusion_requested
                    and any(
                        marker in _norm(sentence).casefold()
                        for marker in _CUE_MARKERS
                    )
                ):
                    continue
                if _is_stale_filter_sentence(sentence, contract):
                    continue
                if (
                    member_only
                    and not multi_part
                    and _has_unverifiable_number(sentence, allowed_numbers)
                ):
                    continue
                kept_sentences.append(sentence.strip())
            kept_line = " ".join(kept_sentences).strip()
            if kept_line:
                kept_lines.append(indent + kept_line)
        repaired = "\n".join(kept_lines).strip()
        if member_only:
            repaired = _drop_sentences(repaired, _UNKNOWN)
        if seen_members:
            missing = [
                value for value, normalized in zip(values, normalized_values)
                if normalized not in seen_members
            ]
        else:
            normalized_repaired = _norm(repaired).casefold()
            missing = [
                value for value, normalized in zip(values, normalized_values)
                if normalized not in normalized_repaired
            ]
        return "\n".join([
            repaired, *(f"- {value}" for value in missing)
        ]).strip()
    if contract.get("completeness_verified"):
        repaired = _drop_sentences(answer, (*_UNKNOWN, *_INCOMPLETE))
        return (repaired + " المجموعة مكتملة وفق الحالة الموثقة.").strip()
    repaired = _drop_sentences(answer, _COMPLETE)
    return (repaired + " اكتمال المجموعة غير متحقق.").strip()


def enforce_structured_answer_integrity(
    answer: str, contract: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    if not isinstance(contract, dict) or not contract.get("authoritative"):
        return answer, {
            "checked": False, "matched": None,
            "mismatch_reasons": [], "handling": "not_applicable",
        }
    mismatches = structured_answer_mismatches(answer, contract)
    if not mismatches:
        return answer, {
            "checked": True, "matched": True,
            "operation": contract.get("operation"),
            "mismatch_reasons": [],
            "handling": "accepted_llm_verbalization",
        }
    return bounded_structured_repair(answer, contract), {
        "checked": True, "matched": False,
        "operation": contract.get("operation"),
        "mismatch_reasons": mismatches,
        "handling": "bounded_structured_repair",
    }


__all__ = [
    "bounded_structured_repair",
    "enforce_structured_answer_integrity",
    "structured_answer_mismatches",
]
