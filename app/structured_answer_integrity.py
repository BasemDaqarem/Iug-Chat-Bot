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
        if any(
            value not in normalized for value in normalized_values
        ):
            reasons.append("authoritative_members_missing_or_replaced")
        bullet_items = [
            _norm(line.lstrip()[2:]).casefold()
            for line in str(answer).splitlines()
            if line.lstrip().startswith(("- ", "• "))
        ]
        if any(
            item and not any(value in item for value in normalized_values)
            for item in bullet_items
        ):
            reasons.append("non_authoritative_list_members_added")
        if any(marker in normalized for marker in _UNKNOWN):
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
        lines = []
        for line in str(answer).splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("- ", "• ")):
                item = _norm(stripped[2:]).casefold()
                if not any(value in item for value in normalized_values):
                    continue
            lines.append(line)
        repaired = _drop_sentences("\n".join(lines), _UNKNOWN)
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
