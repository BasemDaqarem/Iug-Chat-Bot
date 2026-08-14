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
    parts = re.split(r"(?<=[.!؟?])\s+|\n+", str(answer))
    return " ".join(
        part.strip() for part in parts
        if part.strip()
        and not any(marker in _norm(part).casefold() for marker in markers)
    ).strip()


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
