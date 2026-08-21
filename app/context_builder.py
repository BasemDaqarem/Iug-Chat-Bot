"""Build role-authorized private context with direct Mongo projections.

Private records are queried only after authorization and are never embedded,
added to shared caches, returned as ``top_chunks``, or written to logs.
"""

import json
import re

from app import auth
from app.rbac import Principal, Role, can_query_student_directory, prompt_for


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _student_query(question: str) -> str:
    ids = re.findall(r"\d{3,20}", question)
    if ids:
        return ids[0]
    words = [word for word in re.findall(r"[\u0600-\u06ff]{3,}", question)
             if word not in {"الطالب", "طالبة", "معدل", "ترتيب", "بيانات", "الحالة", "الأكاديمية"}]
    return " ".join(words[:3])


def _has_any(question: str, terms: tuple[str, ...]) -> bool:
    value = question.casefold()
    return any(term.casefold() in value for term in terms)


def _student_fields_for(question: str) -> tuple[str, ...]:
    """Return only fields explicitly needed by this question."""
    fields: list[str] = []
    if _has_any(question, ("اسمي", "من أنا", "بياناتي", "ملفي")):
        fields.append("name")
    if _has_any(question, ("تخصصي", "قسمي", "التخصص المسجل", "خطتي")):
        fields.append("major")
    if _has_any(question, ("معدلي", "المعدل الجامعي", "gpa")):
        fields.append("gpa")
    if _has_any(question, ("ترتيبي", "رتبتي")):
        fields.append("rank")
    if _has_any(question, ("حالتي الأكاديمية", "وضعي الأكاديمي")):
        fields.append("academic_status")
    return tuple(dict.fromkeys(fields))


def _employee_fields_for(question: str) -> tuple[str, ...]:
    fields: list[str] = []
    if _has_any(question, ("اسمي", "من أنا", "بياناتي", "ملفي")):
        fields.append("name")
    if _has_any(question, ("قسمي", "دائرتي", "جهة عملي")):
        fields.append("department")
    if _has_any(question, ("مسمى وظيفي", "وظيفتي", "منصبي")):
        fields.append("job_title")
    if _has_any(question, ("راتبي", "الراتب الخاص بي", "أجري")):
        fields.append("salary")
    return tuple(dict.fromkeys(fields))


def _student_rows_for(question: str, rows: list[dict]) -> list[dict]:
    fields = ["student_id", "name", "major"]
    if _has_any(question, ("معدل", "gpa")):
        fields.append("gpa")
    if _has_any(question, ("ترتيب", "رتبة")):
        fields.append("rank")
    if _has_any(question, ("حالة أكاديمية", "حالته الأكاديمية", "وضع أكاديمي")):
        fields.append("academic_status")
    return [
        {key: row.get(key) for key in fields}
        for row in rows
    ]


def _employee_rows_for(question: str, rows: list[dict]) -> list[dict]:
    include_salary = _has_any(question, ("راتب", "أجر"))
    result = []
    for row in rows:
        profile = dict(row.get("profile") or {})
        safe_profile = {
            key: profile.get(key)
            for key in ("name", "department", "job_title")
        }
        if include_salary:
            safe_profile["salary"] = profile.get("salary")
        result.append({
            "user_id": row.get("user_id"),
            "active": row.get("active"),
            "profile": safe_profile,
        })
    return result


def build_private_context(principal: Principal, question: str, account: dict | None = None) -> str:
    sections = ["سياسة الدور:\n" + prompt_for(principal)]
    if principal.role == Role.GUEST:
        return "\n\n".join(sections)

    if account is None:  # callers that already fetched the account pass it in
        account = auth.find_account(principal.subject)
    profile = dict((account or {}).get("profile") or {})

    if principal.role == Role.STUDENT:
        fields = _student_fields_for(question)
        if fields:
            selected = {key: profile.get(key) for key in fields}
            sections.append("بيانات الطالب المطلوبة لهذا السؤال فقط:\n" + _json(selected))

    if principal.role == Role.EMPLOYEE:
        fields = _employee_fields_for(question)
        own = {key: profile.get(key) for key in fields}
        if isinstance(own.get("salary"), (int, float)):
            # العملة المعتمدة للرواتب — بدونها يخمّن النموذج عملة خاطئة (جنيه!)
            own["salary"] = f"{own['salary']:g} دينار أردني"
        if own:
            sections.append("بيانات الموظف المطلوبة لهذا السؤال فقط:\n" + _json(own))
        if (
            can_query_student_directory(principal)
            and any(term in question for term in (
                "طالب", "معدل", "ترتيب", "أكاديمي", "تخصص"
            ))
        ):
            students = _student_rows_for(
                question,
                auth.list_students(_student_query(question), limit=10),
            )
            sections.append("سجلات الطلاب الأكاديمية المصرح بها:\n" + _json(students))
        if "salary" in fields:
            sections.append(
                "تعليمات مالية: الرواتب والمبالغ المالية للموظفين "
                "تُذكر بالدينار الأردني دائماً."
            )

    if principal.role == Role.ADMIN:
        if any(term in question for term in ("طالب", "معدل", "ترتيب", "أكاديمي", "تخصص")):
            students = _student_rows_for(
                question,
                auth.list_students(_student_query(question), limit=20),
            )
            sections.append(
                "سجلات الطلاب الأكاديمية المصرح بها:\n" +
                _json(students)
            )
        if any(term in question for term in ("موظف", "راتب", "قسم", "وظيف")):
            sections.append(
                "حسابات الموظفين الآمنة:\n" +
                _json(_employee_rows_for(question, auth.list_employees()))
            )

    return "\n\n".join(sections)
