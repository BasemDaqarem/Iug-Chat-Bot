"""Role based access control primitives used by the API and RAG pipeline.

The client never chooses a role.  A :class:`Principal` is created only from
verified JWT claims, then passed down to policy checks and context builders.
Keeping this tiny module dependency-free makes the authorization rules easy
to test without FastAPI or MongoDB.
"""

from dataclasses import dataclass
from enum import Enum
import re
from typing import Iterable


class Role(str, Enum):
    GUEST = "guest"
    STUDENT = "student"
    EMPLOYEE = "employee"
    ADMIN = "admin"


AUTHENTICATED_ROLES = frozenset({Role.STUDENT, Role.EMPLOYEE, Role.ADMIN})


@dataclass(frozen=True)
class Principal:
    subject: str
    role: Role
    token_version: int = 1
    # Loaded from the authoritative Mongo account on every protected request.
    # It is intentionally absent from JWT claims so an administrator can revoke
    # a group without waiting for token expiry.
    access_groups: tuple[str, ...] = ()

    @property
    def is_authenticated(self) -> bool:
        return self.role in AUTHENTICATED_ROLES

    def has_access_group(self, group: str) -> bool:
        return str(group).strip().lower() in set(self.access_groups)

    def shares_access_group(self, groups: Iterable[str]) -> bool:
        return bool(set(self.access_groups) & set(normalize_access_groups(groups)))

    @classmethod
    def guest(cls, subject: str = "guest") -> "Principal":
        return cls(subject=subject, role=Role.GUEST, token_version=0)


def coerce_role(value: str | Role | None) -> Role:
    try:
        return value if isinstance(value, Role) else Role(str(value or Role.STUDENT.value))
    except ValueError:
        return Role.STUDENT


_ACCESS_GROUP_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")


def normalize_access_groups(values: Iterable[str] | None) -> tuple[str, ...]:
    """Canonicalize authorization groups and reject ambiguous identifiers."""
    groups = []
    for raw in values or ():
        value = str(raw).strip().lower()
        if not _ACCESS_GROUP_RE.fullmatch(value):
            raise ValueError(
                "مجموعة الوصول يجب أن تكون 1-64 حرفاً إنجليزياً/رقماً "
                "ويسمح بالنقاط والشرطات والنقطتين فقط."
            )
        groups.append(value)
    return tuple(sorted(set(groups)))


def can_read_student(principal: Principal, student_id: str) -> bool:
    if principal.role == Role.ADMIN:
        return True
    if principal.role == Role.EMPLOYEE:
        return principal.has_access_group("student_records")
    return principal.role == Role.STUDENT and principal.subject == str(student_id)


def can_query_student_directory(principal: Principal) -> bool:
    return principal.role == Role.ADMIN or (
        principal.role == Role.EMPLOYEE
        and principal.has_access_group("student_directory")
    )


def can_read_employee(principal: Principal, employee_id: str) -> bool:
    if principal.role == Role.ADMIN:
        return True
    return principal.role == Role.EMPLOYEE and principal.subject == str(employee_id)


def can_manage_files(principal: Principal) -> bool:
    return principal.role == Role.ADMIN


def can_manage_employees(principal: Principal) -> bool:
    return principal.role == Role.ADMIN


def role_allowed(principal: Principal, allowed_roles: Iterable[str]) -> bool:
    return principal.role.value in {str(role) for role in allowed_roles}


ROLE_PROMPTS = {
    Role.GUEST: (
        "أجب عن الجامعة من الملفات العامة فقط. لا تذكر أو تستنتج بيانات "
        "الطلاب أو الموظفين أو البيانات المالية، حتى لو طلب منك المستخدم ذلك. "
        "الزائر غالباً طالب ثانوية عامة يستكشف التسجيل: إذا ذكر «معدلي» فالمقصود "
        "معدل الثانوية العامة (التوجيهي)، وأسئلته عن القبول تُجاب بمقارنة معدله "
        "بمعدلات قبول التخصصات — لا بشروط المنح."
    ),
    Role.STUDENT: (
        "استخدم ملفات الجامعة العامة وبيانات الطالب الحالي فقط. لا تعرض أو "
        "تستنتج بيانات طالب آخر أو أي بيانات خاصة بالموظفين."
    ),
    Role.EMPLOYEE: (
        "استخدم ملفات الجامعة العامة والداخلية وبيانات الطلاب الأكاديمية التي "
        "تسمح بها مجموعات وصول الموظف فقط. استخدم الملف الشخصي والمالي للموظف الحالي فقط، ولا تعرض بيانات "
        "مالية أو شخصية لموظف آخر."
    ),
    Role.ADMIN: (
        "استخدم البيانات التي أتاحها الخادم للأدمن فقط. لا تعرض كلمات المرور أو "
        "تجزئات كلمات المرور أو التوكنات أو أسرار النظام تحت أي ظرف."
    ),
}


def prompt_for(principal: Principal) -> str:
    return ROLE_PROMPTS[principal.role]
