"""
FastAPI dependencies.

The chatbot is one heavy, long-lived object (Mongo data + embedding indexes
in memory). It is created ONCE at startup (see create_app's lifespan) and
handed to routes through this dependency — routes never construct services
themselves, which keeps them thin and lets tests inject a fake bot.
"""

from fastapi import Request

from app import auth, config, tokens
from app.api.errors import (
    ForbiddenError,
    ServiceUnavailableError,
    TooManyRequestsError,
    UnauthorizedError,
)
from app.chatbot import IUGChatbot
from app.ratelimit import RateLimiter
from app.tokens import InvalidTokenError
from app.rbac import Principal, Role, normalize_access_groups

_chat_limiter = RateLimiter(
    config.RATE_LIMIT_CHAT_PER_MIN,
    max_identities=config.RATE_LIMIT_MAX_IDENTITIES,
)
_login_limiter = RateLimiter(
    config.RATE_LIMIT_LOGIN_PER_MIN,
    max_identities=config.RATE_LIMIT_MAX_IDENTITIES,
)


def reset_rate_limits() -> None:
    """Clear all rate-limit counters (used by tests, which share a client IP)."""
    _chat_limiter.reset()
    _login_limiter.reset()


def get_bot(request: Request) -> IUGChatbot:
    bot = getattr(request.app.state, "bot", None)
    if bot is None:
        raise ServiceUnavailableError("الخدمة لم تكتمل تهيئتها بعد — حاول لاحقاً.")
    return bot


def get_current_principal(request: Request) -> Principal:
    """Build the caller identity exclusively from a verified Bearer JWT."""
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise UnauthorizedError("مطلوب تسجيل الدخول — لا يوجد توكن جلسة.")
    try:
        principal = tokens.decode_principal(token.strip())
    except InvalidTokenError as exc:
        raise UnauthorizedError(exc.message)

    if getattr(request.app.state, "verify_account_tokens", True):
        try:
            account = auth.find_account(principal.subject)
        except Exception as exc:
            raise ServiceUnavailableError(
                "تعذّر التحقق من الجلسة حاليًا — حاول لاحقًا."
            ) from exc
        if account is None or not account.get("active", True):
            raise UnauthorizedError("الحساب غير موجود أو موقوف — سجّل الدخول من جديد.")
        try:
            account_role = Role(str(account.get("role") or Role.STUDENT.value))
            account_version = int(account.get("token_version", 1))
            account_groups = normalize_access_groups(
                account.get("access_groups") or []
            )
        except (TypeError, ValueError) as exc:
            raise UnauthorizedError("بيانات الجلسة غير صالحة — سجّل الدخول من جديد.") from exc
        if account_role != principal.role or account_version != principal.token_version:
            raise UnauthorizedError("تم إنهاء هذه الجلسة — سجّل الدخول من جديد.")
        request.state.auth_account = account
        principal = Principal(
            principal.subject,
            principal.role,
            principal.token_version,
            account_groups,
        )

    return principal


def get_current_student(request: Request) -> str:
    """Backward-compatible dependency for student-only routes."""
    principal = get_current_principal(request)
    if principal.role != Role.STUDENT:
        raise ForbiddenError("هذه العملية متاحة للطلاب فقط.")
    return principal.subject


def require_employee_or_admin(request: Request) -> Principal:
    principal = get_current_principal(request)
    if principal.role not in {Role.EMPLOYEE, Role.ADMIN}:
        raise ForbiddenError("هذه العملية متاحة للموظفين والأدمن فقط.")
    return principal


def require_admin_role(request: Request) -> Principal:
    principal = get_current_principal(request)
    if principal.role != Role.ADMIN:
        raise ForbiddenError("هذه العملية تتطلب صلاحية الأدمن.")
    account = getattr(request.state, "auth_account", None)
    if account is not None and account.get("must_change_password", False):
        raise ForbiddenError(
            "يجب تغيير كلمة المرور المؤقتة قبل استخدام لوحة الإدارة.",
            code="PASSWORD_CHANGE_REQUIRED",
        )
    return principal


def rate_limited_student(request: Request) -> str:
    student_id = get_current_student(request)
    allowed, retry = _chat_limiter.check(f"chat:{student_id}")
    if not allowed:
        raise TooManyRequestsError(
            "طلبات كثيرة خلال وقت قصير — تمهّل قليلاً ثم أعد المحاولة.", retry_after=retry
        )
    return student_id


def rate_limited_principal(request: Request) -> Principal:
    principal = get_current_principal(request)
    allowed, retry = _chat_limiter.check(f"chat:{principal.subject}")
    if not allowed:
        raise TooManyRequestsError(
            "طلبات كثيرة خلال وقت قصير — تمهّل قليلاً ثم أعد المحاولة.", retry_after=retry
        )
    return principal


def guest_chat_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    allowed, retry = _chat_limiter.check(f"chat-ip:{ip}")
    if not allowed:
        raise TooManyRequestsError(
            "طلبات كثيرة خلال وقت قصير — تمهّل قليلاً ثم أعد المحاولة.", retry_after=retry
        )


def login_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    allowed, retry = _login_limiter.check(f"login:{ip}")
    if not allowed:
        raise TooManyRequestsError(
            "محاولات دخول كثيرة — انتظر قليلاً ثم حاول مجدداً.", retry_after=retry
        )


def require_admin(request: Request) -> None:
    """Compatibility name; privilege always comes from the fresh account role."""
    require_admin_role(request)


def require_legacy_file_mutation(request: Request) -> None:
    """Keep old routes available for local migration, never in production."""
    require_admin_role(request)
    if config.API_ENV == "production":
        raise ForbiddenError(
            "مسارات الملفات القديمة معطلة في الإنتاج؛ استخدم واجهة النسخ والنشر المدارة."
        )
