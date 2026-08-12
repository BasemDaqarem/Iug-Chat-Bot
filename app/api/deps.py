"""
FastAPI dependencies.

The chatbot is one heavy, long-lived object (Mongo data + embedding indexes
in memory). It is created ONCE at startup (see create_app's lifespan) and
handed to routes through this dependency — routes never construct services
themselves, which keeps them thin and lets tests inject a fake bot.
"""

import hmac

from fastapi import Request

from app import auth, chatbot as chatbot_mod, config, tokens
from app.api.errors import (
    ForbiddenError,
    ServiceUnavailableError,
    TooManyRequestsError,
    UnauthorizedError,
)
from app.chatbot import IUGChatbot
from app.rag_lifecycle import install_rag_lifecycle
from app.ratelimit import RateLimiter
from app.semantic_pipeline import install_semantic_pipeline
from app.semantic_runtime_contract import install_semantic_runtime_adapters
from app.stage3_reliability_contract import install_stage3_retrieval_guards
from app.tokens import InvalidTokenError
from app.rbac import Principal, Role

# Shared lifecycle methods have exactly two owners: Semantic produces one
# immutable decision, then RAG executes its QueryPlan.  The two adapters guard
# distinct direct-route/metadata-store boundaries and never reinterpret meaning.
install_semantic_pipeline(chatbot_mod)
install_rag_lifecycle(chatbot_mod)
install_semantic_runtime_adapters(chatbot_mod)
install_stage3_retrieval_guards(chatbot_mod)

_chat_limiter = RateLimiter(config.RATE_LIMIT_CHAT_PER_MIN)
_login_limiter = RateLimiter(config.RATE_LIMIT_LOGIN_PER_MIN)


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
        except (TypeError, ValueError) as exc:
            raise UnauthorizedError("بيانات الجلسة غير صالحة — سجّل الدخول من جديد.") from exc
        if account_role != principal.role or account_version != principal.token_version:
            raise UnauthorizedError("تم إنهاء هذه الجلسة — سجّل الدخول من جديد.")
        request.state.auth_account = account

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
    """Compatibility gate for the legacy file endpoints."""
    principal = get_current_principal(request)
    if principal.role == Role.ADMIN:
        account = getattr(request.state, "auth_account", None)
        if account is not None and account.get("must_change_password", False):
            raise ForbiddenError(
                "يجب تغيير كلمة المرور المؤقتة قبل استخدام لوحة الإدارة.",
                code="PASSWORD_CHANGE_REQUIRED",
            )
        return
    provided = request.headers.get("X-Admin-Key", "")
    if not config.ADMIN_API_KEY or not hmac.compare_digest(provided, config.ADMIN_API_KEY):
        raise ForbiddenError("عملية إدارية — تتطلب مفتاح إدارة صحيحاً (X-Admin-Key).")
