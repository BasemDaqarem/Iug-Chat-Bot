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
from app.ratelimit import RateLimiter
from app.semantic_contract import install_semantic_contract
from app.semantic_diagnostics import install_semantic_planner_diagnostics
from app.semantic_plan_bridge import install_semantic_plan_bridge
from app.semantic_runtime_contract import install_semantic_runtime_contract
from app.semantic_set_contract import install_semantic_set_contract
from app.semantic_slot_contract import install_semantic_slot_contract
from app.tokens import InvalidTokenError
from app.rbac import Principal, Role

# The semantic model owns language understanding; deterministic code validates
# and canonicalizes that reading without replacing a valid subject with a stale
# historical anchor. The plan bridge projects only contract-validated subjects
# into the live QueryPlan. The set contract reconciles exact faculty programme
# sets; the slot contract is the final language/state authority and preserves
# only explicitly required history slots. The runtime contract then executes
# set completeness, clarification, evidence gates, and outside-university
# routing invariants. Diagnostics wrap the final effective result.
install_semantic_contract(chatbot_mod)
install_semantic_plan_bridge(chatbot_mod)
install_semantic_set_contract(chatbot_mod)
install_semantic_slot_contract(chatbot_mod)
install_semantic_runtime_contract(chatbot_mod)
install_semantic_planner_diagnostics(chatbot_mod)

_chat_limiter = RateLimiter(config.RATE_LIMIT_CHAT_PER_MIN)
_login_limiter = RateLimiter(config.RATE_LIMIT_LOGIN_PER_MIN)


def reset_rate_limits() -> None:
    """Clear all rate-limit counters (used by tests, which share a client IP)."""
    _chat_limiter.reset()
    _login_limiter.reset()


def get_bot(request: Request) -> IUGChatbot:
    bot = getattr(request.app.state, "bot", None)
    if bot is None:
        # Startup failed (e.g. MongoDB unreachable) — surface a clean 503
        # instead of an AttributeError from a half-initialized app.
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

    # Production/dev applications backed by the real chatbot validate the
    # account on every protected request. This makes password resets, role
    # changes, account suspension, and "end sessions" effective across all
    # workers instead of relying only on an in-process revocation map.
    # Injected test bots deliberately skip Mongo so API unit tests stay pure.
    if getattr(request.app.state, "verify_account_tokens", True):
        try:
            account = auth.get_user(principal.sub)
        except Exception as exc:
            raise ServiceUnavailableError(
                "تعذر التحقق من حالة الحساب حالياً — حاول لاحقاً."
            ) from exc
        if not account or not account.get("active", True):
            raise UnauthorizedError("الحساب غير متاح أو تم تعطيله.")
        if str(account.get("role", "")) != principal.role.value:
            raise UnauthorizedError("صلاحيات الحساب تغيرت — سجّل الدخول مجدداً.")
        current_epoch = int(account.get("token_epoch", 0) or 0)
        if current_epoch != int(principal.token_epoch or 0):
            raise UnauthorizedError("انتهت صلاحية الجلسة — سجّل الدخول مجدداً.")
    return principal


def require_roles(*roles: Role):
    allowed = set(roles)

    def dependency(request: Request) -> Principal:
        principal = get_current_principal(request)
        if principal.role not in allowed:
            raise ForbiddenError("لا تملك صلاحية تنفيذ هذه العملية.")
        return principal

    return dependency


def enforce_chat_rate_limit(request: Request) -> None:
    _chat_limiter.check(request.client.host if request.client else "unknown")


def enforce_login_rate_limit(request: Request) -> None:
    _login_limiter.check(request.client.host if request.client else "unknown")


def verify_admin_key(value: str | None) -> None:
    expected = config.ADMIN_API_KEY
    if not expected or not value or not hmac.compare_digest(value, expected):
        raise UnauthorizedError("مفتاح الإدارة غير صالح.")
