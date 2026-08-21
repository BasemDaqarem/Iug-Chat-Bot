"""
Cross-cutting HTTP middleware, wired in one place (create_app calls setup()).

  • CORS           — configurable via API_CORS_ORIGINS so the frontend origin
                     is an .env change, not a code change.
  • request timing — X-Process-Time response header + one access-log line per
                     request; chat calls hit external APIs (embeddings + LLM),
                     so per-request latency visibility matters.
  • GZip           — chat responses carry Arabic context chunks (very
                     compressible text); compression cuts payload size a lot
                     for slow connections. The token-by-token streaming route
                     is EXEMPT: gzip buffers to accumulate bytes before
                     flushing, which collapses a live stream back into one late
                     chunk — the exact bug that made streaming feel non-streamed.
"""

import json
import threading
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app import config
from app.log import get_logger

log = get_logger("api")


class _RequestBodyTooLarge(Exception):
    pass


async def _send_json(scope, receive, send, *, status: int, code: str, message: str,
                     headers: dict[str, str] | None = None) -> None:
    body = json.dumps(
        {"success": False, "error": {"code": code, "message": message}},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    response_headers = {
        "content-type": "application/json; charset=utf-8",
        "content-length": str(len(body)),
        "cache-control": "no-store",
        **(headers or {}),
    }
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (key.encode("latin-1"), value.encode("latin-1"))
            for key, value in response_headers.items()
        ],
    })
    await send({"type": "http.response.body", "body": body})


class RequestBodyLimitMiddleware:
    """Reject oversized webhook bodies before Starlette buffers them."""

    def __init__(self, app, *, webhook_max_bytes: int):
        self.app = app
        self.webhook_max_bytes = int(webhook_max_bytes)

    async def __call__(self, scope, receive, send):
        if not (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and scope.get("path") == "/webhook"
        ):
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        declared = headers.get("content-length")
        if declared:
            try:
                declared_too_large = int(declared) > self.webhook_max_bytes
            except ValueError:
                declared_too_large = True
            if declared_too_large:
                await _send_json(
                    scope, receive, send,
                    status=413,
                    code="PAYLOAD_TOO_LARGE",
                    message="حجم طلب الويبهوك أكبر من الحد المسموح.",
                )
                return

        consumed = 0

        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message.get("type") == "http.request":
                consumed += len(message.get("body") or b"")
                if consumed > self.webhook_max_bytes:
                    raise _RequestBodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestBodyTooLarge:
            await _send_json(
                scope, receive, send,
                status=413,
                code="PAYLOAD_TOO_LARGE",
                message="حجم طلب الويبهوك أكبر من الحد المسموح.",
            )


class ExpensiveWorkLimitMiddleware:
    """Process-wide admission for chat and webhook work.

    Per-user/IP rate limits stop ordinary abuse.  This gate also bounds total
    concurrent provider work when identities rotate or an upstream is slow.
    """

    def __init__(self, app, *, max_inflight: int):
        self.app = app
        self._slots = threading.BoundedSemaphore(max(1, int(max_inflight)))

    @staticmethod
    def _is_expensive(scope) -> bool:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            return False
        path = str(scope.get("path") or "")
        return path == "/webhook" or path == "/api/chat" or path.startswith(
            "/api/chat/"
        )

    async def __call__(self, scope, receive, send):
        if not self._is_expensive(scope):
            await self.app(scope, receive, send)
            return
        if not self._slots.acquire(blocking=False):
            await _send_json(
                scope, receive, send,
                status=503,
                code="CAPACITY_EXHAUSTED",
                message="الخدمة مشغولة الآن — حاول بعد لحظات.",
                headers={"retry-after": "2"},
            )
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self._slots.release()


class SelectiveGZipMiddleware(GZipMiddleware):
    """GZip everything EXCEPT streaming endpoints. Compressing a token stream
    holds bytes back until the compressor's buffer fills, destroying the
    incremental delivery, so those paths pass through uncompressed."""

    def __init__(self, app, *, exempt_suffixes=("/stream",), **kwargs):
        super().__init__(app, **kwargs)
        self._exempt = tuple(exempt_suffixes)

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("path", "").endswith(self._exempt):
            await self.app(scope, receive, send)   # bypass gzip → true streaming
            return
        await super().__call__(scope, receive, send)


async def timing_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.3f}"
    # ترويسات أمنية أساسية — التطبيق يقدّم واجهات HTML (دخول/أدمن) بنفسه.
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "base-uri 'self'; "
        "connect-src 'self'; "
        "font-src 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'; "
        "img-src 'self' data:; "
        "object-src 'none'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'",
    )
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), geolocation=(), microphone=()",
    )
    if config.API_ENV == "production":
        # The university reverse proxy terminates HTTPS. Browsers only honor
        # HSTS when this response reaches them over HTTPS.
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000",
        )
    if (
        request.url.path in {"/health", "/live", "/ready"}
        or request.url.path == "/api"
        or request.url.path.startswith("/api/")
    ):
        # Auth responses and user-specific data must never be stored by a
        # browser, CDN, or university reverse proxy.
        response.headers.setdefault("Cache-Control", "no-store")

    log_method = log.debug if request.url.path.startswith("/app/") else log.info
    log_method(
        "🌐 %s %s → %d (%.2fs)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


def setup(app: FastAPI) -> None:
    app.middleware("http")(timing_middleware)
    app.add_middleware(SelectiveGZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.API_CORS_ORIGINS,
        allow_credentials=False,  # flip on only with explicit origins (not "*")
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        ExpensiveWorkLimitMiddleware,
        max_inflight=config.RAG_MAX_INFLIGHT,
    )
    app.add_middleware(
        RequestBodyLimitMiddleware,
        webhook_max_bytes=config.WHATSAPP_MAX_BODY_BYTES,
    )
