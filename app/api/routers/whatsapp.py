"""
WhatsApp Cloud API webhook — the ONLY new HTTP surface of the integration.

Two endpoints at the root path Meta expects:

    GET  /webhook   → subscription handshake (hub.challenge)
    POST /webhook   → inbound messages

Design rules that keep this file thin and the rest of the project untouched:

* **The answer comes from the existing pipeline.** ``_answer_for`` calls
  ``bot.chat_as_principal`` — the exact method ``/api/chat/guest`` uses. No
  retrieval, prompt, or RAG code is duplicated or modified here.
* **Reply after the 200, never before it.** Meta expects a 2xx within seconds
  and re-delivers otherwise, while one RAG turn takes several seconds. The
  POST therefore acknowledges immediately and answers from a background task,
  which FastAPI runs in its threadpool — the same place the blocking chat
  routes already run.
* **Idempotent.** Retried deliveries repeat message ids; each id is answered
  once (app.whatsapp.is_duplicate).
"""

import json

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from app import config, file_catalog, whatsapp
from app.api.deps import get_bot
from app.chatbot import IUGChatbot
from app.log import get_logger
from app.ratelimit import RateLimiter
from app.rbac import Principal

log = get_logger("whatsapp")

router = APIRouter(tags=["WhatsApp"], include_in_schema=False)

# Per-phone flood protection: every accepted message costs an LLM call.
# Two windows on purpose — a burst limit for a stuck client or a script, and a
# daily ceiling, because 10/minute alone still permits thousands of paid calls
# a day from a single number.
_message_limiter = RateLimiter(
    config.WHATSAPP_RATE_LIMIT_PER_MIN,
    max_identities=config.RATE_LIMIT_MAX_IDENTITIES,
)
_daily_limiter = (
    RateLimiter(
        config.WHATSAPP_RATE_LIMIT_PER_DAY,
        window_seconds=86400,
        max_identities=config.RATE_LIMIT_MAX_IDENTITIES,
    )
    if config.WHATSAPP_RATE_LIMIT_PER_DAY > 0
    else None
)

BUSY_REPLY = (
    "أعتذر، الخدمة مشغولة قليلاً الآن. أعد إرسال سؤالك بعد دقيقة من فضلك."
)
DAILY_LIMIT_REPLY = (
    "وصلت للحد اليومي من الأسئلة عبر واتساب. تقدر تكمل من موقع الجامعة، "
    "أو تسأل مرة أخرى غداً، أو تتواصل مع عمادة القبول والتسجيل: "
    "regist@iugaza.edu.ps"
)
ERROR_REPLY = (
    "أعتذر، حدث خطأ مؤقت أثناء معالجة سؤالك. حاول مرة أخرى بعد قليل، "
    "أو تواصل مع عمادة القبول والتسجيل: regist@iugaza.edu.ps"
)
NOT_READY_REPLY = (
    "البوت يجهّز بياناته الآن ويحتاج دقيقة. أعد إرسال سؤالك بعدها من فضلك."
)


def reset_rate_limits() -> None:
    """Test hook — mirrors app.api.deps.reset_rate_limits."""
    _message_limiter.reset()
    if _daily_limiter is not None:
        _daily_limiter.reset()


# ── التحقق من الاشتراك ───────────────────────────────────────────────────

@router.get("/webhook", summary="تحقق اشتراك ويبهوك واتساب")
def verify_webhook(request: Request) -> PlainTextResponse:
    params = request.query_params
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")
    log.info("🔎 طلب تحقق ويبهوك: mode=%s", mode)

    if not whatsapp.is_enabled():
        log.warning("⚠️ رُفض التحقق: تكامل واتساب غير مفعّل (إعدادات ناقصة).")
        return PlainTextResponse("whatsapp integration disabled", status_code=503)
    if not whatsapp.verify_subscription(mode, token):
        log.warning("⛔ فشل تحقق الويبهوك: verify_token غير مطابق.")
        return PlainTextResponse("verification failed", status_code=403)

    log.info("✅ نجح تحقق الويبهوك — أُعيد hub.challenge إلى Meta.")
    return PlainTextResponse(challenge or "", status_code=200)


# ── استقبال الرسائل ──────────────────────────────────────────────────────

@router.post("/webhook", summary="استقبال رسائل واتساب")
async def receive_webhook(
    request: Request,
    background: BackgroundTasks,
    bot: IUGChatbot = Depends(get_bot),
) -> JSONResponse:
    # Refuse partial/unsigned integrations before buffering attacker bytes.
    if not whatsapp.is_enabled():
        log.warning("⛔ رُفض ويبهوك: إعداد واتساب غير مكتمل أو بلا app secret.")
        return JSONResponse({"status": "integration disabled"}, status_code=503)

    raw = await request.body()

    # Signature first: an unverified body must never be parsed as JSON.  The
    # integration is disabled entirely unless an app secret is configured.
    if not whatsapp.verify_signature(
        raw, request.headers.get("X-Hub-Signature-256")
    ):
        log.warning("⛔ رُفض ويبهوك: توقيع X-Hub-Signature-256 غير صالح.")
        return JSONResponse({"status": "invalid signature"}, status_code=403)

    try:
        payload = json.loads(raw.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        log.warning("⚠️ حمولة ويبهوك ليست JSON صالحاً — تم تجاهلها.")
        return JSONResponse({"status": "ignored"}, status_code=200)

    messages = whatsapp.parse_webhook(payload)
    if not messages:
        # Delivery/read/sent status callbacks land here — acknowledged and
        # dropped, exactly as required.
        log.debug("📭 ويبهوك بلا رسائل نصية (حالة تسليم/قراءة) — تم تجاهله.")
        return JSONResponse({"status": "ignored"}, status_code=200)

    for message in messages:
        if whatsapp.is_duplicate(message.message_id):
            log.info(
                "♻️ رسالة مكررة من %s — لن يُعاد الرد عليها.",
                whatsapp.mask_phone(message.wa_id),
            )
            continue
        log.info(
            "📥 رسالة %s من %s (%s).",
            message.kind, whatsapp.mask_phone(message.wa_id),
            message.name or "بلا اسم",
        )
        background.add_task(handle_message, bot, message)

    # 200 now; the answer is delivered by the background task.  Meta re-sends
    # anything not acknowledged within seconds, which a slow RAG turn would
    # otherwise trigger on every single question.
    return JSONResponse({"status": "received"}, status_code=200)


# ── المعالجة الخلفية ─────────────────────────────────────────────────────

def _answer_for(bot: IUGChatbot, message: whatsapp.IncomingMessage) -> str:
    """Reuse the website's own guest chat path — nothing bespoke.

    The principal is a GUEST (public files only), but its subject is a hashed
    phone number rather than a throwaway id, so app.sessions keeps this
    contact's history and follow-up questions («وكم للهندسة؟») resolve.
    """
    principal = Principal.guest(whatsapp.session_subject(message.wa_id))
    available = {item["collection"] for item in bot.get_uploaded_files_list()}
    allowed = file_catalog.allowed_collections(principal, available)
    result = bot.chat_as_principal(
        message.text, principal, allowed_collections=allowed
    )
    return str(result.get("answer") or "").strip()


def handle_message(bot: IUGChatbot, message: whatsapp.IncomingMessage) -> None:
    """Answer one message.  Never raises: an exception escaping a background
    task would be logged by Starlette and the user would be left in silence,
    so every failure path ends with a human reply."""
    client = whatsapp.WhatsAppClient()
    masked = whatsapp.mask_phone(message.wa_id)
    try:
        client.mark_read(message.message_id)

        allowed, retry_after = _message_limiter.check(message.wa_id)
        if not allowed:
            log.warning("🚦 تجاوز %s حد الدقيقة (%ss).", masked, retry_after)
            client.send_text(message.wa_id, BUSY_REPLY)
            return
        if _daily_limiter is not None:
            within_day, _ = _daily_limiter.check(message.wa_id)
            if not within_day:
                log.warning("🚦 تجاوز %s الحد اليومي للرسائل.", masked)
                client.send_text(message.wa_id, DAILY_LIMIT_REPLY)
                return

        if not message.is_text:
            log.info("🖼️ رسالة %s غير نصية من %s — رد إرشادي.", message.kind, masked)
            client.send_text(message.wa_id, whatsapp.unsupported_reply(message.kind))
            return

        log.info("🤖 توليد إجابة لـ%s…", masked)
        answer = _answer_for(bot, message)
        if not answer:
            answer = ERROR_REPLY
        client.send_text(message.wa_id, answer)
        log.info("✅ اكتمل الرد على %s (%d حرفاً).", masked, len(answer))
    except Exception as exc:  # noqa: BLE001 — background task must never die
        log.exception("❌ فشل الرد على %s: %s", masked, exc)
        try:
            reply = NOT_READY_REPLY if _is_not_ready(exc) else ERROR_REPLY
            client.send_text(message.wa_id, reply)
        except Exception:  # noqa: BLE001 — WhatsApp itself is unreachable
            log.exception("❌ تعذر حتى إرسال رسالة الاعتذار إلى %s.", masked)


def _is_not_ready(exc: Exception) -> bool:
    """RAG indexes still building → a "come back in a minute" reply is honest,
    while a generic error would make a healthy startup look broken."""
    return type(exc).__name__ in {"ServiceNotReadyError", "ServiceUnavailableError"}
