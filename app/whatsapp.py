"""
WhatsApp Cloud API integration — TRANSPORT ONLY.

This module knows how to talk to Meta's Graph API and how to read its webhook
envelopes.  It knows NOTHING about retrieval, prompts, or answers: the router
hands an incoming question to the SAME ``IUGChatbot`` entry point the website
uses (``chat_as_principal``), so WhatsApp can never drift from the web answer.

Layering, mirroring the rest of the app:

    app/whatsapp.py            ← this file: parse / verify / send  (no FastAPI)
    app/api/routers/whatsapp.py← two thin endpoints + background dispatch

Everything here is designed to be extended without reopening the router:
``parse_webhook`` already classifies image/audio/document/interactive/button
messages into :class:`IncomingMessage`, and :class:`WhatsAppClient` exposes
``send_text`` / ``send_template`` / ``send_interactive_buttons`` /
``send_media`` over one payload sender.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import requests

from app import config
from app.cache import TTLCache
from app.http_util import error_detail, provider_label, status_hint
from app.log import get_logger

log = get_logger("whatsapp")

# Meta's hard limit for a text message body.  Longer answers are split on
# paragraph boundaries rather than truncated: a cutoff mid-table would hide
# faculties from the admission answers this bot is built to deliver.
MAX_TEXT_BODY = 4096

# Meta retries a webhook until it gets a 2xx, and duplicates arrive during
# retries or fan-out.  Message ids are unique per message, so a short TTL set
# makes delivery idempotent without any external store.
_processed_messages = TTLCache("whatsapp_dedup", maxsize=4096, ttl=6 * 3600)

_TEXT_KINDS = frozenset({"text", "button", "interactive"})

# Arabic replies for message kinds the university bot cannot read yet.  They
# live here (not in prompts) because they are transport limitations, not
# knowledge-base answers.
UNSUPPORTED_KIND_REPLIES = {
    "image": "أهلاً! ما زلت لا أستطيع قراءة الصور. اكتب سؤالك نصاً وسأجيبك عن معلومات الجامعة.",
    "audio": "أهلاً! لا أستطيع الاستماع للرسائل الصوتية بعد. اكتب سؤالك نصاً من فضلك.",
    "voice": "أهلاً! لا أستطيع الاستماع للرسائل الصوتية بعد. اكتب سؤالك نصاً من فضلك.",
    "video": "أهلاً! لا أستطيع مشاهدة الفيديو بعد. اكتب سؤالك نصاً من فضلك.",
    "document": "أهلاً! لا أستطيع فتح الملفات بعد. اكتب سؤالك نصاً وسأساعدك.",
    "sticker": "أهلاً! اكتب سؤالك عن الجامعة نصاً وسأجيبك.",
    "location": "أهلاً! اكتب سؤالك عن الجامعة نصاً وسأجيبك.",
    "contacts": "أهلاً! اكتب سؤالك عن الجامعة نصاً وسأجيبك.",
}
DEFAULT_UNSUPPORTED_REPLY = (
    "أهلاً بك! أستطيع مساعدتك في أسئلة الجامعة المكتوبة نصاً. "
    "اكتب سؤالك وسأجيبك."
)


# ── إعدادات ──────────────────────────────────────────────────────────────
# Values are read through functions (not module constants) so tests and an
# admin hot-reload can monkeypatch app.config without reimporting this module.

def is_enabled() -> bool:
    """Whether the integration has a complete, authenticated configuration."""
    return bool(
        config.WHATSAPP_ACCESS_TOKEN
        and config.WHATSAPP_PHONE_NUMBER_ID
        and config.WHATSAPP_VERIFY_TOKEN
        and config.WHATSAPP_APP_SECRET
    )


def graph_messages_url() -> str:
    base = config.WHATSAPP_GRAPH_URL.rstrip("/")
    return (
        f"{base}/{config.WHATSAPP_API_VERSION}"
        f"/{config.WHATSAPP_PHONE_NUMBER_ID}/messages"
    )


# ── هوية المستخدم وخصوصيته ───────────────────────────────────────────────

def mask_phone(msisdn: str) -> str:
    """`972591234567` → `9725****567` — logs must never carry a full number."""
    value = str(msisdn or "")
    if len(value) <= 7:
        return "***"
    return f"{value[:4]}****{value[-3:]}"


def session_subject(msisdn: str) -> str:
    """Stable, non-reversible per-phone conversation key.

    The subject becomes the Mongo session id, so hashing keeps raw phone
    numbers out of stored history while still giving each contact a continuous
    conversation — elliptical follow-ups («والهندسة؟» after a cutoff answer)
    only work when the previous turns are retrievable.

    It deliberately does NOT start with ``guest:``: app.sessions treats that
    prefix as a throwaway per-request identity and stores nothing for it.
    """
    digest = hmac.new(
        config.JWT_SECRET.encode("utf-8"),
        str(msisdn or "").encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"whatsapp:{digest[:32]}"


# ── التحقق من Meta ───────────────────────────────────────────────────────

def verify_subscription(mode: str | None, token: str | None) -> bool:
    """GET /webhook handshake.  Constant-time compare: a token checked with
    ``==`` leaks its prefix through response timing."""
    expected = config.WHATSAPP_VERIFY_TOKEN
    if not expected or mode != "subscribe" or not token:
        return False
    return hmac.compare_digest(str(token), str(expected))


def verify_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Validate ``X-Hub-Signature-256`` (HMAC-SHA256 of the RAW body, keyed by
    the app secret).  Without this anyone who learns the public webhook URL can
    inject messages and burn LLM credit, so the router refuses unsigned POSTs
    whenever an app secret is configured."""
    secret = config.WHATSAPP_APP_SECRET
    if not secret:
        return False
    header = str(signature_header or "")
    if not header.startswith("sha256="):
        return False
    expected = hmac.new(
        secret.encode("utf-8"), raw_body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(header[len("sha256="):].strip(), expected)


# ── تحليل حمولة الويبهوك ─────────────────────────────────────────────────

@dataclass(frozen=True)
class IncomingMessage:
    """One inbound WhatsApp message, normalized.

    ``kind`` keeps Meta's own type so future media support is a router change
    only; ``media_id`` is already extracted for that day.
    """

    wa_id: str                     # sender phone number (Meta's "from")
    message_id: str
    text: str
    kind: str = "text"
    name: str | None = None
    timestamp: str | None = None
    phone_number_id: str | None = None
    media_id: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def is_text(self) -> bool:
        return bool(self.text.strip())


def _extract_text(message: Mapping[str, Any], kind: str) -> tuple[str, str | None]:
    """Return (text, media_id) for a message of the given kind."""
    if kind == "text":
        return str((message.get("text") or {}).get("body") or ""), None
    if kind == "button":
        # Quick-reply from a template button behaves like typed text.
        return str((message.get("button") or {}).get("text") or ""), None
    if kind == "interactive":
        interactive = message.get("interactive") or {}
        for key in ("button_reply", "list_reply"):
            reply = interactive.get(key) or {}
            title = str(reply.get("title") or "").strip()
            if title:
                return title, None
        return "", None
    media = message.get(kind)
    if isinstance(media, Mapping):
        # A captioned photo («صورة الشهادة + كم مفتاح الطب؟») carries a real
        # question: answer the caption instead of replying "I can't read
        # images" to someone who did write their question.
        return str(media.get("caption") or ""), str(media.get("id") or "") or None
    return "", None


def parse_webhook(payload: Mapping[str, Any]) -> list[IncomingMessage]:
    """Pull user messages out of a webhook envelope.

    Everything that is not a message is ignored by construction: delivery /
    read / sent statuses live under ``value.statuses`` and errors under
    ``value.errors``, and neither is read here.  Malformed envelopes yield an
    empty list instead of raising — a webhook handler must never 500 on a shape
    Meta decides to add later.
    """
    messages: list[IncomingMessage] = []
    try:
        entries = payload.get("entry") or []
        for entry in entries:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                if change.get("field") not in (None, "messages"):
                    continue
                inbound = value.get("messages") or []
                if not inbound:
                    continue  # status/read/delivery callback → nothing to answer
                metadata = value.get("metadata") or {}
                names = {
                    str(contact.get("wa_id")): str(
                        (contact.get("profile") or {}).get("name") or ""
                    ) or None
                    for contact in (value.get("contacts") or [])
                    if contact.get("wa_id")
                }
                for message in inbound:
                    wa_id = str(message.get("from") or "")
                    message_id = str(message.get("id") or "")
                    if not wa_id or not message_id:
                        continue
                    kind = str(message.get("type") or "text")
                    text, media_id = _extract_text(message, kind)
                    messages.append(IncomingMessage(
                        wa_id=wa_id,
                        message_id=message_id,
                        text=text,
                        kind=kind,
                        name=names.get(wa_id),
                        timestamp=str(message.get("timestamp") or "") or None,
                        phone_number_id=str(
                            metadata.get("phone_number_id") or ""
                        ) or None,
                        media_id=media_id,
                        raw=message,
                    ))
    except AttributeError:
        # A payload whose shape is not the documented dict-of-lists at all.
        log.warning("⚠️ حمولة ويبهوك بصيغة غير متوقعة — تم تجاهلها.")
        return []
    return messages


def is_duplicate(message_id: str) -> bool:
    """True when this message id was already accepted for processing."""
    if not message_id:
        return False
    if _processed_messages.get(message_id) is not None:
        return True
    _processed_messages.set(message_id, True)
    return False


def reset_dedup_cache() -> None:
    """Test hook — clears the idempotency set."""
    _processed_messages.clear()


def unsupported_reply(kind: str) -> str:
    return UNSUPPORTED_KIND_REPLIES.get(kind, DEFAULT_UNSUPPORTED_REPLY)


# ── تقسيم الردود الطويلة ─────────────────────────────────────────────────

def split_message(text: str, limit: int = MAX_TEXT_BODY) -> list[str]:
    """Split a long answer into WhatsApp-sized parts on natural boundaries.

    Order of preference: blank line → single newline → sentence end → hard cut.
    The admission-table answer (11 faculties) is ~4.3k characters, so this path
    is exercised by a real, common question, not a hypothetical one.
    """
    body = (text or "").strip()
    if not body:
        return []
    if len(body) <= limit:
        return [body]

    parts: list[str] = []
    remaining = body
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = max(
            window.rfind("\n\n"),
            window.rfind("\n"),
            window.rfind(". "),
            window.rfind("۔ "),
        )
        if cut < limit // 3:      # no sane boundary → hard cut, never lose text
            cut = limit
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return [part for part in parts if part]


# ── العميل ───────────────────────────────────────────────────────────────

class WhatsAppSendError(RuntimeError):
    """Graph API refused a send.  Callers log it; the webhook still returns
    200 to Meta because retrying a failed *outbound* send would only replay
    the inbound message."""


class WhatsAppClient:
    """Thin Cloud API client.

    One ``_post`` carries auth/timeout/error translation; every message type is
    a payload builder on top of it, which is what keeps templates, interactive
    messages and media a few lines away instead of a refactor.
    """

    def __init__(
        self,
        *,
        access_token: str | None = None,
        phone_number_id: str | None = None,
        api_version: str | None = None,
        session: requests.Session | None = None,
        timeout: int | None = None,
    ) -> None:
        self.access_token = access_token or config.WHATSAPP_ACCESS_TOKEN
        self.phone_number_id = (
            phone_number_id or config.WHATSAPP_PHONE_NUMBER_ID
        )
        self.api_version = api_version or config.WHATSAPP_API_VERSION
        self.timeout = timeout or config.WHATSAPP_REQUEST_TIMEOUT_SECONDS
        self._session = session or requests

    @property
    def messages_url(self) -> str:
        base = config.WHATSAPP_GRAPH_URL.rstrip("/")
        return f"{base}/{self.api_version}/{self.phone_number_id}/messages"

    def _post(self, payload: Mapping[str, Any]) -> dict:
        if not self.access_token or not self.phone_number_id:
            raise WhatsAppSendError(
                "إعدادات واتساب ناقصة: WHATSAPP_ACCESS_TOKEN أو "
                "WHATSAPP_PHONE_NUMBER_ID غير مضبوطين."
            )
        try:
            response = self._session.post(
                self.messages_url,
                headers={
                    "Authorization": f"Bearer {self.access_token}",
                    "Content-Type": "application/json",
                },
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            provider = provider_label(self.messages_url, "graph.facebook.com")
            raise WhatsAppSendError(f"تعذر الاتصال بـ{provider}: {exc}") from exc
        if response.status_code >= 400:
            provider = provider_label(self.messages_url, "graph.facebook.com")
            raise WhatsAppSendError(
                f"{provider} رفض الإرسال ({response.status_code}): "
                f"{error_detail(response)}{status_hint(response.status_code)}"
            )
        try:
            return response.json()
        except ValueError:
            return {}

    # -- الأنواع المدعومة اليوم ------------------------------------------
    def send_text(self, to: str, body: str, *, preview_url: bool = False) -> list[dict]:
        """Send an answer, split across as many messages as WhatsApp requires."""
        parts = split_message(body)
        results = []
        for index, part in enumerate(parts, 1):
            results.append(self._post({
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to,
                "type": "text",
                "text": {"preview_url": preview_url, "body": part},
            }))
            log.info(
                "📤 أُرسل الجزء %d/%d إلى %s (%d حرفاً).",
                index, len(parts), mask_phone(to), len(part),
            )
        return results

    def mark_read(self, message_id: str, *, typing: bool = True) -> None:
        """Best-effort read receipt (+ typing bubble).  Never raises: a missing
        blue tick must not cost the user their answer."""
        payload: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id,
        }
        if typing:
            payload["typing_indicator"] = {"type": "text"}
        try:
            self._post(payload)
        except WhatsAppSendError as exc:
            log.debug("تعذر تعليم الرسالة كمقروءة: %s", exc)

    # -- امتدادات جاهزة (تُستدعى عند الحاجة، بلا تعديل الراوتر) ------------
    def send_template(
        self, to: str, name: str, *, language: str = "ar",
        components: Iterable[Mapping[str, Any]] | None = None,
    ) -> dict:
        """Template message — the only way to start a conversation OUTSIDE the
        24-hour customer-service window (e.g. admission-deadline reminders)."""
        template: dict[str, Any] = {
            "name": name, "language": {"code": language},
        }
        if components:
            template["components"] = list(components)
        return self._post({
            "messaging_product": "whatsapp", "recipient_type": "individual",
            "to": to, "type": "template", "template": template,
        })

    def send_interactive_buttons(
        self, to: str, body: str, buttons: Iterable[tuple[str, str]],
        *, header: str | None = None, footer: str | None = None,
    ) -> dict:
        """Up to three reply buttons — ``buttons`` is [(id, title), …]."""
        interactive: dict[str, Any] = {
            "type": "button",
            "body": {"text": body[:1024]},
            "action": {
                "buttons": [
                    {"type": "reply", "reply": {"id": bid, "title": title[:20]}}
                    for bid, title in list(buttons)[:3]
                ]
            },
        }
        if header:
            interactive["header"] = {"type": "text", "text": header[:60]}
        if footer:
            interactive["footer"] = {"text": footer[:60]}
        return self._post({
            "messaging_product": "whatsapp", "recipient_type": "individual",
            "to": to, "type": "interactive", "interactive": interactive,
        })

    def send_media(
        self, to: str, kind: str, *, media_id: str | None = None,
        link: str | None = None, caption: str | None = None,
        filename: str | None = None,
    ) -> dict:
        """Send image/document/audio/video by uploaded media id or public link."""
        if kind not in {"image", "document", "audio", "video", "sticker"}:
            raise WhatsAppSendError(f"نوع وسائط غير مدعوم: {kind}")
        media: dict[str, Any] = {}
        if media_id:
            media["id"] = media_id
        elif link:
            media["link"] = link
        else:
            raise WhatsAppSendError("send_media يحتاج media_id أو link.")
        if caption and kind in {"image", "document", "video"}:
            media["caption"] = caption
        if filename and kind == "document":
            media["filename"] = filename
        return self._post({
            "messaging_product": "whatsapp", "recipient_type": "individual",
            "to": to, "type": kind, kind: media,
        })


__all__ = [
    "IncomingMessage",
    "WhatsAppClient",
    "WhatsAppSendError",
    "graph_messages_url",
    "is_duplicate",
    "is_enabled",
    "mask_phone",
    "parse_webhook",
    "reset_dedup_cache",
    "session_subject",
    "split_message",
    "unsupported_reply",
    "verify_signature",
    "verify_subscription",
]
