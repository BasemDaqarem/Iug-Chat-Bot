"""
WhatsApp Cloud API integration tests.

The integration is transport only, so these tests pin the contract with Meta
(handshake, signature, envelope shapes, idempotency, splitting) and the ONE
thing that matters internally: the answer comes from the existing
``chat_as_principal`` pipeline with a guest principal — never from new bespoke
chat logic.  No network is touched; the Graph client posts into a fake session.
"""

import hashlib
import hmac
import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import config, whatsapp
from app.api import create_app
from app.api.routers import whatsapp as whatsapp_router
from app.rbac import Role


VERIFY_TOKEN = "iug-verify-token"
APP_SECRET = "app-secret-value"


def signed(body: bytes, secret: str = APP_SECRET) -> str:
    return "sha256=" + hmac.new(
        secret.encode("utf-8"), body, hashlib.sha256
    ).hexdigest()


def message_payload(
    text: str = "كم مفتاح قبول الهندسة؟",
    *,
    message_id: str = "wamid.TEST1",
    wa_id: str = "970591234567",
    kind: str = "text",
) -> dict:
    message: dict = {"from": wa_id, "id": message_id, "timestamp": "1780000000",
                     "type": kind}
    if kind == "text":
        message["text"] = {"body": text}
    elif kind == "image":
        message["image"] = {"id": "media-1", "mime_type": "image/jpeg"}
    return {
        "object": "whatsapp_business_account",
        "entry": [{
            "id": "WABA-1",
            "changes": [{
                "field": "messages",
                "value": {
                    "messaging_product": "whatsapp",
                    "metadata": {"display_phone_number": "97059",
                                 "phone_number_id": "PHONE-1"},
                    "contacts": [{"profile": {"name": "محمود"}, "wa_id": wa_id}],
                    "messages": [message],
                },
            }],
        }],
    }


STATUS_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{
        "id": "WABA-1",
        "changes": [{
            "field": "messages",
            "value": {
                "messaging_product": "whatsapp",
                "metadata": {"phone_number_id": "PHONE-1"},
                "statuses": [{
                    "id": "wamid.STATUS1", "status": "delivered",
                    "timestamp": "1780000001", "recipient_id": "970591234567",
                }],
            },
        }],
    }],
}


class FakeChatBot:
    """Minimal stand-in exposing only what the WhatsApp path uses."""

    def __init__(self):
        self.calls = []
        self.answer = "مفتاح قبول الهندسة 80% للفرع العلمي."

    def get_uploaded_files_list(self):
        return [{"collection": "academic_programs", "chunks_count": 3,
                 "indexed": True}]

    def chat_as_principal(self, question, principal, *, allowed_collections,
                          client_history=None):
        self.calls.append((question, principal, allowed_collections))
        return {"answer": self.answer, "top_chunks": [], "source": "uploaded"}

    # surface used by unrelated routers/health so create_app stays happy
    data = {"programs": []}
    chunks = []

    def readiness(self):
        return {"status": "ready", "index_ready": True, "document_count": 1,
                "chunk_count": 0, "uploaded_chunk_count": 3,
                "index_version": "test", "failed_sources": [],
                "failed_refresh_sources": [], "initialization_error": None,
                "mongo_governance": {}}


class WhatsAppUnitTests(unittest.TestCase):
    """Pure functions: no FastAPI, no network."""

    def setUp(self):
        whatsapp.reset_dedup_cache()

    def test_subscription_verification_requires_exact_token_and_mode(self):
        with patch.object(config, "WHATSAPP_VERIFY_TOKEN", VERIFY_TOKEN):
            self.assertTrue(whatsapp.verify_subscription("subscribe", VERIFY_TOKEN))
            self.assertFalse(whatsapp.verify_subscription("subscribe", "wrong"))
            self.assertFalse(whatsapp.verify_subscription("unsubscribe", VERIFY_TOKEN))
            self.assertFalse(whatsapp.verify_subscription("subscribe", None))

    def test_signature_verification_matches_meta_scheme(self):
        body = b'{"object":"whatsapp_business_account"}'
        with patch.object(config, "WHATSAPP_APP_SECRET", APP_SECRET):
            self.assertTrue(whatsapp.verify_signature(body, signed(body)))
            self.assertFalse(whatsapp.verify_signature(body, signed(b"other")))
            self.assertFalse(whatsapp.verify_signature(body, "sha1=abc"))
            self.assertFalse(whatsapp.verify_signature(body, None))
        # بلا سرّ مضبوط لا يمكن اعتبار أي توقيع صالحاً
        with patch.object(config, "WHATSAPP_APP_SECRET", ""):
            self.assertFalse(whatsapp.verify_signature(body, signed(body)))

    def test_parse_extracts_sender_id_name_and_text(self):
        messages = whatsapp.parse_webhook(message_payload())
        self.assertEqual(len(messages), 1)
        message = messages[0]
        self.assertEqual(message.wa_id, "970591234567")
        self.assertEqual(message.message_id, "wamid.TEST1")
        self.assertEqual(message.name, "محمود")
        self.assertEqual(message.text, "كم مفتاح قبول الهندسة؟")
        self.assertTrue(message.is_text)
        self.assertEqual(message.phone_number_id, "PHONE-1")

    def test_status_and_malformed_callbacks_yield_no_messages(self):
        self.assertEqual(whatsapp.parse_webhook(STATUS_PAYLOAD), [])
        self.assertEqual(whatsapp.parse_webhook({}), [])
        self.assertEqual(whatsapp.parse_webhook({"entry": [{"changes": []}]}), [])

    def test_media_message_is_parsed_without_text_but_keeps_media_id(self):
        message = whatsapp.parse_webhook(message_payload(kind="image"))[0]
        self.assertEqual(message.kind, "image")
        self.assertFalse(message.is_text)
        self.assertEqual(message.media_id, "media-1")

    def test_duplicate_message_ids_are_answered_once(self):
        self.assertFalse(whatsapp.is_duplicate("wamid.X"))
        self.assertTrue(whatsapp.is_duplicate("wamid.X"))

    def test_session_subject_is_stable_hashed_and_keeps_server_history(self):
        with patch.object(config, "JWT_SECRET", "secret-a"):
            first = whatsapp.session_subject("970591234567")
            self.assertEqual(first, whatsapp.session_subject("970591234567"))
            self.assertNotEqual(first, whatsapp.session_subject("970599999999"))
            self.assertNotIn("970591234567", first)
        with patch.object(config, "JWT_SECRET", "secret-b"):
            self.assertNotEqual(first, whatsapp.session_subject("970591234567"))
        # A "guest:"-prefixed subject would be dropped by app.sessions, taking
        # every follow-up question's context with it.
        self.assertFalse(first.startswith("guest:"))

    def test_masking_hides_the_middle_of_the_number(self):
        self.assertEqual(whatsapp.mask_phone("970591234567"), "9705****567")
        self.assertEqual(whatsapp.mask_phone("123"), "***")

    def test_long_answers_split_on_boundaries_without_losing_text(self):
        answer = "\n\n".join(f"فقرة رقم {i} " + "ن" * 300 for i in range(30))
        parts = whatsapp.split_message(answer)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) <= whatsapp.MAX_TEXT_BODY for part in parts))
        # لا حرف ضائع: المحارف غير البيضاء نفسها بنفس الترتيب قبل التقسيم وبعده
        squeeze = lambda value: "".join(value.split())
        self.assertEqual(squeeze("".join(parts)), squeeze(answer))

    def test_short_answer_stays_one_message(self):
        self.assertEqual(whatsapp.split_message("مرحبا"), ["مرحبا"])
        self.assertEqual(whatsapp.split_message("   "), [])


class FakeResponse:
    status_code = 200

    def json(self):
        return {"messages": [{"id": "wamid.OUT"}]}


class FakeSession:
    def __init__(self):
        self.posts = []

    def post(self, url, headers=None, data=None, timeout=None):
        self.posts.append({
            "url": url, "headers": headers,
            "payload": json.loads(data.decode("utf-8")), "timeout": timeout,
        })
        return FakeResponse()


class WhatsAppClientTests(unittest.TestCase):

    def test_text_payload_shape_and_authorization(self):
        session = FakeSession()
        with patch.object(config, "WHATSAPP_GRAPH_URL", "https://graph.facebook.com"):
            client = whatsapp.WhatsAppClient(
                access_token="TOKEN", phone_number_id="PHONE-1",
                api_version="v23.0", session=session,
            )
            client.send_text("970591234567", "مرحبا")
        self.assertEqual(len(session.posts), 1)
        post = session.posts[0]
        self.assertEqual(
            post["url"],
            "https://graph.facebook.com/v23.0/PHONE-1/messages",
        )
        self.assertEqual(post["headers"]["Authorization"], "Bearer TOKEN")
        self.assertEqual(post["payload"], {
            "messaging_product": "whatsapp", "recipient_type": "individual",
            "to": "970591234567", "type": "text",
            "text": {"preview_url": False, "body": "مرحبا"},
        })

    def test_missing_credentials_raise_instead_of_posting(self):
        session = FakeSession()
        client = whatsapp.WhatsAppClient(
            access_token="", phone_number_id="", session=session
        )
        with self.assertRaises(whatsapp.WhatsAppSendError):
            client.send_text("970591234567", "مرحبا")
        self.assertEqual(session.posts, [])

    def test_extension_helpers_build_documented_payloads(self):
        session = FakeSession()
        client = whatsapp.WhatsAppClient(
            access_token="TOKEN", phone_number_id="PHONE-1", session=session
        )
        client.send_interactive_buttons(
            "970591234567", "اختر", [("cutoffs", "المفاتيح"), ("fees", "الرسوم")]
        )
        client.send_template("970591234567", "admission_reminder")
        client.send_media("970591234567", "document", media_id="doc-1")
        kinds = [post["payload"]["type"] for post in session.posts]
        self.assertEqual(kinds, ["interactive", "template", "document"])


class WhatsAppWebhookTests(unittest.TestCase):
    """HTTP surface through the real app factory with a fake bot injected."""

    def setUp(self):
        whatsapp.reset_dedup_cache()
        whatsapp_router.reset_rate_limits()
        self.bot = FakeChatBot()
        self.app = create_app(bot=self.bot)
        self.client = TestClient(self.app)
        self.client.__enter__()          # run lifespan (installs app.state.bot)
        self.addCleanup(self.client.__exit__, None, None, None)
        # حوكمة الملفات تقرأ من مونغو؛ الاختبارات هرمسية فتُستبدل بمُرشِّح
        # يسمح بكل ما رفعه البوت المزيّف (سلوك الزائر نفسه بلا شبكة).
        catalog = patch.object(
            whatsapp_router.file_catalog, "allowed_collections",
            lambda principal, available: set(available),
        )
        catalog.start()
        self.addCleanup(catalog.stop)
        self.sent = []

        class RecordingClient:
            def __init__(_self, *args, **kwargs):
                pass

            def mark_read(_self, message_id, typing=True):
                pass

            def send_text(_self, to, body, preview_url=False):
                self.sent.append((to, body))
                return [{}]

        self.recording_client = RecordingClient

    # -- handshake --------------------------------------------------------
    def test_get_webhook_returns_challenge_on_success(self):
        with patch.object(config, "WHATSAPP_VERIFY_TOKEN", VERIFY_TOKEN), \
             patch.object(config, "WHATSAPP_ACCESS_TOKEN", "TOKEN"), \
             patch.object(config, "WHATSAPP_PHONE_NUMBER_ID", "PHONE-1"):
            response = self.client.get("/webhook", params={
                "hub.mode": "subscribe",
                "hub.verify_token": VERIFY_TOKEN,
                "hub.challenge": "1158201444",
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "1158201444")

    def test_get_webhook_rejects_wrong_token(self):
        with patch.object(config, "WHATSAPP_VERIFY_TOKEN", VERIFY_TOKEN), \
             patch.object(config, "WHATSAPP_ACCESS_TOKEN", "TOKEN"), \
             patch.object(config, "WHATSAPP_PHONE_NUMBER_ID", "PHONE-1"):
            response = self.client.get("/webhook", params={
                "hub.mode": "subscribe", "hub.verify_token": "wrong",
                "hub.challenge": "1158201444",
            })
        self.assertEqual(response.status_code, 403)

    def test_get_webhook_is_disabled_without_credentials(self):
        with patch.object(config, "WHATSAPP_VERIFY_TOKEN", ""), \
             patch.object(config, "WHATSAPP_ACCESS_TOKEN", ""), \
             patch.object(config, "WHATSAPP_PHONE_NUMBER_ID", ""):
            response = self.client.get("/webhook", params={
                "hub.mode": "subscribe", "hub.verify_token": "x",
                "hub.challenge": "1",
            })
        self.assertEqual(response.status_code, 503)

    # -- inbound ----------------------------------------------------------
    def _post(self, payload: dict, *, secret: str = APP_SECRET,
              signature: str | None = None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Hub-Signature-256": signature or signed(body, secret),
        }
        with patch.object(config, "WHATSAPP_APP_SECRET", APP_SECRET), \
             patch.object(whatsapp, "WhatsAppClient", self.recording_client), \
             patch.object(whatsapp_router.whatsapp, "WhatsAppClient",
                          self.recording_client):
            return self.client.post("/webhook", content=body, headers=headers)

    def test_text_message_is_answered_through_the_existing_pipeline(self):
        response = self._post(message_payload())
        self.assertEqual(response.status_code, 200)
        # الإجابة جاءت من chat_as_principal نفسها لا من منطق جديد
        self.assertEqual(len(self.bot.calls), 1)
        question, principal, allowed = self.bot.calls[0]
        self.assertEqual(question, "كم مفتاح قبول الهندسة؟")
        self.assertEqual(principal.role, Role.GUEST)
        self.assertTrue(principal.subject.startswith("whatsapp:"))
        self.assertIn("academic_programs", allowed)
        self.assertEqual(self.sent, [("970591234567", self.bot.answer)])

    def test_invalid_signature_is_rejected_and_never_reaches_the_bot(self):
        response = self._post(message_payload(), signature="sha256=deadbeef")
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.bot.calls, [])
        self.assertEqual(self.sent, [])

    def test_status_callbacks_are_acknowledged_and_ignored(self):
        response = self._post(STATUS_PAYLOAD)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ignored")
        self.assertEqual(self.bot.calls, [])
        self.assertEqual(self.sent, [])

    def test_retried_delivery_answers_once(self):
        payload = message_payload(message_id="wamid.RETRY")
        self.assertEqual(self._post(payload).status_code, 200)
        self.assertEqual(self._post(payload).status_code, 200)
        self.assertEqual(len(self.bot.calls), 1)
        self.assertEqual(len(self.sent), 1)

    def test_non_text_message_gets_guidance_without_calling_the_llm(self):
        self._post(message_payload(kind="image", message_id="wamid.IMG"))
        self.assertEqual(self.bot.calls, [])
        self.assertEqual(len(self.sent), 1)
        self.assertIn("الصور", self.sent[0][1])

    def test_flood_from_one_number_is_throttled(self):
        with patch.object(whatsapp_router, "_message_limiter",
                          whatsapp_router.RateLimiter(2)):
            for index in range(4):
                self._post(message_payload(message_id=f"wamid.F{index}"))
        self.assertEqual(len(self.bot.calls), 2)
        self.assertEqual(len(self.sent), 4)
        self.assertIn("مشغولة", self.sent[-1][1])

    def test_pipeline_failure_still_answers_the_user_and_returns_200(self):
        def boom(*args, **kwargs):
            raise RuntimeError("LLM down")

        self.bot.chat_as_principal = boom
        response = self._post(message_payload(message_id="wamid.ERR"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("خطأ مؤقت", self.sent[0][1])

    def test_broken_json_body_is_acknowledged_not_crashed(self):
        body = b"not-json"
        with patch.object(config, "WHATSAPP_APP_SECRET", APP_SECRET):
            response = self.client.post(
                "/webhook", content=body,
                headers={"X-Hub-Signature-256": signed(body)},
            )
        self.assertEqual(response.status_code, 200)

    def test_existing_routes_are_untouched_by_the_integration(self):
        self.assertEqual(self.client.get("/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()


class WhatsAppDailyLimitTests(WhatsAppWebhookTests):
    """السقف اليومي فوق حدّ الدقيقة: حدّ الدقيقة وحده يسمح بآلاف الاستدعاءات
    المدفوعة يومياً من رقم واحد."""

    def test_daily_ceiling_stops_answering_with_a_clear_reply(self):
        with patch.object(whatsapp_router, "_message_limiter",
                          whatsapp_router.RateLimiter(100)), \
             patch.object(whatsapp_router, "_daily_limiter",
                          whatsapp_router.RateLimiter(3, window_seconds=86400)):
            for index in range(5):
                self._post(message_payload(message_id=f"wamid.D{index}"))
        self.assertEqual(len(self.bot.calls), 3)
        self.assertEqual(len(self.sent), 5)
        self.assertIn("للحد اليومي", self.sent[-1][1])
