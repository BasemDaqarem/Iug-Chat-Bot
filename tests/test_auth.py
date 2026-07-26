"""
Auth tests — the service (bcrypt hashing/verification) and the endpoints
(login/register with the unified error envelope), all against a fake in-memory
collection so no real MongoDB is touched.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import auth
from app.api import create_app
from tests.test_api import FakeBot


class FakeCollection:
    """Minimal Mongo-collection stand-in for students_auth."""

    def __init__(self, docs=None):
        self.docs = [dict(doc) for doc in (docs or [])]
        for index, doc in enumerate(self.docs, start=1):
            doc.setdefault("_id", index)

    def find_one(self, query):
        return next(
            (
                doc
                for doc in self.docs
                if all(doc.get(key) == value for key, value in query.items())
            ),
            None,
        )

    def insert_one(self, doc):
        stored = dict(doc)
        stored.setdefault("_id", len(self.docs) + 1)
        self.docs.append(stored)
        return SimpleNamespace(inserted_id=stored["_id"])

    def update_one(self, query, update):
        doc = self.find_one(query)
        if doc is None:
            return SimpleNamespace(matched_count=0, modified_count=0)
        for path, value in update.get("$set", {}).items():
            target = doc
            parts = path.split(".")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        return SimpleNamespace(matched_count=1, modified_count=1)


# ═════════════════════════════════════════════════════════════════════════
#  Service layer (real bcrypt)
# ═════════════════════════════════════════════════════════════════════════


class TestAuthService(unittest.TestCase):

    def test_hash_is_bcrypt_and_verifies(self):
        h = auth.hash_password("s3cret")
        self.assertTrue(h.startswith("$2"))          # bcrypt
        self.assertTrue(auth.verify_password("s3cret", h))
        self.assertFalse(auth.verify_password("wrong", h))

    def test_verify_bad_hash_is_false_not_error(self):
        self.assertFalse(auth.verify_password("x", ""))
        self.assertFalse(auth.verify_password("x", "not-a-hash"))

    def test_authenticate_flow(self):
        col = FakeCollection([{"student_id": "12345",
                               "password_hash": auth.hash_password("pin1234"),
                               "profile": {"name": "طالب"}}])
        with patch.object(auth, "_col", return_value=col):
            self.assertIsNotNone(auth.authenticate("12345", "pin1234"))
            self.assertIsNone(auth.authenticate("12345", "bad"))     # wrong pass
            self.assertIsNone(auth.authenticate("00000", "pin1234"))  # no account


# ═════════════════════════════════════════════════════════════════════════
#  Endpoints
# ═════════════════════════════════════════════════════════════════════════


class AuthApiBase(unittest.TestCase):

    def setUp(self):
        from app.api import deps
        deps.reset_rate_limits()          # tests share a client IP
        self.col = FakeCollection([{
            "student_id": "12345",
            "password_hash": auth.hash_password("pin1234"),
            "profile": {"name": "محمد أحمد", "major": "هندسة", "gpa": 88.5, "rank": 3},
        }])
        self._patch = patch.object(auth, "_col", return_value=self.col)
        self._patch.start()
        self.addCleanup(self._patch.stop)

        self.client = TestClient(create_app(bot=FakeBot()))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    @staticmethod
    def registration(**overrides):
        payload = {
            "student_id": "67890",
            "password": "pin1234",
            "name": "سالم",
            "major": "هندسة الحاسوب",
            "gpa": 83.5,
            "rank": 12,
            "academic_status": "regular",
        }
        payload.update(overrides)
        return payload


class TestLogin(AuthApiBase):

    def test_login_success_returns_profile(self):
        r = self.client.post("/api/auth/login", json={"student_id": "12345", "password": "pin1234"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["student_id"], "12345")
        self.assertEqual(body["profile"]["name"], "محمد أحمد")
        self.assertEqual(body["profile"]["gpa"], 88.5)

    def test_login_issues_valid_token(self):
        from app.tokens import decode_token
        r = self.client.post("/api/auth/login", json={"student_id": "12345", "password": "pin1234"})
        body = r.json()
        self.assertEqual(body["token_type"], "bearer")
        self.assertEqual(decode_token(body["access_token"]), "12345")  # token proves identity

    def test_wrong_password_is_401_envelope(self):
        r = self.client.post("/api/auth/login", json={"student_id": "12345", "password": "nope"})
        self.assertEqual(r.status_code, 401)
        body = r.json()
        self.assertFalse(body["success"])
        self.assertEqual(body["error"]["code"], "UNAUTHORIZED")
        # generic message — must NOT reveal which field was wrong
        self.assertNotIn("كلمة المرور فقط", body["error"]["message"])

    def test_unknown_id_is_401(self):
        r = self.client.post("/api/auth/login", json={"student_id": "99999", "password": "pin1234"})
        self.assertEqual(r.status_code, 401)

    def test_non_numeric_id_is_422_with_field(self):
        r = self.client.post("/api/auth/login", json={"student_id": "abc", "password": "pin1234"})
        self.assertEqual(r.status_code, 422)
        fields = [d["field"] for d in r.json()["error"]["details"]]
        self.assertIn("student_id", fields)

    def test_short_password_is_422(self):
        r = self.client.post("/api/auth/login", json={"student_id": "12345", "password": "1"})
        self.assertEqual(r.status_code, 422)


class TestLoginRateLimit(AuthApiBase):

    def test_login_is_throttled_after_too_many_attempts(self):
        from app.api import deps
        with patch.object(deps._login_limiter, "max", 3):
            deps._login_limiter.reset()
            for _ in range(3):
                self.client.post("/api/auth/login", json={"student_id": "12345", "password": "wrong"})
            r = self.client.post("/api/auth/login", json={"student_id": "12345", "password": "wrong"})
        self.assertEqual(r.status_code, 429)          # brute-force blunted
        self.assertEqual(r.json()["error"]["code"], "RATE_LIMITED")


class TestChangePassword(unittest.TestCase):

    def setUp(self):
        from app import tokens
        from app.api import deps

        deps.reset_rate_limits()
        tokens._minimum_token_versions.clear()
        self.addCleanup(tokens._minimum_token_versions.clear)

        self.col = FakeCollection([{
            "user_id": "ADMIN-1",
            "role": "admin",
            "active": True,
            "token_version": 1,
            "must_change_password": True,
            "password_hash": auth.hash_password("TempPass123"),
            "profile": {"name": "مدير النظام"},
        }])
        self._patch = patch.object(auth, "_col", return_value=self.col)
        self._patch.start()
        self.addCleanup(self._patch.stop)

        app = create_app(bot=FakeBot())
        app.state.verify_account_tokens = True
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def login(self, password="TempPass123"):
        return self.client.post(
            "/api/auth/login",
            json={"identifier": "ADMIN-1", "password": password},
        )

    @staticmethod
    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    def test_first_admin_login_requires_password_change(self):
        login = self.login()
        self.assertEqual(login.status_code, 200)
        self.assertTrue(login.json()["must_change_password"])

        blocked = self.client.get(
            "/api/admin/employees",
            headers=self.bearer(login.json()["access_token"]),
        )
        self.assertEqual(blocked.status_code, 403)
        self.assertEqual(
            blocked.json()["error"]["code"],
            "PASSWORD_CHANGE_REQUIRED",
        )

    def test_change_password_rotates_token_and_unlocks_admin(self):
        login = self.login()
        old_token = login.json()["access_token"]
        changed = self.client.post(
            "/api/auth/change-password",
            json={
                "current_password": "TempPass123",
                "new_password": "FinalPass456",
            },
            headers=self.bearer(old_token),
        )
        self.assertEqual(changed.status_code, 200)
        body = changed.json()
        self.assertFalse(body["must_change_password"])
        new_token = body["access_token"]
        self.assertNotEqual(old_token, new_token)

        self.assertEqual(
            self.client.get(
                "/api/auth/me",
                headers=self.bearer(old_token),
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.get(
                "/api/auth/me",
                headers=self.bearer(new_token),
            ).status_code,
            200,
        )

        with patch.object(auth, "list_employees", return_value=[]):
            unlocked = self.client.get(
                "/api/admin/employees",
                headers=self.bearer(new_token),
            )
        self.assertEqual(unlocked.status_code, 200)

        stored = self.col.find_one({"user_id": "ADMIN-1"})
        self.assertEqual(stored["token_version"], 2)
        self.assertFalse(stored["must_change_password"])
        self.assertTrue(auth.verify_password("FinalPass456", stored["password_hash"]))
        self.assertNotIn("FinalPass456", stored["password_hash"])
        self.assertEqual(self.login("TempPass123").status_code, 401)
        self.assertEqual(self.login("FinalPass456").status_code, 200)

    def test_wrong_current_password_changes_nothing(self):
        token = self.login().json()["access_token"]
        response = self.client.post(
            "/api/auth/change-password",
            json={
                "current_password": "WrongPass123",
                "new_password": "FinalPass456",
            },
            headers=self.bearer(token),
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(
            response.json()["error"]["code"],
            "CURRENT_PASSWORD_INVALID",
        )
        stored = self.col.find_one({"user_id": "ADMIN-1"})
        self.assertEqual(stored["token_version"], 1)
        self.assertTrue(stored["must_change_password"])
        self.assertTrue(auth.verify_password("TempPass123", stored["password_hash"]))

    def test_new_password_validation(self):
        token = self.login().json()["access_token"]
        same = self.client.post(
            "/api/auth/change-password",
            json={
                "current_password": "TempPass123",
                "new_password": "TempPass123",
            },
            headers=self.bearer(token),
        )
        short = self.client.post(
            "/api/auth/change-password",
            json={
                "current_password": "TempPass123",
                "new_password": "short",
            },
            headers=self.bearer(token),
        )
        self.assertEqual(same.status_code, 422)
        self.assertEqual(short.status_code, 422)


class TestRegister(AuthApiBase):

    def test_register_creates_and_hashes(self):
        r = self.client.post("/api/auth/register", json=self.registration())
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["student_id"], "67890")
        self.assertEqual(r.json()["profile"]["gpa"], 83.5)
        self.assertEqual(r.json()["profile"]["rank"], 12)
        # stored with a bcrypt hash, never plaintext
        stored = self.col.find_one({"student_id": "67890"})
        self.assertTrue(stored["password_hash"].startswith("$2"))
        self.assertNotIn("pin1234", stored["password_hash"])
        self.assertEqual(stored["profile"]["major"], "هندسة الحاسوب")
        self.assertEqual(stored["profile"]["data_source"], "self_reported_demo")
        self.assertIn("updated_at", stored["profile"])

    def test_duplicate_id_is_409(self):
        r = self.client.post(
            "/api/auth/register",
            json=self.registration(student_id="12345", name="أحد"),
        )
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["error"]["code"], "CONFLICT")

    def test_registered_user_can_login(self):
        self.client.post(
            "/api/auth/register",
            json=self.registration(student_id="55555", password="mypass", name="خالد"),
        )
        r = self.client.post("/api/auth/login", json={"student_id": "55555", "password": "mypass"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["profile"]["name"], "خالد")
        self.assertEqual(r.json()["profile"]["academic_status"], "regular")

    def test_registration_requires_demo_academic_profile(self):
        r = self.client.post(
            "/api/auth/register",
            json={"student_id": "67890", "password": "pin1234", "name": "سالم"},
        )
        self.assertEqual(r.status_code, 422)
        fields = {detail["field"] for detail in r.json()["error"]["details"]}
        self.assertTrue({"major", "gpa", "rank", "academic_status"}.issubset(fields))

    def test_registration_rejects_invalid_gpa_and_status(self):
        r = self.client.post(
            "/api/auth/register",
            json=self.registration(gpa=120, academic_status="unknown"),
        )
        self.assertEqual(r.status_code, 422)
        fields = {detail["field"] for detail in r.json()["error"]["details"]}
        self.assertIn("gpa", fields)
        self.assertIn("academic_status", fields)


if __name__ == "__main__":
    unittest.main()
