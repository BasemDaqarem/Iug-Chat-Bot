"""Routing, browser fallback, and static-delivery contracts."""

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import config
from app.api import create_app
from app.api.frontend import FRONTEND_ALIASES
from tests.test_api import FakeBot


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
NGINX_CONFIG = ROOT / "deploy" / "nginx" / "ai-bot.iugaza.edu.ps.conf"


class _LocalResourceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.resources = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        for attribute in ("href", "src"):
            value = values.get(attribute)
            if value:
                self.resources.append(value)


class RoutingContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(bot=FakeBot()))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_all_frontend_aliases_redirect_and_preserve_query(self):
        for source, target in FRONTEND_ALIASES.items():
            with self.subTest(source=source):
                response = self.client.get(
                    f"{source}?source=test",
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 307)
                self.assertEqual(
                    response.headers["location"],
                    f"{target}?source=test",
                )

    def test_aliases_support_head_and_trailing_slash_normalization(self):
        head = self.client.head("/admin", follow_redirects=False)
        slash = self.client.get("/admin/", follow_redirects=False)
        app_slash = self.client.get("/app", follow_redirects=False)
        self.assertEqual(head.status_code, 307)
        self.assertEqual(head.headers["location"], "/app/admin.html")
        self.assertEqual(slash.status_code, 307)
        self.assertEqual(slash.headers["location"], "/app/admin.html")
        self.assertEqual(app_slash.status_code, 307)
        self.assertEqual(app_slash.headers["location"], "/app/")

    def test_unknown_browser_route_outside_app_uses_html_404(self):
        response = self.client.get(
            "/missing-page",
            headers={"Accept": "text/html"},
        )
        self.assertEqual(response.status_code, 404)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("الصفحة غير موجودة", response.text)
        self.assertIn("no-store", response.headers["cache-control"])

    def test_valid_app_pages_are_served_without_fallback(self):
        for path in ("/app/", "/app/chat.html"):
            with self.subTest(path=path):
                response = self.client.get(
                    path,
                    headers={"Accept": "text/html"},
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn("text/html", response.headers["content-type"])

    def test_unknown_app_document_routes_fall_back_to_portal(self):
        paths = (
            "/app/!@#3",
            "/app/dfgdfg8d",
            "/app/chat.htmlظبييبل",
        )
        for path in paths:
            with self.subTest(path=path):
                response = self.client.get(
                    path,
                    headers={"Accept": "text/html"},
                    follow_redirects=False,
                )
                self.assertEqual(response.status_code, 307)
                self.assertEqual(response.headers["location"], "/app/")
                self.assertIn("no-store", response.headers["cache-control"])

    def test_document_fallback_supports_fetch_metadata_and_query_strings(self):
        response = self.client.get(
            "/app/not-a-page?source=bookmark",
            headers={
                "Accept": "*/*",
                "Sec-Fetch-Dest": "document",
            },
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 307)
        self.assertEqual(
            response.headers["location"],
            "/app/?source=bookmark",
        )

    def test_missing_static_asset_does_not_redirect_to_html(self):
        response = self.client.get(
            "/app/missing.js",
            headers={
                "Accept": "*/*",
                "Sec-Fetch-Dest": "script",
            },
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("location", response.headers)

    def test_api_404_and_405_keep_json_error_contract(self):
        missing = self.client.get(
            "/api/not-a-route",
            headers={"Accept": "text/html"},
        )
        wrong_method = self.client.patch("/health")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "NOT_FOUND")
        self.assertEqual(wrong_method.status_code, 405)
        self.assertEqual(wrong_method.json()["error"]["code"], "METHOD_NOT_ALLOWED")

    def test_api_supports_cors_preflight_when_origin_is_configured(self):
        with patch.object(config, "API_CORS_ORIGINS", ["https://portal.example"]):
            client = TestClient(create_app(bot=FakeBot()))
            client.__enter__()
            self.addCleanup(client.__exit__, None, None, None)
            response = client.options(
                "/api/chat/guest",
                headers={
                    "Origin": "https://portal.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "https://portal.example",
        )

    def test_cache_policy_and_conditional_asset_request(self):
        html = self.client.get("/app/")
        versioned = self.client.get("/app/styles.css?v=14")
        unversioned = self.client.get("/app/styles.css")
        conditional = self.client.get(
            "/app/styles.css?v=14",
            headers={"If-None-Match": versioned.headers["etag"]},
        )

        self.assertIn("no-store", html.headers["cache-control"])
        self.assertEqual(
            versioned.headers["cache-control"],
            "public, max-age=31536000, immutable",
        )
        self.assertEqual(
            unversioned.headers["cache-control"],
            "public, max-age=3600, must-revalidate",
        )
        self.assertEqual(conditional.status_code, 304)
        self.assertIn("immutable", conditional.headers["cache-control"])

    def test_api_is_not_cacheable_and_large_assets_are_gzipped(self):
        health = self.client.get("/health")
        css = self.client.get(
            "/app/styles.css?v=14",
            headers={"Accept-Encoding": "gzip"},
        )
        self.assertEqual(health.headers["cache-control"], "no-store")
        self.assertEqual(css.headers["content-encoding"], "gzip")
        self.assertIn("accept-encoding", css.headers["vary"].lower())

    def test_security_headers_cover_frontend_assets_and_html_404s(self):
        with patch.object(config, "API_ENV", "production"):
            responses = (
                self.client.get("/app/"),
                self.client.get("/app/styles.css?v=14"),
                self.client.get(
                    "/missing-page",
                    headers={"Accept": "text/html"},
                ),
            )

        for response in responses:
            with self.subTest(path=response.request.url.path):
                self.assertEqual(
                    response.headers["x-content-type-options"],
                    "nosniff",
                )
                self.assertEqual(response.headers["x-frame-options"], "DENY")
                self.assertIn(
                    "frame-ancestors 'none'",
                    response.headers["content-security-policy"],
                )
                self.assertEqual(
                    response.headers["strict-transport-security"],
                    "max-age=31536000",
                )

    def test_openapi_contains_all_http_resource_method_types(self):
        schema = self.client.get("/openapi.json").json()
        methods = {
            method.upper()
            for operations in schema["paths"].values()
            for method in operations
        }
        self.assertTrue({"GET", "POST", "PUT", "PATCH", "DELETE"} <= methods)


class FrontendLinkContractTests(unittest.TestCase):
    def test_every_local_html_resource_exists(self):
        for html_path in FRONTEND.glob("*.html"):
            parser = _LocalResourceParser()
            parser.feed(html_path.read_text(encoding="utf-8"))
            for raw in parser.resources:
                value = urlsplit(raw)
                if value.scheme or raw.startswith(("#", "mailto:", "tel:")):
                    continue
                if value.path in {"/app", "/app/"}:
                    target = FRONTEND / "index.html"
                elif value.path.startswith("/app/"):
                    target = FRONTEND / value.path.removeprefix("/app/")
                else:
                    target = html_path.parent / value.path
                with self.subTest(page=html_path.name, resource=raw):
                    self.assertTrue(target.exists(), f"missing local resource: {target}")

    def test_javascript_navigation_targets_are_absolute_and_valid(self):
        target_pattern = re.compile(r'["\'](/app/(?:[^"\']*))["\']')
        targets = set()
        for script in FRONTEND.glob("*.js"):
            targets.update(target_pattern.findall(script.read_text(encoding="utf-8")))

        self.assertIn("/app/", targets)
        for target in targets:
            path = urlsplit(target).path
            file_path = FRONTEND / path.removeprefix("/app/")
            if path.endswith("/"):
                file_path = file_path / "index.html"
            with self.subTest(target=target):
                self.assertTrue(file_path.exists(), f"invalid JS route: {target}")

    def test_nginx_forwards_all_routes_and_disables_stream_buffering(self):
        text = NGINX_CONFIG.read_text(encoding="utf-8")
        self.assertIn("location / {", text)
        self.assertIn("location = /api/chat/student/stream", text)
        self.assertIn("proxy_buffering off;", text)
        self.assertIn("gzip off;", text)
        self.assertIn("server 127.0.0.1:8000;", text)


if __name__ == "__main__":
    unittest.main()
