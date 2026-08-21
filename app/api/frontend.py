"""Frontend routing and static-asset cache policy.

Human-friendly aliases redirect to the existing static pages. Unknown browser
routes get an HTML 404, while API paths remain under the JSON error contract.
"""

from pathlib import Path
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles


_CANONICAL_ALIASES = {
    "/": "/app/",
    "/home": "/app/",
    "/app": "/app/",
    "/chat": "/app/chat.html",
    "/employee": "/app/employee.html",
    "/admin": "/app/admin.html",
    "/admin/login": "/app/admin-login.html",
    "/admin/change-password": "/app/change-password.html",
    "/app/index": "/app/",
    "/app/index.html": "/app/",
    "/app/chat": "/app/chat.html",
    "/app/employee": "/app/employee.html",
    "/app/admin": "/app/admin.html",
    "/app/admin-login": "/app/admin-login.html",
    "/app/change-password": "/app/change-password.html",
}
FRONTEND_ALIASES = {
    **_CANONICAL_ALIASES,
    **{
        f"{path}/": target
        for path, target in _CANONICAL_ALIASES.items()
        if path not in {"/", "/app"} and not path.endswith("/")
    },
}


class FrontendStaticFiles(StaticFiles):
    """Keep HTML fresh and cache explicitly versioned assets aggressively."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        content_type = response.headers.get("content-type", "")
        query = parse_qs(scope.get("query_string", b"").decode("ascii", "ignore"))

        if response.status_code >= 400 or content_type.startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        elif query.get("v"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "public, max-age=3600, must-revalidate"
        return response


def _is_api_path(path: str) -> bool:
    return (
        path == "/api"
        or path in {"/health", "/live", "/ready"}
        or path == "/openapi.json"
        or path.startswith("/api/")
        or path.startswith("/docs")
        or path.startswith("/redoc")
    )


def register_frontend(app: FastAPI, directory: str) -> None:
    frontend_dir = Path(directory)

    async def redirect_alias(request: Request) -> RedirectResponse:
        target = FRONTEND_ALIASES[request.url.path]
        if request.url.query:
            target = f"{target}?{request.url.query}"
        return RedirectResponse(
            url=target,
            status_code=307,
        )

    for path in FRONTEND_ALIASES:
        app.add_api_route(
            path,
            redirect_alias,
            methods=["GET", "HEAD"],
            include_in_schema=False,
        )

    @app.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
    async def favicon() -> RedirectResponse:
        return RedirectResponse(
            url="/app/assets/iug-logo.png?v=1",
            status_code=307,
        )

    app.mount(
        "/app",
        FrontendStaticFiles(directory=frontend_dir, html=True),
        name="frontend",
    )

    @app.api_route(
        "/{path:path}",
        methods=["GET", "HEAD"],
        include_in_schema=False,
    )
    async def browser_not_found(path: str, request: Request):
        if _is_api_path(request.url.path):
            raise HTTPException(status_code=404, detail="Not Found")
        if "text/html" not in request.headers.get("accept", ""):
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(
            frontend_dir / "404.html",
            status_code=404,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
