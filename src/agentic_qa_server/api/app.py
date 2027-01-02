"""The API: uvicorn agentic_qa_server.api.app:create_app --factory"""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import jwt
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from agentic_qa_server.api import accounts, github, orgs, runs, uploads, workspaces
from agentic_qa_server.api.auth import Services
from agentic_qa_server.aws import Aws
from agentic_qa_server.db.session import Database
from agentic_qa_server.settings import get_settings

log = logging.getLogger("api")
MAX_BODY = 256 * 1024  # files never pass through here


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is None:
            settings = get_settings()
            app.state.services = Services(
                settings=settings,
                db=Database(settings.database_url.get_secret_value()),
                aws=Aws(settings),
                jwks=jwt.PyJWKClient(settings.oidc_jwks_url, cache_keys=True, timeout=10),
            )
        yield
        await app.state.services.db.close()

    app = FastAPI(title="agentic-qa", docs_url=None, redoc_url=None, lifespan=lifespan)
    if services is not None:
        app.state.services = services

    @app.middleware("http")
    async def limits(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        size = request.headers.get("content-length", "0")
        if "transfer-encoding" in request.headers or not size.isdigit() or int(size) > MAX_BODY:
            return JSONResponse({"detail": "the request is too large"}, 413)
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        """Where and why, never the value: it may be a password."""
        problems: list[dict[str, Any]] = [
            {"where": ".".join(str(p) for p in e["loc"][1:]), "message": _words(e["msg"])}
            for e in exc.errors()
        ]
        detail = "; ".join(
            f"{p['where']}: {p['message']}" if p["where"] else p["message"] for p in problems
        )
        return JSONResponse(jsonable_encoder({"detail": detail, "problems": problems}), 422)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    async def config() -> dict[str, str]:
        """What the web app needs before anyone signs in. Public by design."""
        s = app.state.services.settings
        return {
            "issuer": s.oidc_issuer,
            "client_id": s.oidc_client_id,
            "model": f"{s.llm_provider}: {s.chat_model}",
        }

    for module in (accounts, orgs, workspaces, uploads, runs, github):
        app.include_router(module.router, prefix="/api")
    return app


def _words(message: str) -> str:
    return message.removeprefix("Value error, ")
