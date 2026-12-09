"""App factory. Run: uv run uvicorn shopflow_target.main:create_app --factory --host 127.0.0.1"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from shopflow_target.config import Settings, get_settings
from shopflow_target.routes import router
from shopflow_target.store import migrate_and_seed

Clock = Callable[[], datetime]


def create_app(settings: Settings | None = None, *, clock: Clock | None = None) -> FastAPI:
    """Factory: tests pass their own Settings (tmp_path DB) and a fixed clock."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        migrate_and_seed(settings.db_path, settings.demo_password.get_secret_value())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.clock = clock or (lambda: datetime.now(UTC))
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret.get_secret_value(),
        same_site="strict",
    )
    app.include_router(router)
    # CSS + logo only (no scripts). Public, like /login: the login page needs them too.
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    return app
