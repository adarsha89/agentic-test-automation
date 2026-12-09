"""Shared fixtures: env isolation, tmp_path SQLite, fixed clock, in-process TestClient."""

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from shopflow_target.config import Settings, get_settings
from shopflow_target.main import create_app

DEMO_PASSWORD = "test-demo-password"
FIXED_NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

AppFactory = Callable[..., TestClient]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A SHOPFLOW_* value from the shell must never change a test result."""
    for name in list(os.environ):
        if name.startswith("SHOPFLOW_"):
            monkeypatch.delenv(name)
    get_settings.cache_clear()


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "db_path": tmp_path / "db" / "shopflow.db",  # nested: proves the mkdir
        "demo_password": SecretStr(DEMO_PASSWORD),
        "session_secret": SecretStr("test-session-secret-0123456789abcdef"),
        "ui_variant": "v1",
        "bugs": frozenset(),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[AppFactory]:
    clients: list[TestClient] = []

    def factory(**overrides: object) -> TestClient:
        app = create_app(make_settings(tmp_path, **overrides), clock=lambda: FIXED_NOW)
        client = TestClient(app, follow_redirects=False)
        client.__enter__()  # runs the lifespan: migrate_and_seed
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client: AppFactory) -> TestClient:
    return make_client()


def login(client: TestClient, username: str = "standard_user") -> None:
    response = client.post("/login", data={"username": username, "password": DEMO_PASSWORD})
    assert response.status_code == 303
    assert response.headers["location"] == "/inventory"


@pytest.fixture
def logged_in(client: TestClient) -> TestClient:
    login(client)
    return client
