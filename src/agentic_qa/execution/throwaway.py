"""A throwaway copy of the app under test, for target_throwaway=true (D87).

The one place in the engine that knows how to start ShopFlow (target_app/). It stays until the
start becomes a setting; tests/test_no_target_app_names.py lists it as an exception.

Our own playwright.config.ts starts ShopFlow as its webServer; the team's config has none,
so code starts the same app the same way: a free port, a fresh temp database, the password of
the test users, and the bug / UI-variant switches of this run. Nothing from your shell but
PATH/HOME.
"""

import os
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from agentic_qa.engine.config import PROJECT_ROOT, EngineConfig
from agentic_qa.execution.ports import free_port

START_TIMEOUT_S = 30


class AppStartError(RuntimeError):
    """The app did not become healthy: no test ran (D28)."""


def users_password(settings: EngineConfig) -> str:
    """ShopFlow gives all its users one password: the one the test users have."""
    passwords = {u.password.get_secret_value() for u in settings.target_users}
    if len(passwords) != 1 or "" in passwords:
        raise AppStartError(
            "APP_TARGET_THROWAWAY=true needs APP_TARGET_USERS, all with the same password"
        )
    return passwords.pop()


def playwright_env(settings: EngineConfig) -> dict[str, str]:
    """What playwright.config.ts reads to start the app as its webServer."""
    return {
        "E2E_DEMO_PASSWORD": users_password(settings),
        "E2E_SHOPFLOW_BUGS": settings.target_bugs,
        "E2E_SHOPFLOW_UI_VARIANT": settings.target_ui_variant,
    }


def debug_env(settings: EngineConfig) -> dict[str, str]:
    """The switches of this run that differ from playwright.config.ts's defaults."""
    env = {"E2E_SHOPFLOW_BUGS": settings.target_bugs}
    if settings.target_ui_variant != "v1":
        env["E2E_SHOPFLOW_UI_VARIANT"] = settings.target_ui_variant
    return {k: v for k, v in env.items() if v}


@contextmanager
def throwaway_app(settings: EngineConfig, port: int | None = None) -> Iterator[str]:
    """Yields the base URL (http://127.0.0.1:<port>); stops the app and drops the DB after."""
    port = port or free_port()
    with tempfile.TemporaryDirectory(prefix="shopflow-repo-") as tmp:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(Path.home()),
            "SHOPFLOW_DB_PATH": str(Path(tmp) / "shop.db"),
            "SHOPFLOW_DEMO_PASSWORD": users_password(settings),
            "SHOPFLOW_BUGS": settings.target_bugs,
            "SHOPFLOW_UI_VARIANT": settings.target_ui_variant,
        }
        argv = [
            "uv", "run", "--project", "target_app", "--locked", "uvicorn",
            "shopflow_target.main:create_app", "--factory",
            "--host", "127.0.0.1", "--port", str(port),
        ]  # fmt: skip
        app = subprocess.Popen(  # noqa: S603 (fixed argv, no shell)
            argv,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + START_TIMEOUT_S
            while True:
                try:
                    if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if app.poll() is not None or time.monotonic() > deadline:
                    raise AppStartError(f"ShopFlow did not start on port {port}")
                time.sleep(0.3)
            yield url
        finally:
            app.terminate()
            try:
                app.wait(timeout=10)
            except subprocess.TimeoutExpired:
                app.kill()
