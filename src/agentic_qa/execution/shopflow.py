"""A throwaway ShopFlow for one run of the team repo's tests (D87).

Our own playwright.config.ts starts ShopFlow as its webServer; the team's config has none,
so code starts the same app the same way: a free port, a fresh temp database, the e2e demo
password, and the bug / UI-variant switches of this run. Nothing from your shell but PATH/HOME.
"""

import os
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from agentic_qa.engine.config import E2E_DEMO_PASSWORD, PROJECT_ROOT, EngineConfig
from agentic_qa.execution.runner import free_port

START_TIMEOUT_S = 30


class ShopFlowError(RuntimeError):
    """ShopFlow did not become healthy: no test ran (D28)."""


@contextmanager
def throwaway_shopflow(settings: EngineConfig, port: int | None = None) -> Iterator[str]:
    """Yields the base URL (http://127.0.0.1:<port>); stops the app and drops the DB after."""
    port = port or free_port()
    with tempfile.TemporaryDirectory(prefix="shopflow-repo-") as tmp:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(Path.home()),
            "SHOPFLOW_DB_PATH": str(Path(tmp) / "shop.db"),
            "SHOPFLOW_DEMO_PASSWORD": E2E_DEMO_PASSWORD,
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
                    raise ShopFlowError(f"ShopFlow did not start on port {port}")
                time.sleep(0.3)
            yield url
        finally:
            app.terminate()
            try:
                app.wait(timeout=10)
            except subprocess.TimeoutExpired:
                app.kill()
