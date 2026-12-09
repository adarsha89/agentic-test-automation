import os
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from ai_qe_core.testing import isolate_env
from pydantic import SecretStr

from agentic_qa.config import PROJECT_ROOT, SANDBOX_ROOT, Settings, get_settings

# Beyond ai-qe-core's defaults (OPENAI_, ANTHROPIC_, LANGFUSE_, AWS_, …):
# APP_      our own settings (Step 2)
# SHOPFLOW_ target app switches — a leaked SHOPFLOW_BUGS would change results
# PLAYWRIGHT_ MCP server/env flags (PLAYWRIGHT_MCP_ALLOWED_ORIGINS), PLAYWRIGHT_JSON_OUTPUT_NAME
# E2E_      switches read by playwright.config.ts (E2E_SHOPFLOW_BUGS, E2E_PORT, …)
# DEEPEVAL_/CONFIDENT_ judge + cloud upload settings
_PROJECT_PREFIXES = ("APP_", "SHOPFLOW_", "PLAYWRIGHT_", "E2E_", "DEEPEVAL_", "CONFIDENT_")


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts with no credentials, no project switches and telemetry off."""
    isolate_env(monkeypatch, _PROJECT_PREFIXES)  # monkeypatch restores them afterwards
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read your real .env
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sandbox_settings() -> Iterator[Settings]:
    """Settings whose sandbox_dir is a fresh folder INSIDE sandbox/ (the validator demands it),
    removed afterwards. Gate tests need real files where tsc/eslint/playwright look."""
    root = SANDBOX_ROOT / "pytest" / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    try:
        yield Settings(sandbox_dir=root, demo_password=SecretStr("s3cret-demo"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- integration only: a real, throwaway ShopFlow ---------------------------------------

SHOPFLOW_DEMO_PASSWORD = "integration-demo-password"  # test data for a tmp database


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def shopflow_url(tmp_path: Path) -> Iterator[str]:
    """A throwaway ShopFlow on a free port, seeded into tmp_path (never your dev database)."""
    port = _free_port()
    env = {
        "PATH": os.environ["PATH"],  # to find uv; nothing else from your shell
        "HOME": str(Path.home()),
        "SHOPFLOW_DB_PATH": str(tmp_path / "shop.db"),
        "SHOPFLOW_DEMO_PASSWORD": SHOPFLOW_DEMO_PASSWORD,
    }
    cmd = [
        "uv", "run", "--project", "target_app", "--locked", "uvicorn",
        "shopflow_target.main:create_app", "--factory", "--host", "127.0.0.1", "--port", str(port),
    ]  # fmt: skip
    app = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env)  # noqa: S603 (fixed argv)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.5)
        else:
            pytest.fail("ShopFlow did not start")
        yield url
    finally:
        app.terminate()
        app.wait(timeout=10)
