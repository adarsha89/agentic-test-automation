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

from agentic_qa.config import PROJECT_ROOT, SANDBOX_ROOT, Settings, get_settings
from tests.fakes import shop_users

# Beyond ai-qe-core's defaults (OPENAI_, ANTHROPIC_, LANGFUSE_, AWS_, …):
# APP_      our own settings (Step 2)
# SHOPFLOW_ target app switches — a leaked SHOPFLOW_BUGS would change results
# PLAYWRIGHT_ MCP server/env flags (PLAYWRIGHT_MCP_ALLOWED_ORIGINS), PLAYWRIGHT_JSON_OUTPUT_NAME
# E2E_      switches read by playwright.config.ts (E2E_SHOPFLOW_BUGS, E2E_PORT, …)
# DEEPEVAL_/CONFIDENT_ judge + cloud upload settings
_PROJECT_PREFIXES = (
    "APP_",
    "USE_OLLAMA_MODEL",  # read without the APP_ prefix too
    "USE_CLAUDE_CLI_MODEL",  # read without the APP_ prefix too (D95)
    "SHOPFLOW_",
    "PLAYWRIGHT_",
    "E2E_",
    "DEEPEVAL_",
    "CONFIDENT_",
)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts with no credentials, no project switches and telemetry off."""
    isolate_env(monkeypatch, _PROJECT_PREFIXES)  # monkeypatch restores them afterwards
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    # Required, never empty (no fallback model): every test starts from a known model
    monkeypatch.setenv("APP_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("APP_CHAT_MODEL", "qwen2.5:14b-instruct")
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
        yield Settings(
            sandbox_dir=root,
            snapshots_dir=root / "_snapshots",  # never the real store; "_" is no run id
            repo_runs_dir=root / "_repo_runs",
            target_throwaway=True,
            target_users=shop_users("s3cret-demo"),
        )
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


@pytest.fixture
def repo_copy() -> Iterator[tuple[Path, str]]:
    """A throwaway git repo with the with_tests files: repo_write may write into it."""
    from tests.automation_repo.conftest import DATA, git

    root = SANDBOX_ROOT / "pytest" / f"cli-repo-{uuid.uuid4().hex[:12]}"
    shutil.copytree(DATA / "with_tests", root)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "test")
    git(root, "config", "user.email", "test@localhost")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "initial")
    try:
        yield root, git(root, "rev-parse", "HEAD")
    finally:
        shutil.rmtree(root, ignore_errors=True)
