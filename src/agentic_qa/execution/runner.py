"""Run ONE approved run folder with Playwright Test, in a controlled environment.

- Only the approved bytes run (D30): verify_approved() before every run.
- A fresh ShopFlow per run (D29): playwright.config.ts webServer, throwaway DB, a free port.
- Minimal env built in code: no API keys, no APP_*, nothing from your shell but PATH/HOME.
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_qa.engine.config import E2E_DEMO_PASSWORD, PROJECT_ROOT, EngineConfig
from agentic_qa.state import GeneratedPage, GeneratedScript

BIN = PROJECT_ROOT / "node_modules" / ".bin"
REPORT_NAME = "report.json"
HTML_REPORT = "html-report"  # in test-results/: Playwright's own report, for people
MAX_STDERR_CHARS = 1500


class ApprovalMismatch(RuntimeError):
    """The files on disk are not the files a human approved."""


@dataclass(frozen=True)
class RunOutput:
    exit_code: int
    report: dict[str, Any] | None  # None: no readable report (crash, timeout)
    stderr_tail: str
    duration_ms: int


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_approved(
    folder: Path, scripts: Sequence[GeneratedScript], pages: Sequence[GeneratedPage] = ()
) -> None:
    """Specs AND page objects must be byte-for-byte what a human approved (D30, POM)."""
    on_disk = sorted(p.name for p in folder.glob("*.spec.ts"))
    approved = sorted(s.path for s in scripts)
    if on_disk != approved:
        raise ApprovalMismatch(f"specs on disk {on_disk} are not the approved {approved}")
    pages_on_disk = sorted(f"pages/{p.name}" for p in (folder / "pages").glob("*.ts"))
    approved_pages = sorted(p.path for p in pages)
    if pages_on_disk != approved_pages:
        raise ApprovalMismatch(
            f"page objects on disk {pages_on_disk} are not the approved {approved_pages}"
        )
    files = [(s.path, s.code) for s in scripts] + [(p.path, p.code) for p in pages]
    for path, code in files:
        if _sha256((folder / path).read_bytes()) != _sha256(code.encode("utf-8")):
            raise ApprovalMismatch(f"{path} changed after approval")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def target_env(settings: EngineConfig) -> dict[str, str]:
    """external: the app's URL, its allowed origins and the test users, read by
    playwright.config.ts and e2e/fixtures.ts. ShopFlow: nothing, the config starts it."""
    if settings.target_kind != "external":
        return {}
    users = {
        u.name: {"username": u.username, "password": u.password.get_secret_value()}
        for u in settings.target_users
    }
    env = {
        "E2E_BASE_URL": settings.target_origin,
        "E2E_ALLOWED_ORIGINS": ",".join(settings.target_origins),
        "E2E_CREDENTIALS": json.dumps(users),
    }
    if settings.browser_proxy:
        env["E2E_PROXY_SERVER"] = settings.browser_proxy
    return env


def run_env(folder: Path, report_file: Path, settings: EngineConfig) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", ""),  # node, uv (webServer command)
        "HOME": str(Path.home()),
        "E2E_GENERATED_DIR": str(folder),
        "E2E_PORT": str(free_port()),
        "E2E_DEMO_PASSWORD": E2E_DEMO_PASSWORD,
        "E2E_SHOPFLOW_BUGS": settings.target_bugs,
        "E2E_SHOPFLOW_UI_VARIANT": settings.target_ui_variant,
        "E2E_CAPTURE_SNAPSHOTS": "1" if settings.capture_snapshots else "0",  # D86
        "PLAYWRIGHT_JSON_OUTPUT_FILE": str(report_file),
        "PLAYWRIGHT_HTML_OUTPUT_DIR": str(folder / "playwright-report"),
        "PLAYWRIGHT_HTML_OPEN": "never",
        "NO_COLOR": "1",
        "CI": "1",  # forbidOnly in playwright.config.ts
        **target_env(settings),
    }


def run_playwright(folder: Path, settings: EngineConfig) -> RunOutput:
    results = folder / "test-results"
    report_file = results / REPORT_NAME
    report_file.unlink(missing_ok=True)  # never read a previous run's report
    html = folder / "playwright-report"  # moved below: inside --output Playwright warns
    for old in (html, results / HTML_REPORT):
        shutil.rmtree(old, ignore_errors=True)
    argv = [
        str(BIN / "playwright"),
        "test",
        "--project=generated",
        "--reporter=json,html",
        f"--output={results}",
    ]
    start = time.monotonic()
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv, no shell)
            argv,
            cwd=PROJECT_ROOT,
            env=run_env(folder, report_file, settings),
            capture_output=True,
            text=True,
            timeout=settings.execution_timeout_s,
            check=False,
        )
        code, stderr = done.returncode, done.stderr
    except subprocess.TimeoutExpired:
        code, stderr = 124, f"timed out after {settings.execution_timeout_s} s"
    duration_ms = int((time.monotonic() - start) * 1000)
    if html.is_dir():
        results.mkdir(exist_ok=True)
        shutil.move(html, results / HTML_REPORT)
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    tail = stderr.replace(str(PROJECT_ROOT), "")[-MAX_STDERR_CHARS:]
    return RunOutput(exit_code=code, report=report, stderr_tail=tail, duration_ms=duration_ms)
