"""Run the team repo's tests in their sandbox copy, with the repo's own playwright.config.ts
(D87): one project, one worker, no retries, JSON report, minimal env."""

import json
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_qa.config import Settings
from agentic_qa.execution.runner import E2E_DEMO_PASSWORD, MAX_STDERR_CHARS, REPORT_NAME, RunOutput
from agentic_qa.execution.shopflow import ShopFlowError, throwaway_shopflow
from agentic_qa.state import RepoSuite

# --list loads every spec (and the repo's env.ts) without a browser: any valid URL will do
LIST_BASE_URL = "http://127.0.0.1:9"
USERNAME = "standard_user"


def repo_env(base_url: str, settings: Settings, report: Path | None = None) -> dict[str, str]:
    """What the repo's config/env.ts asks for, and nothing else of yours (no .env is copied)."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(Path.home()),
        "BASE_URL": base_url,
        "SHOPFLOW_USERNAME": USERNAME,
        "SHOPFLOW_PASSWORD": E2E_DEMO_PASSWORD,
        "E2E_CAPTURE_SNAPSHOTS": "1" if settings.capture_snapshots else "0",
        "NO_COLOR": "1",
    }
    if report is not None:
        env["PLAYWRIGHT_JSON_OUTPUT_FILE"] = str(report)
    return env


def _playwright(folder: Path) -> str:
    return str(folder / "node_modules" / ".bin" / "playwright")


def escape(text: str) -> str:
    """A JS RegExp literal for `text` (Playwright builds `new RegExp(grep)`)."""
    return "".join("\\" + c if c in r"\^$.*+?()[]{}|/" else c for c in text)


def grep_for(titles: Sequence[str]) -> str:
    """Matches exactly these tests' last title segments (Playwright greps the full title)."""
    leaves = sorted({t.rsplit(" > ", 1)[-1] for t in titles})
    return "(" + "|".join(escape(t) for t in leaves) + ")"


def list_tests(folder: Path, settings: Settings) -> dict[str, Any]:
    """`playwright test --list` in the copy: every test of the project, titles and tags."""
    argv = [_playwright(folder), "test", "--list", f"--project={settings.repo_project}"]
    done = subprocess.run(  # noqa: S603 (fixed argv, no shell)
        [*argv, "--reporter=json"],
        cwd=folder,
        env=repo_env(LIST_BASE_URL, settings),
        capture_output=True,
        text=True,
        timeout=settings.gate_timeout_s,
        check=False,
    )
    try:
        report: dict[str, Any] = json.loads(done.stdout)
    except ValueError as exc:
        tail = (done.stderr or done.stdout)[-MAX_STDERR_CHARS:]
        raise RuntimeError(f"playwright --list failed (exit {done.returncode}): {tail}") from exc
    return report


def run_repo_playwright(folder: Path, settings: Settings, suite: RepoSuite) -> RunOutput:
    """The selected tests, against a throwaway ShopFlow started for this run."""
    results = folder / "test-results"
    report_file = results / REPORT_NAME
    report_file.unlink(missing_ok=True)
    files = sorted({t.file for t in suite.tests})
    argv = [
        _playwright(folder), "test", *files,
        f"--project={suite.project}", f"--grep={grep_for([t.title for t in suite.tests])}",
        "--workers=1", "--retries=0", "--reporter=json", f"--output={results}",
    ]  # fmt: skip
    start = time.monotonic()
    try:
        with throwaway_shopflow(settings) as base_url:
            try:
                done = subprocess.run(  # noqa: S603 (fixed argv, no shell)
                    argv,
                    cwd=folder,
                    env=repo_env(base_url, settings, report_file),
                    capture_output=True,
                    text=True,
                    timeout=settings.execution_timeout_s,
                    check=False,
                )
                code, stderr = done.returncode, done.stderr
            except subprocess.TimeoutExpired:
                code, stderr = 124, f"timed out after {settings.execution_timeout_s} s"
    except ShopFlowError as exc:
        code, stderr = 125, str(exc)
    duration_ms = int((time.monotonic() - start) * 1000)
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = None
    tail = stderr.replace(str(folder), "")[-MAX_STDERR_CHARS:]
    return RunOutput(exit_code=code, report=report, stderr_tail=tail, duration_ms=duration_ms)
