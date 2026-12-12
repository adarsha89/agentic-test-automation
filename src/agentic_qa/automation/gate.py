"""The gate between generated code and a human (D25). Cheapest stage first; stop at the first
failure. The error text goes back to the model, so it is short and has no absolute paths.

    checks  Python: one test per file, title starts with the scenario id, relative URLs,
            no password or placeholder
    tsc     type-check this run's folder (its own tsconfig.json, written by the writer)
    eslint  the strict block for sandbox specs in eslint.config.mjs: the AST ban list
    list    `playwright test --list`: every spec loads, exactly one test, right title
"""

import json
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.state import GeneratedScript
from agentic_qa.tools.playwright_mcp import PASSWORD_PLACEHOLDER

BIN = PROJECT_ROOT / "node_modules" / ".bin"  # the pinned local tools, never `npx <pkg>`
MAX_ERROR_CHARS = 4000
Stage = Literal["checks", "tsc", "eslint", "list", "passed"]


@dataclass(frozen=True)
class GateResult:
    ok: bool
    stage: Stage
    errors: str = ""


PASSED = GateResult(ok=True, stage="passed")


# Every module a spec names: import/export ... from 'x', import 'x', import('x'), require('x').
# Checked before tsc: tsc only says "Cannot find module", which a model "fixes" by sending the
# same import again (SHOP-7, 2026-12-11: '../config/env' on both attempts). ESLint has the same
# rule, but runs after tsc.
_Q = r"""['"`]([^'"`\s(),;]+)['"`]"""  # a quoted module name
_MODULE = re.compile(
    # statements at a line start (an import may wrap: up to its first ";")
    rf"^[ \t]*(?:import|export)\b[^;'\"`]*?\bfrom\s*{_Q}|^[ \t]*import\s*{_Q}"
    # calls anywhere
    rf"|\b(?:require|import)\s*\(\s*{_Q}",
    re.MULTILINE,
)
ALLOWED_MODULE = "./fixtures"


def script_problems(script: GeneratedScript, secret: str) -> list[str]:
    """Checks that need no Node toolchain. ESLint does the real AST checks."""
    sid = script.scenario_ids[0]
    code = script.code
    problems: list[str] = []
    if len(re.findall(r"\btest\s*\(", code)) != 1:
        problems.append("write exactly one test(...) per file")
    if not re.search(rf"""\btest\s*\(\s*['"`]{re.escape(sid)}: """, code):
        problems.append(f"the test title must start with '{sid}: '")
    if re.search(r"\b[a-z][a-z0-9+.-]*://", code, re.IGNORECASE):
        problems.append("use relative URLs, for example page.goto('/login')")
    modules = (next(g for g in m.groups() if g) for m in _MODULE.finditer(code))
    for module in dict.fromkeys(modules):
        if module != ALLOWED_MODULE:
            problems.append(
                f"imports '{module}'; import only test and expect from './fixtures' "
                "(page objects and demoPassword are fixtures; no other file exists for this test)"
            )
    if PASSWORD_PLACEHOLDER in code or (secret and secret in code):
        problems.append("never write a password: use the demoPassword fixture")
    return [f"{script.path}: {p}" for p in problems]


def _trim(text: str, folder: Path) -> str:
    for path in (str(folder), str(PROJECT_ROOT)):  # no home paths in prompts
        text = text.replace(path + os.sep, "").replace(path, "")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()  # colour codes
    return text[:MAX_ERROR_CHARS]


def _env(folder: Path) -> dict[str, str]:
    # Minimal: no API keys or APP_* values reach Node; E2E_GENERATED_DIR points the
    # `generated` project of playwright.config.ts at this run's folder.
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(Path.home()),
        "E2E_GENERATED_DIR": str(folder),
        "NO_COLOR": "1",
    }


def _run(argv: Sequence[str], folder: Path, timeout_s: int) -> tuple[int, str, str]:
    """(exit code, stdout, stderr)."""
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv, no shell)
            list(argv),
            cwd=PROJECT_ROOT,
            env=_env(folder),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"{Path(argv[0]).name}: timed out after {timeout_s} s"
    return done.returncode, done.stdout, done.stderr


def listing_problems(report: dict[str, Any], scripts: Sequence[GeneratedScript]) -> list[str]:
    """Playwright's JSON list report → what doesn't match one-test-per-scenario."""
    problems = [str(e.get("message", e)) for e in report.get("errors", [])]
    found: dict[str, list[str]] = {}
    for suite in report.get("suites", []):
        name = Path(str(suite.get("file", ""))).name
        found.setdefault(name, []).extend(str(s.get("title", "")) for s in suite.get("specs", []))
    for script in scripts:
        titles = found.get(script.path, [])
        sid = script.scenario_ids[0]
        if len(titles) != 1:
            problems.append(f"{script.path}: Playwright found {len(titles)} tests, expected 1")
        elif not titles[0].startswith(f"{sid}: "):
            problems.append(f"{script.path}: test title {titles[0]!r} must start with '{sid}: '")
    return problems


def run_gate(folder: Path, scripts: Sequence[GeneratedScript], settings: Settings) -> GateResult:
    """All four stages on a folder the writer just wrote."""
    secret = settings.demo_password.get_secret_value()
    if problems := [p for s in scripts for p in script_problems(s, secret)]:
        return GateResult(ok=False, stage="checks", errors="\n".join(problems))

    timeout = settings.gate_timeout_s
    code, out, err = _run([str(BIN / "tsc"), "--noEmit", "-p", str(folder)], folder, timeout)
    if code != 0:
        return GateResult(ok=False, stage="tsc", errors=_trim(out + err, folder))

    eslint = [str(BIN / "eslint"), "--max-warnings=0", "--no-warn-ignored", str(folder)]
    code, out, err = _run(eslint, folder, timeout)
    if code != 0:
        return GateResult(ok=False, stage="eslint", errors=_trim(out + err, folder))

    # --list loads every spec WITHOUT a browser or the webServer (0.8 s, checked 2026-12-08)
    listing = [str(BIN / "playwright"), "test", "--list", "--project=generated", "--reporter=json"]
    code, out, err = _run(listing, folder, timeout)
    try:
        report = json.loads(out)  # stdout is the JSON report, also when a spec fails to load
    except ValueError:
        return GateResult(
            ok=False, stage="list", errors=_trim(err or out, folder) or f"exit {code}"
        )
    if problems := listing_problems(report, scripts):
        return GateResult(ok=False, stage="list", errors=_trim("\n".join(problems), folder))
    return PASSED
