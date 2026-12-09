"""Playwright JSON report -> TestOutcomes. Pure: no files, no subprocesses.

Report shape (checked on @playwright/test 1.65.2, 2026-12-08):
    {"suites": [{"file", "specs": [{"title", "tests": [{"status", "results": [
        {"status", "duration", "error": {"message"}, "errorLocation": {"file", "line"},
         "attachments": [{"name", "path"}], ...}]}]}], "suites": [...]}],
     "errors": [{"message"}], "stats": {...}}
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agentic_qa.state import TestOutcome

MAX_ERROR_CHARS = 2000
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SCENARIO = re.compile(r"^(SC-\d+): ")


class ReportError(ValueError):
    """The report has no test results: the run itself failed (D28)."""


def clean(text: object) -> str | None:
    """ANSI colour codes out, trimmed. Error text can contain page content: untrusted."""
    if not isinstance(text, str) or not text.strip():
        return None
    return _ANSI.sub("", text).strip()[:MAX_ERROR_CHARS]


def relative(path: object, run_folder: Path) -> str | None:
    """A report path as a path relative to the run folder; None if absent or outside it."""
    if not isinstance(path, str) or not path:
        return None
    resolved = Path(path).resolve()
    folder = run_folder.resolve()
    return str(resolved.relative_to(folder)) if resolved.is_relative_to(folder) else None


def _location(loc: object, run_folder: Path) -> str | None:
    if not isinstance(loc, dict):
        return None
    file = relative(loc.get("file"), run_folder) or Path(str(loc.get("file", "?"))).name
    return f"{file}:{loc.get('line', '?')}"


def _errors(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Every error of a result. A TEST timeout reports two: "Test timeout of 30000ms
    exceeded." and the action that was waiting ("locator.click: … waiting for getByRole(…)").
    `error` holds only the first; Step 8 needs the second (recorded 2026-12-08)."""
    errors = [e for e in result.get("errors") or [] if isinstance(e, dict)]
    first = result.get("error")
    return errors or ([first] if isinstance(first, dict) else [])


def _error_text(errors: list[dict[str, Any]], run_folder: Path) -> str | None:
    """All messages, de-duplicated, without the absolute run-folder path (machine-specific)."""
    prefix = f"{run_folder.resolve()}/"
    seen: list[str] = []
    for e in errors:
        text = (clean(e.get("message")) or "").replace(prefix, "").replace(f"{run_folder}/", "")
        if text and text not in seen:
            seen.append(text)
    return "\n\n".join(seen)[:MAX_ERROR_CHARS] if seen else None


def _specs(suite: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield from suite.get("specs", [])
    for child in suite.get("suites", []):  # test.describe() blocks nest suites
        yield from _specs(child)


def parse_report(report: dict[str, Any], run_folder: Path) -> tuple[TestOutcome, ...]:
    outcomes: list[TestOutcome] = []
    for suite in report.get("suites", []):
        for spec in _specs(suite):
            title = str(spec.get("title", ""))
            match = _SCENARIO.match(title)
            for test in spec.get("tests", []):
                results = test.get("results") or []
                if not results:  # listed but never started (e.g. run aborted)
                    continue
                result = results[-1]  # the last attempt (retries: 0 -> the only one)
                files = {a.get("name"): a.get("path") for a in result.get("attachments", [])}
                found = _errors(result)
                located = next((e["location"] for e in found if e.get("location")), None)
                outcomes.append(
                    TestOutcome(
                        test_id=match.group(1) if match else title,
                        title=title,
                        status=result["status"],
                        duration_ms=int(result.get("duration", 0)),
                        error=_error_text(found, run_folder),
                        error_location=_location(
                            result.get("errorLocation") or located, run_folder
                        ),
                        trace=relative(files.get("trace"), run_folder),
                        screenshot=relative(files.get("screenshot"), run_folder),
                        error_context=relative(files.get("error-context"), run_folder),
                    )
                )
    if not outcomes:
        errors = [clean(e.get("message")) or "?" for e in report.get("errors", [])]
        raise ReportError("no test results: " + ("; ".join(errors) or "empty report"))
    return tuple(outcomes)
