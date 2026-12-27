"""Playwright JSON report -> TestOutcomes. Pure: no files, no subprocesses.

Report shape (checked on @playwright/test 1.65.2, 2026-12-08):
    {"suites": [{"file", "specs": [{"title", "tests": [{"status", "results": [
        {"status", "duration", "error": {"message"}, "errorLocation": {"file", "line"},
         "attachments": [{"name", "path"}], ...}]}]}], "suites": [...]}],
     "errors": [{"message"}], "stats": {...}}
"""

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from agentic_qa.state import RepoSuite, TestOutcome

MAX_ERROR_CHARS = 2000
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SCENARIO = re.compile(r"^(SC-\d+): ")


SNAPSHOTS_ATTACHMENT = "aria-snapshots"  # e2e/fixtures.ts pageRecorder (D86)
FAILURE_URL = "failure-url"
MAX_CAPTURED_PER_TEST = 20
MAX_URL_CHARS = 2000


@dataclass(frozen=True)
class CapturedPage:
    """One page a passing test saw (the `aria-snapshots` attachment), for the store (D85)."""

    test: str  # the test's title
    url: str
    title: str
    aria: str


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


def _annotation(result: dict[str, Any], test: dict[str, Any], kind: str) -> str | None:
    """A runtime annotation's description (Playwright reports them on the result and/or
    the test, depending on the version)."""
    for a in (result.get("annotations") or []) + (test.get("annotations") or []):
        if isinstance(a, dict) and a.get("type") == kind and isinstance(a.get("description"), str):
            return str(a["description"])
    return None


def _captured(result: dict[str, Any], title: str) -> list[CapturedPage]:
    out: list[CapturedPage] = []
    for a in result.get("attachments", []):
        if a.get("name") != SNAPSHOTS_ATTACHMENT or not isinstance(a.get("body"), str):
            continue
        try:
            items = json.loads(base64.b64decode(a["body"], validate=True))
        except (binascii.Error, ValueError):
            continue
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            url, page_title, aria = item.get("url"), item.get("title"), item.get("aria")
            if isinstance(url, str) and isinstance(aria, str) and aria.strip():
                safe_title = page_title if isinstance(page_title, str) else ""
                out.append(CapturedPage(title, url[:MAX_URL_CHARS], safe_title[:200], aria))
    return out[:MAX_CAPTURED_PER_TEST]


def captured_pages(report: dict[str, Any]) -> list[CapturedPage]:
    """Every captured page of every test whose LAST attempt passed (D85: never a failure)."""
    out: list[CapturedPage] = []
    for suite in report.get("suites", []):
        for spec in _specs(suite):
            for test in spec.get("tests", []):
                results = test.get("results") or []
                if results and results[-1].get("status") == "passed":
                    out += _captured(results[-1], str(spec.get("title", "")))
    return out


_SLUG = re.compile(r"[a-z0-9]+")


def repo_test_id(file: str, title: str) -> str:
    """A team-repo test's id (D88): slug + 8 hex of the full name; unique, a folder name."""
    words = "-".join(_SLUG.findall(f"{PurePosixPath(file).stem} {title}".lower()))
    digest = hashlib.sha256(f"{file}::{title}".encode()).hexdigest()[:8]
    return f"{words[:55].strip('-') or 'test'}-{digest}"


def titled_specs(
    suite: dict[str, Any], file: str = "", parents: tuple[str, ...] = ()
) -> Iterator[tuple[dict[str, Any], str, str]]:
    """(spec, file, "describe > … > title"). The file-level suite is titled with the file
    name: it is not a describe."""
    file = str(suite.get("file") or file)
    title = str(suite.get("title", ""))
    here = parents if title in ("", file) else (*parents, title)
    for spec in suite.get("specs", []):
        yield spec, file, " > ".join((*here, str(spec.get("title", ""))))
    for child in suite.get("suites", []):
        yield from titled_specs(child, file, here)


def _named(
    report: dict[str, Any], repo: RepoSuite | None
) -> Iterator[tuple[dict[str, Any], str, str]]:
    """(spec, test id, title). Generated runs: the SC-N id of the title. Team-repo runs:
    the selected tests only (a grep may catch a namesake), by repo_test_id."""
    for suite in report.get("suites", []):
        if repo is None:
            for spec in _specs(suite):
                title = str(spec.get("title", ""))
                match = _SCENARIO.match(title)
                yield spec, match.group(1) if match else title, title
            continue
        selected = {t.test_id for t in repo.tests}
        for spec, file, full in titled_specs(suite):
            tid = repo_test_id(file, full)
            if tid in selected:
                yield spec, tid, full


FIXED = "Expected to fail, but passed: the bug seems fixed, so remove test.fail from this test."


def parse_report(
    report: dict[str, Any], run_folder: Path, *, repo: RepoSuite | None = None
) -> tuple[TestOutcome, ...]:
    outcomes: list[TestOutcome] = []
    for spec, tid, title in _named(report, repo):
        for test in spec.get("tests", []):
            if repo is not None and test.get("projectName") != repo.project:
                continue  # the repo's setup / teardown projects are not results
            results = test.get("results") or []
            if not results:  # listed but never started (e.g. run aborted)
                continue
            result = results[-1]  # the last attempt (retries: 0 -> the only one)
            files = {a.get("name"): a.get("path") for a in result.get("attachments", [])}
            found = _errors(result)
            status = result["status"]
            if repo is not None and test.get("expectedStatus") == "failed":  # test.fail()
                if status == "failed":
                    status, found = "passed", []
                elif status == "passed":
                    status, found = "failed", [{"message": FIXED}]
            located = next((e["location"] for e in found if e.get("location")), None)
            failure_url = _annotation(result, test, FAILURE_URL)
            outcomes.append(
                TestOutcome(
                    test_id=tid,
                    title=title,
                    status=status,
                    duration_ms=int(result.get("duration", 0)),
                    error=_error_text(found, run_folder),
                    error_location=_location(result.get("errorLocation") or located, run_folder),
                    trace=relative(files.get("trace"), run_folder),
                    screenshot=relative(files.get("screenshot"), run_folder),
                    error_context=relative(files.get("error-context"), run_folder),
                    failure_url=failure_url[:MAX_URL_CHARS] if failure_url else None,
                )
            )
    if not outcomes:
        errors = [clean(e.get("message")) or "?" for e in report.get("errors", [])]
        raise ReportError("no test results: " + ("; ".join(errors) or "empty report"))
    return tuple(outcomes)
