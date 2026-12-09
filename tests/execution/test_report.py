"""Playwright JSON report -> TestOutcomes. Recorded reports + small hand-made ones."""

from pathlib import Path
from typing import Any

import pytest

from agentic_qa.execution.report import ReportError, clean, parse_report, relative
from tests.fakes import recorded_report

RUN = Path("/sandbox/generated_tests/run-1")


def test_recorded_run_one_pass_one_fail() -> None:
    passed, failed = parse_report(recorded_report("one-pass-one-fail", RUN), RUN)

    assert (passed.test_id, passed.status, passed.error) == ("SC-1", "passed", None)
    assert passed.title == "SC-1: valid login shows the Products page"
    assert passed.trace is None and passed.screenshot is None  # artifacts only on failure

    assert (failed.test_id, failed.status) == ("SC-2", "failed")
    assert failed.error is not None
    assert failed.error.startswith("Error: expect(locator).toBeVisible() failed")
    assert "\x1b[" not in failed.error  # colour codes stripped
    assert "getByRole('heading', { name: 'Productz' })" in failed.error
    assert failed.error_location == "sc-2.spec.ts:8"
    assert failed.trace is not None and failed.trace.endswith("trace.zip")
    assert failed.screenshot is not None and failed.screenshot.endswith(".png")
    assert failed.error_context is not None and failed.error_context.endswith("error-context.md")
    assert failed.trace.startswith("test-results/")  # relative to the run folder
    assert failed.duration_ms > 0


def test_a_run_with_no_results_is_a_report_error() -> None:
    report = recorded_report("server-did-not-start", RUN)
    with pytest.raises(ReportError, match="webServer was not able to start"):
        parse_report(report, RUN)


def test_an_empty_report_is_a_report_error() -> None:
    with pytest.raises(ReportError, match="empty report"):
        parse_report({"suites": [], "errors": []}, RUN)


def _result(status: str, **extra: Any) -> dict[str, Any]:
    return {"status": status, "duration": 12.7, "attachments": [], **extra}


def _report(*specs: dict[str, Any], nested: bool = False) -> dict[str, Any]:
    suite: dict[str, Any] = {"file": "sc-1.spec.ts", "specs": list(specs), "suites": []}
    if nested:  # a test.describe() block: specs live one suite deeper
        suite = {"file": "sc-1.spec.ts", "specs": [], "suites": [suite]}
    return {"suites": [suite], "errors": []}


def _spec(title: str, *results: dict[str, Any]) -> dict[str, Any]:
    return {"title": title, "tests": [{"results": list(results)}]}


def test_nested_suites_timed_out_and_untitled_tests() -> None:
    report = _report(
        _spec("SC-3: slow page", _result("timedOut")),
        _spec("no scenario id", _result("skipped")),
        nested=True,
    )
    slow, untitled = parse_report(report, RUN)
    assert (slow.test_id, slow.status, slow.duration_ms) == ("SC-3", "timedOut", 12)
    assert (untitled.test_id, untitled.status) == ("no scenario id", "skipped")


def test_the_last_attempt_wins_and_unstarted_tests_are_skipped() -> None:
    report = _report(
        _spec("SC-1: a", _result("failed"), _result("passed")),
        {"title": "SC-2: never started", "tests": [{"results": []}]},
    )
    (only,) = parse_report(report, RUN)
    assert (only.test_id, only.status) == ("SC-1", "passed")


def test_attachment_paths_outside_the_run_folder_are_dropped() -> None:
    attachments = [
        {"name": "trace", "path": "/etc/passwd"},
        {"name": "screenshot", "path": str(RUN / "../other-run/x.png")},
        {"name": "error-context", "path": str(RUN / "test-results/a/error-context.md")},
    ]
    (o,) = parse_report(_report(_spec("SC-1: a", _result("failed", attachments=attachments))), RUN)
    assert (o.trace, o.screenshot) == (None, None)
    assert o.error_context == "test-results/a/error-context.md"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("  ", None),
        ("\x1b[31mred\x1b[39m text", "red text"),
        ("x" * 3000, "x" * 2000),
    ],
)
def test_clean(raw: object, expected: str | None) -> None:
    assert clean(raw) == expected


def test_relative() -> None:
    assert relative(str(RUN / "test-results/t.zip"), RUN) == "test-results/t.zip"
    assert relative(None, RUN) is None
    assert relative(str(RUN.parent / "x"), RUN) is None


def test_a_test_timeout_keeps_the_waiting_action_and_its_location() -> None:
    # Shape recorded 2026-12-08 (Step 8, ShopFlow v2 "Sign in"): two errors, `error` = first.
    first = {"message": "\x1b[31mTest timeout of 30000ms exceeded.\x1b[39m"}
    action = {
        "message": "Error: locator.click: Test timeout of 30000ms exceeded.\nCall log:\n"
        "  - waiting for getByRole('button', { name: 'Login' })\n"
        f"    at {RUN}/sc-1.spec.ts:7:53",
        "location": {"file": f"{RUN}/sc-1.spec.ts", "line": 7, "column": 53},
    }
    result = _result("timedOut", error=first, errors=[first, action])
    (outcome,) = parse_report(_report(_spec("SC-1: login", result)), RUN)
    assert outcome.error is not None
    assert outcome.error.startswith("Test timeout of 30000ms exceeded.\n\nError: locator.click")
    assert "waiting for getByRole('button', { name: 'Login' })" in outcome.error
    assert str(RUN) not in outcome.error and "at sc-1.spec.ts:7:53" in outcome.error
    assert outcome.error_location == "sc-1.spec.ts:7"  # from the action's location


def test_only_error_without_errors_list_still_works() -> None:
    result = _result("failed", error={"message": "Error: boom"})
    (outcome,) = parse_report(_report(_spec("SC-1: a", result)), RUN)
    assert outcome.error == "Error: boom"
