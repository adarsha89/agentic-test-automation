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


# ---- D85/D86: captured pages and the failure URL (recorded 2026-12-11, Playwright 1.65.2) --


def test_captured_pages_of_passing_tests() -> None:
    from agentic_qa.execution.report import captured_pages

    pages = captured_pages(recorded_report("captured-two-pass", Path("/r")))
    by_test = {(p.test.split(":")[0], p.url.rsplit("/", 1)[1]) for p in pages}
    assert by_test == {("SC-1", "login"), ("SC-1", "inventory"), ("SC-2", "login")}
    assert all(p.aria.startswith("- ") and "[ref=" in p.aria for p in pages)  # mode "ai"
    assert {p.title for p in pages} == {"Login | ShopFlow", "Products | ShopFlow"}


def test_a_failing_test_has_its_failure_url_and_no_captured_pages() -> None:
    from agentic_qa.execution.report import captured_pages

    report = recorded_report("failure-url", Path("/r"))
    (outcome,) = parse_report(report, Path("/r"))
    assert outcome.status == "timedOut"
    assert outcome.failure_url is not None and outcome.failure_url.endswith("/login")
    assert captured_pages(report) == []


@pytest.mark.parametrize("body", ["not base64!", "bm90IGpzb24=", "W3sidXJsIjogMX1d"])
def test_a_broken_attachment_is_ignored(body: str) -> None:
    from agentic_qa.execution.report import captured_pages

    result = {
        "status": "passed",
        "attachments": [
            {"name": "aria-snapshots", "contentType": "application/json", "body": body}
        ],
    }
    report = {"suites": [{"specs": [{"title": "SC-1: t", "tests": [{"results": [result]}]}]}]}
    assert captured_pages(report) == []


# ---- --repo-tests (D88): the team repo's report (recorded 2026-12-11) ------------------


def _repo_suite() -> Any:
    import json

    from agentic_qa.automation_repo.suite import listed_tests
    from agentic_qa.state import RepoSuite

    listed = json.loads((Path(__file__).parents[1] / "data/repo_runs/list.json").read_text())
    return RepoSuite(
        repo_url="u",
        repo_commit="a" * 40,
        project="chromium",
        tests=tuple(listed_tests(listed, "chromium")),
        manifest={},
    )


def _repo_report(name: str, folder: Path) -> dict[str, Any]:
    import json

    text = (Path(__file__).parents[1] / f"data/repo_runs/{name}.json").read_text()
    report: dict[str, Any] = json.loads(text.replace("<run>", str(folder)))
    return report


def test_a_repo_run_reports_the_selected_test_of_the_project_only() -> None:
    folder = Path("/copy")
    (outcome,) = parse_report(_repo_report("passed", folder), folder, repo=_repo_suite())
    assert outcome.test_id == "login-spec-shopflow-login-logs-in-with-valid-credential-9b5d8680"
    assert outcome.title.startswith("ShopFlow login > logs in")  # describe > title
    assert outcome.status == "passed"


def test_a_repo_failure_has_its_page_object_location_and_url() -> None:
    folder = Path("/copy")
    (outcome,) = parse_report(_repo_report("probe-discover", folder), folder, repo=_repo_suite())
    assert outcome.status == "failed"
    assert outcome.error_location == "pages/shopflow/login.page.ts:30"
    assert outcome.failure_url is not None and outcome.failure_url.endswith("/login")
    assert "getByRole('button', { name: 'Login' })" in (outcome.error or "")


def test_an_unselected_test_is_not_a_result() -> None:
    suite = _repo_suite()
    other = suite.tests[0].model_copy(update={"test_id": "other-test-00000000"})
    report = _repo_report("passed", Path("/copy"))
    with pytest.raises(ReportError):
        parse_report(report, Path("/copy"), repo=suite.model_copy(update={"tests": (other,)}))


@pytest.mark.parametrize(
    ("expected", "status", "seen"),
    [
        ("failed", "failed", "passed"),
        ("failed", "passed", "failed"),
        ("failed", "timedOut", "timedOut"),
        ("passed", "failed", "failed"),
    ],
)
def test_a_repo_test_marked_as_expected_to_fail(expected: str, status: str, seen: str) -> None:
    """test.fail() (D116), as Playwright 1.65.2 reports it: status stays what happened."""
    from agentic_qa.execution.report import repo_test_id
    from agentic_qa.state import RepoSuite, RepoTest

    test = RepoTest(test_id=repo_test_id("a.spec.ts", "price"), file="a.spec.ts", title="price")
    suite = RepoSuite(
        repo_url="local", repo_commit="0" * 40, project="chromium", tests=(test,), manifest={}
    )
    result = {"status": status, "duration": 1, "errors": [{"message": "x"}]}
    run = {"projectName": "chromium", "expectedStatus": expected, "results": [result]}
    report = {
        "suites": [
            {
                "title": "a.spec.ts",
                "file": "a.spec.ts",
                "specs": [{"title": "price", "tests": [run]}],
            }
        ]
    }
    (outcome,) = parse_report(report, Path("/x"), repo=suite)
    assert outcome.status == seen
    assert (outcome.error is None) is (seen == "passed")
    assert ("remove test.fail" in (outcome.error or "")) is (status == "passed")
