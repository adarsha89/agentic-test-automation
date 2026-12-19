"""The short run report: each answer, and each reason it gives for a "no"."""

from pathlib import Path
from typing import Any

import pytest

from agentic_qa.reporting.outcome import (
    BUGS_OFF,
    PR_OFF,
    RUN_REPORT_HTML,
    RUN_REPORT_MD,
    Answer,
    finished_answers,
    stopped_answers,
    write_run_report,
)
from agentic_qa.state import (
    ApprovalDecision,
    CommitResult,
    DefectDraft,
    FiledDefect,
    NodeEvent,
    OpenedPullRequest,
)
from tests.integrations.data import BUG, DRIFT, FAILED, GREEN, state

DRAFT = DefectDraft(
    test_id="SC-2", summary="Locked user logs in", description="d", fingerprint="aqa-0000abcd"
)
FILED = FiledDefect(fingerprint="aqa-0000abcd", key="KAN-41", created=True)
NO = ApprovalDecision(approved=False, reviewer="ann", comment="wrong file")
PR = OpenedPullRequest(
    url="https://github.com/o/r/pull/7",
    number=7,
    branch="agentic-qa/kan-7",
    commit="a" * 40,
    title="Tests for KAN-7",
    draft=True,
)


def ev(node: str, detail: str) -> NodeEvent:
    return NodeEvent(node=node, detail=detail)


def finished(
    status: str = "done", bugs: bool = True, pr: bool = True, **kw: object
) -> list[Answer]:
    return finished_answers(state(**kw), status=status, file_bugs=bugs, open_pull_request=pr)


# ---- bugs drafted -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "done", "says"),
    [
        ({"defect_drafts": (DRAFT,), "filed_defects": (FILED,)}, True, "logged in Jira: KAN-41"),
        ({"defect_drafts": (DRAFT,), "defect_approval": NO}, True, "rejected at review by ann"),
        (
            {"defect_drafts": (DRAFT,), "events": [ev("file_defects", "error=401 Unauthorized")]},
            True,
            "Jira answered: 401 Unauthorized",
        ),
        ({"execution": None}, False, "No tests ran"),
        ({"execution": GREEN}, False, "No test failed (2 of 2 passed)"),
        (
            {"execution": FAILED, "diagnoses": (DRIFT,)},
            False,
            "none as a product bug: ui drift (1)",
        ),
        ({"execution": FAILED}, False, "2 tests failed, but none was diagnosed"),
        ({"execution": FAILED, "diagnoses": (BUG,)}, False, "1 product bug diagnosed"),
    ],
)
def test_bugs(kw: dict[str, Any], done: bool, says: str) -> None:
    answer = finished(**kw)[0]
    assert answer.question == "Were bugs drafted?"
    assert answer.done is done and says in answer.detail, answer.detail


@pytest.mark.parametrize(
    ("status", "bugs", "says"),
    [
        ("done", False, BUGS_OFF),
        ("rejected", True, "rejected at review, so no tests ran"),
        ("needs_clarification", True, "open questions"),
    ],
)
def test_no_bugs_before_any_test(status: str, bugs: bool, says: str) -> None:
    answer = finished(status, bugs=bugs, execution=FAILED, diagnoses=(BUG,))[0]
    assert not answer.done and says in answer.detail


# ---- draft pull request -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"pull_request": PR}, "pull/7, still a draft"),
        ({"pull_request": PR.model_copy(update={"state": "closed"})}, "closed because"),
        (
            {"commit": CommitResult(branch="b", files=(), detail="ok", url="https://gh/pr/9")},
            "https://gh/pr/9, opened after the commit was approved",
        ),
    ],
)
def test_a_pull_request_was_created(kw: dict[str, Any], says: str) -> None:
    answer = finished(**kw)[1]
    assert answer.question == "Was a draft pull request created?"
    assert answer.done and says in answer.detail, answer.detail


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"events": [ev("open_pull_request", "error=push rejected")]}, "GitHub could not open it"),
        ({"commit_approval": NO}, "The pull request was rejected at review by ann (wrong file)"),
        ({"repo_changes_approval": NO}, "The repository changes were rejected"),
        (
            {"events": [ev("repo_write", "skipped (scripts not approved or not green)")]},
            "No repository changes were written: scripts not approved or not green.",
        ),
        ({"events": [ev("repo_write", "error=clone gone")]}, "written: clone gone."),
        ({"execution": None}, "No tests ran"),
        ({"execution": GREEN}, "No repository changes were written"),
    ],
)
def test_no_pull_request(kw: dict[str, Any], says: str) -> None:
    answer = finished(**kw)[1]
    assert not answer.done and says in answer.detail, answer.detail


def test_pull_requests_off() -> None:
    assert finished(pr=False)[1] == Answer("Was a draft pull request created?", False, PR_OFF)


def test_the_newest_error_wins() -> None:
    events = [ev("open_pull_request", "error=old"), ev("commit_tests", "error=new")]
    assert finished(events=events)[1].detail.endswith("new")


# ---- failed or cancelled ------------------------------------------------------------------


def stopped(
    st: object, status: str = "failed", reason: str = "Runner crashed", mode: str = "create",
    bugs: bool = True,
) -> tuple[Answer, Answer]:  # fmt: skip
    tests, bugs_ = stopped_answers(
        st,  # type: ignore[arg-type]
        status=status,
        reason=reason,
        mode=mode,  # type: ignore[arg-type]
        file_bugs=bugs,
    )
    return tests, bugs_


def test_failed_before_the_first_checkpoint() -> None:
    tests, bugs = stopped(None)
    assert tests == Answer(
        "Were test cases created?",
        False,
        "The run failed before its first step: Runner crashed, before any test case was written.",
    )
    assert bugs.question == "Were bugs logged?" and not bugs.done
    assert "before any test ran" in bugs.detail


def test_failed_after_tests_were_written() -> None:
    st = state(events=[ev("execution", "run=1")])
    tests, bugs = stopped(st)
    assert tests.done and "2 test files written and approved" in tests.detail
    assert "failed after the step 'execution': Runner crashed" in tests.detail
    assert not bugs.done and "before any test ran" in bugs.detail


def test_tests_written_but_not_approved() -> None:
    tests, _ = stopped(state(script_approval=None, events=[ev("automation", "")]))
    assert tests.done and "not approved" in tests.detail


def test_cancelled_and_time_limit() -> None:
    st = state(scripts=(), events=[ev("test_design", "")])
    assert "was cancelled after the step 'test design'" in stopped(st, "cancelled", "")[0].detail
    limit = stopped(st, "cancelled", "time limit reached")[0].detail
    assert "reached its time limit after the step 'test design'" in limit


@pytest.mark.parametrize(
    ("mode", "says"), [("rerun", "re-runs an earlier run"), ("repo_tests", "your repository")]
)
def test_modes_that_create_no_tests(mode: str, says: str) -> None:
    tests, _ = stopped(state(), mode=mode)
    assert not tests.done and says in tests.detail


@pytest.mark.parametrize(
    ("kw", "bugs", "done", "says"),
    [
        ({"filed_defects": (FILED,)}, True, True, "Logged in Jira: KAN-41"),
        ({}, False, False, BUGS_OFF),
        ({"defect_drafts": (DRAFT,)}, True, False, "1 bug drafted, but the run failed"),
        ({"execution": GREEN}, True, False, "No test failed"),
        ({"execution": FAILED, "diagnoses": (DRIFT,)}, True, False, "none as a product bug"),
    ],
)
def test_bugs_of_a_stopped_run(kw: dict[str, Any], bugs: bool, done: bool, says: str) -> None:
    answer = stopped(state(**kw), bugs=bugs)[1]
    assert answer.done is done and says in answer.detail, answer.detail


# ---- the files ----------------------------------------------------------------------------


def test_the_files_hold_only_the_two_answers(tmp_path: Path) -> None:
    answers = finished(execution=GREEN, pr=False)
    md, page = write_run_report(answers, tmp_path, "Run report: x")
    assert (md.name, page.name) == (RUN_REPORT_MD, RUN_REPORT_HTML)
    assert md.read_text() == (
        "# Run report: x\n\n## Were bugs drafted?\n\nNo. No test failed (2 of 2 passed).  \n\n"
        f"## Was a draft pull request created?\n\nNo. {PR_OFF}\n"
    )
    assert page.read_text().count("<h2>") == 2
