"""The short run report: two questions, each answered yes, or no with the reason.

A run that ends asks: were bugs drafted, and was a draft pull request created? A run that
failed or was cancelled asks: were test cases created, and were bugs logged? Every answer is
read from the workflow state and its node events, never from a model."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentic_qa.reporting.report import Section, render_html, render_markdown
from agentic_qa.state import ApprovalDecision, WorkflowState

Mode = Literal["create", "rerun", "repo_tests"]
RUN_REPORT_MD, RUN_REPORT_HTML = "run-report.md", "run-report.html"
MAX_DETAIL = 300
PR_OFF = '"Open a pull request" was off for this run.'
BUGS_OFF = '"File bugs" was off for this run.'

_SKIPPED = re.compile(r"skipped \((.*)\)", re.DOTALL)
_PR_STATE = {
    "draft": "still a draft",
    "ready": "marked ready for review after the changes were approved",
    "closed": "closed because the changes were rejected",
}


@dataclass(frozen=True)
class Answer:
    question: str
    done: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {"question": self.question, "done": self.done, "detail": self.detail}


# ---- reading the state --------------------------------------------------------------------


def _cut(text: str, n: int = MAX_DETAIL) -> str:
    one = " ".join(text.split())
    return one if len(one) <= n else one[: n - 1] + "…"


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _rejected(decision: ApprovalDecision | None) -> str | None:
    if decision is None or decision.approved:
        return None
    why = f"rejected at review by {decision.reviewer}"
    return why + (f" ({_cut(decision.comment, 150)})" if decision.comment.strip() else "")


def _last(state: WorkflowState, *nodes: str) -> str:
    """The detail of the newest event of these nodes; "" when none of them ran."""
    for event in reversed(state.events):
        if event.node in nodes:
            return event.detail
    return ""


def _error(detail: str) -> str | None:
    return _cut(detail.removeprefix("error=")) if detail.startswith("error=") else None


def _skipped(detail: str) -> str | None:
    found = _SKIPPED.fullmatch(detail)
    return found.group(1) if found else None


def _keys(state: WorkflowState) -> str:
    return ", ".join(
        f"{d.key}{'' if d.created else ' (already filed)'}" for d in state.filed_defects
    )


def _not_product_bugs(state: WorkflowState) -> str | None:
    """Failures were diagnosed, none as a product bug: say what they were instead."""
    if not state.diagnoses or any(d.category == "product_bug" for d in state.diagnoses):
        return None
    kinds = Counter(d.category.replace("_", " ") for d in state.diagnoses)
    listed = ", ".join(f"{kind} ({count})" for kind, count in sorted(kinds.items()))
    return f"{_n(len(state.diagnoses), 'failure')} diagnosed, none as a product bug: {listed}."


def _test_reason(state: WorkflowState) -> str:
    """Why no bug came out of the tests that ran (or did not run)."""
    run = state.execution
    if run is None:
        return "No tests ran, so there were no failures to report."
    if why := _not_product_bugs(state):
        return why
    product = sum(d.category == "product_bug" for d in state.diagnoses)
    if product:
        return f"{_n(product, 'product bug')} diagnosed, but no bug was drafted."
    if not run.failed:
        passed = sum(o.status == "passed" for o in run.outcomes)
        return f"No test failed ({passed} of {len(run.outcomes)} passed)."
    return f"{_n(len(run.failed), 'test')} failed, but none was diagnosed as a product bug."


# ---- a run that ended ---------------------------------------------------------------------


def ended_status(state: WorkflowState) -> str:
    """How a run that reached the end of the workflow ended (the CLI's exit codes, too)."""
    if state.script_approval is not None and not state.script_approval.approved:
        return "rejected"
    if state.change_plan_approval is not None and not state.change_plan_approval.approved:
        return "rejected"
    if state.execution is None and state.requirement and state.requirement.blocking_questions:
        return "needs_clarification"
    return "done"


def bugs_answer(state: WorkflowState, *, file_bugs: bool, status: str) -> Answer:
    question = "Were bugs drafted?"
    drafts = len(state.defect_drafts)
    if drafts:
        parts = [f"{_n(drafts, 'bug draft')} for the product bugs found"]
        if state.filed_defects:
            parts.append(f"logged in Jira: {_keys(state)}")
        elif why := _rejected(state.defect_approval):
            parts.append(f"not logged: {why}")
        elif error := _error(_last(state, "file_defects")):
            parts.append(f"not logged, Jira answered: {error}")
        return Answer(question, True, "; ".join(parts) + ".")
    if state.filed_defects:  # only those filed at "Review the tests"
        return Answer(question, True, f'Logged in Jira from "Review the tests": {_keys(state)}.')
    if not file_bugs:
        return Answer(question, False, BUGS_OFF)
    if status == "rejected":
        return Answer(question, False, "The run was rejected at review, so no tests ran.")
    if status == "needs_clarification":
        return Answer(question, False, "The story still has open questions, so no tests ran.")
    return Answer(question, False, _test_reason(state))


def _no_pull_request(state: WorkflowState, *, wanted: bool, off: str, status: str) -> str:
    if not wanted:
        return off
    if status == "rejected":
        return "The run was rejected at review, so nothing was written to the repository."
    if status == "needs_clarification":
        return "The story still has open questions, so no tests were written."
    if error := _error(_last(state, "commit_tests", "open_pull_request")):
        return f"GitHub could not open it: {error}"
    if why := _rejected(state.commit_approval):
        return f"The pull request was {why}."
    if why := _rejected(state.repo_changes_approval):
        return f"The repository changes were {why}."
    if why := _rejected(state.failing_tests_approval):
        return f"The failing tests were {why}."
    if state.repo_changes is None:
        detail = _last(state, "repo_write")
        if why := _error(detail) or _skipped(detail):
            return f"No repository changes were written: {why}."
        if state.execution is None:
            return "No tests ran, so there was nothing to put in a pull request."
        return "No repository changes were written, so there was nothing to put in one."
    if why := _skipped(_last(state, "draft_commit")):
        return f"Nothing was pushed: {why}."
    return "No pull request was opened."


def pull_request_answer(
    state: WorkflowState, *, wanted: bool, status: str, off: str = PR_OFF
) -> Answer:
    question = "Was a draft pull request created?"
    pr = state.pull_request
    if pr is not None:
        detail = f"{pr.url}, {_PR_STATE[pr.state]}"
        if error := _error(_last(state, "settle_pull_request")):
            detail += f" (GitHub answered: {error})"
        return Answer(question, True, detail + ".")
    if state.commit is not None and state.commit.url:
        return Answer(question, True, f"{state.commit.url}, opened after the commit was approved.")
    return Answer(question, False, _no_pull_request(state, wanted=wanted, off=off, status=status))


def finished_answers(
    state: WorkflowState,
    *,
    status: str,
    file_bugs: bool,
    open_pull_request: bool,
    pr_off: str = PR_OFF,
) -> list[Answer]:
    return [
        bugs_answer(state, file_bugs=file_bugs, status=status),
        pull_request_answer(state, wanted=open_pull_request, status=status, off=pr_off),
    ]


# ---- a run that failed or was cancelled ---------------------------------------------------


def _stop(state: WorkflowState | None, status: str, reason: str) -> str:
    """How the run stopped, to end a sentence: "failed after 'execution': ..."."""
    step = state.events[-1].node.replace("_", " ") if state and state.events else ""
    after = f" after the step '{step}'" if step else " before its first step"
    if status == "failed":
        return f"failed{after}: {_cut(reason, 200)}" if reason else f"failed{after}"
    if reason == "time limit reached":
        return f"reached its time limit{after}"
    return f"was cancelled{after}"


def stopped_answers(
    state: WorkflowState | None, *, status: str, reason: str, mode: Mode, file_bugs: bool
) -> list[Answer]:
    """The two answers for a run that ended without finishing; state: its last checkpoint."""
    stop = _stop(state, status, reason)

    tests_q = "Were test cases created?"
    if mode == "rerun":
        tests = Answer(tests_q, False, "This run re-runs an earlier run's tests; it creates none.")
    elif mode == "repo_tests":
        tests = Answer(tests_q, False, "This run runs your repository's tests; it creates none.")
    elif state is not None and state.scripts:
        count = _n(len(state.scripts), "test file")
        approval = state.script_approval
        if approval is not None and approval.approved:
            tests = Answer(tests_q, True, f"{count} written and approved; then the run {stop}.")
        else:
            tests = Answer(tests_q, True, f"{count} written but not approved; the run {stop}.")
    else:
        tests = Answer(tests_q, False, f"The run {stop}, before any test case was written.")

    bugs_q = "Were bugs logged?"
    if state is not None and state.filed_defects:
        bugs = Answer(bugs_q, True, f"Logged in Jira: {_keys(state)}; then the run {stop}.")
    elif not file_bugs:
        bugs = Answer(bugs_q, False, BUGS_OFF)
    elif state is not None and state.defect_drafts:
        drafted = _n(len(state.defect_drafts), "bug")
        bugs = Answer(bugs_q, False, f"{drafted} drafted, but the run {stop} before logging.")
    elif state is None or state.execution is None:
        bugs = Answer(bugs_q, False, f"The run {stop}, before any test ran.")
    else:
        bugs = Answer(bugs_q, False, f"{_test_reason(state)} Then the run {stop}.")
    return [tests, bugs]


# ---- the files ----------------------------------------------------------------------------


def write_run_report(answers: list[Answer], folder: Path, title: str) -> tuple[Path, Path]:
    """run-report.md + run-report.html: one section per question, nothing else."""
    sections = [Section(a.question, [f"{'Yes' if a.done else 'No'}. {a.detail}"]) for a in answers]
    folder.mkdir(parents=True, exist_ok=True)
    md, page = folder / RUN_REPORT_MD, folder / RUN_REPORT_HTML
    md.write_text(render_markdown(sections, title), encoding="utf-8")
    page.write_text(render_html(sections, title), encoding="utf-8")
    return md, page
