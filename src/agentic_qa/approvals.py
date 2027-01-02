"""What each human gate asks for, in words (D103).

    describe_approval(payload, settings) -> ApprovalText   # the step, what "y" does, else

Code builds every sentence from counts, branch names and settings. Model-written text (notes,
reasons, rationale) never goes in: a model must not word the question that approves its work.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agentic_qa.engine.config import EngineConfig


@dataclass(frozen=True)
class ApprovalText:
    kind: str  # the gate's node name: approve_scripts
    step: str  # "run the generated tests"
    approve: str  # what "y" does
    reject: str  # what any other answer does

    def block(self) -> str:
        return (
            f"\nApproval needed: {self.step} ({self.kind})\n"
            f"  If you approve: {self.approve}\n"
            f"  Otherwise:      {self.reject}"
        )

    def prompt(self) -> str:
        return f"Approve: {self.step}? [y/N] "


def _n(count: int, noun: str, plural: str = "s") -> str:
    return f"{count} {noun}{'' if count == 1 else plural}"


def _change_plan(payload: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        "use the change plan",
        f"the Automation Agent writes the tests from this plan "
        f"({_n(len(payload['items']), 'item')}); the automation repo is not changed yet",
        "the run ends; no tests are written",
    )


def _target(settings: EngineConfig | None) -> str:
    if settings is None:
        return "the application under test"
    if settings.target_throwaway:
        return f"a fresh local copy of {settings.target_app_name}"
    return f"{settings.target_origin} (its data stays after the run)"


def _scripts(payload: Mapping[str, Any], settings: EngineConfig | None) -> tuple[str, str, str]:
    reject = "the run ends; no test is run"
    if "repo" in payload:  # --repo-tests (D89)
        return (
            "run the automation repo's tests",
            f"run {_n(len(payload['repo_tests']), 'test')} from {payload['repo']} "
            "in a sandbox copy of the repo",
            reject,
        )
    return (
        "run the generated tests",
        f"run {_n(len(payload['scripts']), 'test script')} with "
        f"{_n(len(payload['pages']), 'page object')} against {_target(settings)}",
        reject,
    )


def _heal(payload: Mapping[str, Any]) -> tuple[str, str, str]:
    counts = (
        (len(payload["patches"]), "locator fix"),
        (len(payload["assertion_patches"]), "assertion fix"),
    )
    fixes = " and ".join(_n(count, noun, "es") for count, noun in counts if count)
    return (
        "apply the test fixes",
        f"apply {fixes} to this run's copy of the tests, then run the tests again",
        "no fix is applied; the run continues with the failed results",
    )


def _repo_changes(
    payload: Mapping[str, Any], settings: EngineConfig | None
) -> tuple[str, str, str]:
    where = settings.automation_repo_dir if settings else "the automation repo clone"
    return (
        "write to the automation repo",
        f"write {_n(len(payload['files']), 'file')} to branch {payload['branch']} in {where}; "
        "nothing is committed unless --commit (asked separately)",
        "nothing is written to the automation repo; the run continues",
    )


def _defects(payload: Mapping[str, Any], settings: EngineConfig | None) -> tuple[str, str, str]:
    where = "Jira"
    if settings is not None:
        where = f"Jira project {settings.jira_project}"
        if settings.jira_url is not None:
            where += f" at {str(settings.jira_url).rstrip('/')}"
    return (
        "file defects",
        f"create up to {_n(len(payload['defects']), 'bug')} in {where} "
        "(a bug that is already filed is reused)",
        "no bug is filed; the run continues",
    )


def _commit(payload: Mapping[str, Any], settings: EngineConfig | None) -> tuple[str, str, str]:
    draft = payload["commit"]
    if draft["target"] == "automation_repo":
        where = settings.automation_repo_dir if settings else "the automation repo clone"
    else:
        where = settings.test_repo_dir if settings else "the sandbox test repo"
    return (
        "commit the tests",
        f"commit {_n(len(draft['files']), 'file')} to branch {draft['branch']} in {where}; "
        "nothing is pushed",
        "no commit is made; the run ends",
    )


def _pull_request(payload: Mapping[str, Any]) -> tuple[str, str, str]:
    draft = payload["commit"]
    request = draft["pull_request"]
    return (
        "open the pull request",
        f"push {_n(len(draft['files']), 'file')} to the new branch {draft['branch']} of "
        f"{request['repository']} and open a pull request into {request['base']}; nothing is "
        "merged",
        "nothing is pushed to GitHub; the run ends",
    )


def _failures(payload: Mapping[str, Any]) -> tuple[str, str, str]:
    failed = [f["test_id"] for f in payload["failures"]]
    return (
        "approve the tests although they fail",
        f"accept run {payload['run_number']} as it is ({payload['passed']}/{payload['total']} "
        f"passed; failed: {', '.join(failed)}): the tests go on to the repository steps, if this "
        "run has any (each asked separately); the report and bugs follow",
        "the report and bugs follow; the tests stay out of the repository unless every failure "
        "gets a bug and you approve them then",
    )


def _failing_tests(payload: Mapping[str, Any]) -> tuple[str, str, str]:
    known = ", ".join(f"{f['test_id']} ({f['bug']})" for f in payload["failing_tests"])
    return (
        "approve the failing tests",
        f"accept that {known} fail until the app is fixed; they are marked as expected to fail "
        "(test.fail) and go on to the repository steps, if this run has any "
        "(each asked separately)",
        "the tests stay out of the repository; the bugs stay filed",
    )


def describe_approval(
    payload: Mapping[str, Any], settings: EngineConfig | None = None
) -> ApprovalText:
    """The text of one approval gate. A gate without a description is a bug: it raises."""
    kind = payload["kind"]
    match kind:
        case "approve_change_plan":
            parts = _change_plan(payload)
        case "approve_scripts":
            parts = _scripts(payload, settings)
        case "approve_heal":
            parts = _heal(payload)
        case "review_failures":
            parts = _failures(payload)
        case "approve_failing_tests":
            parts = _failing_tests(payload)
        case "approve_repo_changes":
            parts = _repo_changes(payload, settings)
        case "approve_defects":
            parts = _defects(payload, settings)
        case "approve_commit":
            parts = _commit(payload, settings)
        case "approve_pull_request":
            parts = _pull_request(payload)
        case _:
            raise ValueError(f"no approval text for gate {kind!r}")
    return ApprovalText(kind, *parts)
