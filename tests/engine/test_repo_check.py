"""The written repo tests run before the commit; a failing one blocks it."""

from pathlib import Path
from typing import Any

import pytest

from agentic_qa.agents.repo_write import make_check_repo_changes_node
from agentic_qa.automation_repo.apply import apply_changes, build_changes
from agentic_qa.automation_repo.checkout import CheckoutError, git_env, resolve_branch
from agentic_qa.config import Settings
from agentic_qa.execution.runner import RunOutput
from agentic_qa.integrations.git import repo_commit_draft
from agentic_qa.state import (
    ApprovalDecision,
    ExecutionResult,
    RepoCheck,
    TestOutcome,
    WorkflowState,
)

SPEC = "tests/login.spec.ts"
YES = ApprovalDecision(approved=True, reviewer="qa")
GREEN = ExecutionResult(outcomes=(TestOutcome(test_id="SC-1", status="passed", duration_ms=1),))


def written(root: Path, commit: str) -> WorkflowState:
    text = (root / SPEC).read_text() + "// changed\n"
    changes = build_changes(
        root,
        commit=commit,
        branch="agentic-qa/kan-1-aaaaaaaa",
        contents={SPEC: text},
        actions={SPEC: "extend"},
    )
    return WorkflowState(
        run_id="a" * 32,
        story_id="KAN-1",
        story="s",
        script_approval=YES,
        execution=GREEN,
        repo_changes=changes,
        repo_changes_approval=YES,
        repo_write=apply_changes(root, changes),
    )


def listing(_folder: Path, _config: Any) -> dict[str, Any]:
    spec = {"title": "logs in", "tests": [{"projectName": "chromium"}], "tags": []}
    return {"suites": [{"title": "login.spec.ts", "file": "login.spec.ts", "specs": [spec]}]}


def runner(status: str) -> Any:
    def run(folder: Path, _config: Any, suite: Any) -> RunOutput:
        assert "// changed" in (folder / SPEC).read_text()  # the new branch's files
        outcome = {"status": status, "duration": 5, "errors": [{"message": "boom"}]}
        test = {"projectName": "chromium", "results": [outcome]}
        spec = {"title": "logs in", "file": "login.spec.ts", "tests": [test]}
        report = {"suites": [{"title": "login.spec.ts", "file": "login.spec.ts", "specs": [spec]}]}
        return RunOutput(1, report, "", 5)

    return run


@pytest.mark.parametrize(("status", "commits"), [("passed", True), ("failed", False)])
def test_only_passing_repo_tests_are_committed(
    status: str, commits: bool, repo_copy: tuple[Path, str], sandbox_settings: Settings
) -> None:
    root, commit = repo_copy
    state = written(root, commit)
    node = make_check_repo_changes_node(
        sandbox_settings, root, runner(status), listing, linked=False
    )
    update = node(state)
    check = update["repo_check"]
    assert check.ran and check.failed is not commits
    draft = repo_commit_draft(state.model_copy(update={"repo_check": check}))
    assert (draft is not None) is commits


def test_a_runner_that_breaks_counts_as_a_failure(
    repo_copy: tuple[Path, str], sandbox_settings: Settings
) -> None:
    root, commit = repo_copy

    def broken(*_: Any) -> Any:
        raise RuntimeError("npm ci failed")

    node = make_check_repo_changes_node(sandbox_settings, root, broken, listing, linked=False)
    check = node(written(root, commit))["repo_check"]
    assert check.failed and "npm ci failed" in check.detail


def test_without_node_modules_the_person_is_told(
    repo_copy: tuple[Path, str], sandbox_settings: Settings
) -> None:
    root, commit = repo_copy
    state = written(root, commit)
    node = make_check_repo_changes_node(sandbox_settings, root, runner("passed"), listing)
    check = node(state)["repo_check"]
    assert not check.ran and not check.failed and "npm ci" in check.detail
    assert repo_commit_draft(state.model_copy(update={"repo_check": check})) is not None


def test_a_check_with_no_result_is_a_failure() -> None:
    assert RepoCheck(ran=True).failed


def test_a_token_is_never_in_a_url_or_an_argument() -> None:
    env = git_env("ghs_secret")
    assert "ghs_secret" not in " ".join(env.values())  # base64, in a header setting
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert any("extraheader" in v for v in env.values())
    assert not any("extraheader" in v for v in git_env(None).values())


def test_a_branch_becomes_a_commit(repo_copy: tuple[Path, str]) -> None:
    root, commit = repo_copy
    assert resolve_branch(str(root), "main") == commit
    for bad in ("--upload-pack=x", "a..b", "nope", "a b"):
        with pytest.raises(CheckoutError):
            resolve_branch(str(root), bad)
