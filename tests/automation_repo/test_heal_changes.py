"""D91: approved repo heals become a diff against the clone, behind approve_repo_changes."""

import shutil
from collections.abc import Callable

from agentic_qa.agents.repo_write import make_apply_repo_changes_node, make_heal_changes_node
from agentic_qa.automation_repo.suite import repo_run_dir
from agentic_qa.config import Settings
from agentic_qa.state import (
    ApprovalDecision,
    ExecutionResult,
    RepoSuite,
    RepoTest,
    TestOutcome,
    WorkflowState,
)
from tests.automation_repo.conftest import Origin, git

TEST = RepoTest(file="login.spec.ts", title="logs in", test_id="login-logs-in-00000000")


def _state(origin: Origin, healed: tuple[str, ...]) -> WorkflowState:
    suite = RepoSuite(
        repo_url=origin.url,
        repo_commit=origin.commit,
        project="chromium",
        tests=(TEST,),
        manifest={},
        healed=healed,
    )
    run = ExecutionResult(
        run_number=2, outcomes=(TestOutcome(test_id=TEST.test_id, status="passed", duration_ms=1),)
    )
    return WorkflowState(
        run_id="abcdef0123456789", story_id="repo-tests", story="s", repo_suite=suite, execution=run
    )


def test_healed_page_files_become_a_diff_then_a_branch_of_the_clone(
    make_origin: Callable[[str], Origin], sandbox_settings: Settings
) -> None:
    origin = make_origin("with_tests")
    folder = repo_run_dir(sandbox_settings, "abcdef0123456789")
    shutil.copytree(origin.path, folder, ignore=shutil.ignore_patterns(".git"))
    page = folder / "pages" / "login.page.ts"
    page.write_text(page.read_text().replace("'Login'", "'Sign in'"))

    state = _state(origin, ("pages/login.page.ts",))
    update = make_heal_changes_node(sandbox_settings, origin.path)(state)
    changes = update["repo_changes"]
    assert changes.branch == "agentic-qa/repo-tests-abcdef01"
    assert [f.path for f in changes.files] == ["pages/login.page.ts"]
    assert "-" in changes.diff and "+" in changes.diff and "'Sign in'" in changes.diff
    assert changes.notes == "Locator heals approved in run abcdef01 (run 2: 1/1 passed)."

    approved = state.model_copy(
        update={
            "repo_changes": changes,
            "repo_changes_approval": ApprovalDecision(approved=True, reviewer="qa"),
        }
    )
    out = make_apply_repo_changes_node(origin.path)(approved)
    assert out["repo_write"].files == ("pages/login.page.ts",)
    assert git(origin.path, "branch", "--show-current") == changes.branch
    assert git(origin.path, "rev-parse", "HEAD") == origin.commit  # nothing committed
    assert "'Sign in'" in (origin.path / "pages" / "login.page.ts").read_text()


def test_no_heal_no_changes(
    make_origin: Callable[[str], Origin], sandbox_settings: Settings
) -> None:
    origin = make_origin("with_tests")
    assert make_heal_changes_node(sandbox_settings, origin.path)(_state(origin, ())) == {}
