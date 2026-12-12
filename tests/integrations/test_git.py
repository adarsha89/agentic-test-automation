import subprocess
from pathlib import Path

import pytest

from agentic_qa.automation_repo.apply import build_changes
from agentic_qa.integrations.git import (
    GitIntegrationError,
    approved_files,
    check_written,
    commit_draft,
    commit_tests,
    commit_written,
    ensure_repo,
    repo_commit_draft,
    story_folder,
    write_approved,
)
from agentic_qa.state import ApprovalDecision, RepoWriteResult, WorkflowState
from agentic_qa.tools.mcp_client import ToolBoundaryError
from agentic_qa.tools.mcp_servers import GIT_TOOLS
from tests.integrations.data import APPROVED, FAILED, GREEN, state
from tests.integrations.fakes import FakeCaller


def test_only_approved_green_runs_get_a_commit() -> None:
    assert commit_draft(state(execution=FAILED)) is None
    assert commit_draft(state(execution=GREEN, script_approval=None)) is None
    rejected = ApprovalDecision(approved=False, reviewer="qa")
    assert commit_draft(state(execution=GREEN, script_approval=rejected)) is None
    draft = commit_draft(state(execution=GREEN))
    assert draft is not None
    assert draft.branch == "agentic-qa/" + "0" * 32
    assert [f.path for f in draft.files] == ["kan-7/sc-1.spec.ts", "kan-7/sc-2.spec.ts"]
    assert "Approved by qa." in draft.message


def test_story_folder_is_a_safe_slug() -> None:
    assert story_folder("KAN-7") == "kan-7"
    assert story_folder("../../etc/passwd") == "etc-passwd"
    assert story_folder("///") == "story"


def test_changed_bytes_are_refused(tmp_path: Path) -> None:
    s = state(execution=GREEN)
    draft = commit_draft(s)
    assert draft is not None
    files = approved_files(s)
    files["kan-7/sc-1.spec.ts"] += "// added after approval\n"
    with pytest.raises(GitIntegrationError, match="changed after approval"):
        write_approved(tmp_path, draft, files)
    assert not (tmp_path / "kan-7").exists()


def test_ensure_repo_makes_a_repo_with_a_base_commit(tmp_path: Path) -> None:
    repo = tmp_path / "test-repo"
    ensure_repo(repo)
    ensure_repo(repo)  # idempotent
    log = subprocess.run(  # noqa: S603 (fixed argv)
        ["git", "-C", str(repo), "log", "--format=%s"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    assert log.stdout.strip() == "test repo created by agentic-qa"


async def test_commit_uses_branch_checkout_add_commit_only(tmp_path: Path) -> None:
    s = state(execution=GREEN)
    draft = commit_draft(s)
    assert draft is not None
    git = FakeCaller(
        GIT_TOOLS,
        git_create_branch=["Created branch"],
        git_checkout=["Switched"],
        git_add=["Files staged"],
        git_commit=["Changes committed with hash abc123"],
    )
    result = await commit_tests(git, tmp_path, draft, approved_files(s))
    assert git.names() == ["git_create_branch", "git_checkout", "git_add", "git_commit"]
    assert git.calls[2][1]["files"] == ["kan-7/sc-1.spec.ts", "kan-7/sc-2.spec.ts"]
    assert (tmp_path / "kan-7" / "sc-1.spec.ts").read_text() == s.scripts[0].code
    assert result.detail == "Changes committed with hash abc123"


async def test_destructive_git_tools_are_refused() -> None:
    git = FakeCaller(GIT_TOOLS)
    for name in ("git_merge", "git_reset", "git_push"):
        with pytest.raises(ToolBoundaryError):
            await git.call(name, {})


# ---- D93: --commit into the automation repo clone -------------------------------------------

REPO_BRANCH = "agentic-qa/kan-7-00000000"
REPO_FILES = {"tests/login.spec.ts": "test('a', () => {});\n", "pages/Login.ts": "export {};\n"}


def _written(root: Path, **kw: object) -> WorkflowState:
    """A run whose approved repo changes apply_repo_changes wrote to `root`."""
    changes = build_changes(
        root,
        commit="a" * 40,
        branch=REPO_BRANCH,
        contents=REPO_FILES,
        actions=dict.fromkeys(REPO_FILES, "create"),
    )
    for path, text in REPO_FILES.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    base: dict[str, object] = {
        "execution": GREEN,
        "repo_changes": changes,
        "repo_changes_approval": APPROVED,
        "repo_write": RepoWriteResult(branch=REPO_BRANCH, files=tuple(sorted(REPO_FILES))),
    }
    return state(**(base | kw))


def test_the_repo_draft_commits_what_was_written_on_its_branch(tmp_path: Path) -> None:
    draft = repo_commit_draft(_written(tmp_path))
    assert draft is not None
    assert (draft.target, draft.branch) == ("automation_repo", REPO_BRANCH)
    assert [f.path for f in draft.files] == ["pages/Login.ts", "tests/login.spec.ts"]
    assert "Approved by qa." in draft.message


def test_no_repo_draft_without_an_approved_write_or_a_green_run(tmp_path: Path) -> None:
    rejected = ApprovalDecision(approved=False, reviewer="qa")
    assert repo_commit_draft(state(execution=GREEN)) is None  # nothing written
    assert repo_commit_draft(_written(tmp_path, repo_write=None)) is None
    assert repo_commit_draft(_written(tmp_path, repo_changes_approval=rejected)) is None
    assert repo_commit_draft(_written(tmp_path, execution=FAILED)) is None
    assert repo_commit_draft(_written(tmp_path, execution=None)) is None


def test_a_written_file_changed_since_approval_is_refused(tmp_path: Path) -> None:
    draft = repo_commit_draft(_written(tmp_path))
    assert draft is not None
    assert check_written(tmp_path, draft) == ["pages/Login.ts", "tests/login.spec.ts"]
    (tmp_path / "pages" / "Login.ts").write_text("export const x = 1;\n", encoding="utf-8")
    with pytest.raises(GitIntegrationError, match="changed after approval"):
        check_written(tmp_path, draft)
    (tmp_path / "pages" / "Login.ts").unlink()
    with pytest.raises(GitIntegrationError, match="not the file that was approved"):
        check_written(tmp_path, draft)


async def test_the_repo_commit_checks_out_adds_and_commits_without_a_new_branch(
    tmp_path: Path,
) -> None:
    draft = repo_commit_draft(_written(tmp_path))
    assert draft is not None
    git = FakeCaller(
        GIT_TOOLS, git_checkout=["Switched"], git_add=["staged"], git_commit=["hash abc"]
    )
    result = await commit_written(git, tmp_path, draft)
    assert git.names() == ["git_checkout", "git_add", "git_commit"]
    assert git.calls[0][1]["branch_name"] == REPO_BRANCH
    assert git.calls[1][1]["files"] == ["pages/Login.ts", "tests/login.spec.ts"]
    assert (result.target, result.branch, result.detail) == (
        "automation_repo", REPO_BRANCH, "hash abc",
    )  # fmt: skip


async def test_changed_bytes_stop_the_repo_commit_before_staging(tmp_path: Path) -> None:
    draft = repo_commit_draft(_written(tmp_path))
    assert draft is not None
    (tmp_path / "tests" / "login.spec.ts").write_text("test.only('a')\n", encoding="utf-8")
    git = FakeCaller(GIT_TOOLS, git_checkout=["Switched"])
    with pytest.raises(GitIntegrationError):
        await commit_written(git, tmp_path, draft)
    assert git.names() == ["git_checkout"]
