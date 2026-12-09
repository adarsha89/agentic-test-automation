import subprocess
from pathlib import Path

import pytest

from agentic_qa.integrations.git import (
    GitIntegrationError,
    approved_files,
    commit_draft,
    commit_tests,
    ensure_repo,
    story_folder,
    write_approved,
)
from agentic_qa.state import ApprovalDecision
from agentic_qa.tools.mcp_client import ToolBoundaryError
from agentic_qa.tools.mcp_servers import GIT_TOOLS
from tests.integrations.data import FAILED, GREEN, state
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
