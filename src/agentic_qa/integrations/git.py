"""Git (Step 11b, D62): commit the approved, green tests to a DEDICATED local test repo.

- the repo is `sandbox/test-repo/` (Settings.test_repo_dir must be inside sandbox/), never
  the repo that holds this agent's code and prompts
- `ensure_repo` (code, fixed argv, no network) creates it once: `git init`, a local identity,
  an empty first commit so branches have a base
- everything after that goes through mcp-server-git (`--repository` confines it to that
  repo), limited by GIT_TOOLS: branch, checkout, add, commit. No merge, no reset, and the
  server has no push: publishing stays a human's job
- `commit_draft` is pure; `commit_tests` re-checks every file's sha256 against the approved
  draft before writing it (as Step 7's verify_approved does)
"""

import asyncio
import hashlib
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

from agentic_qa.automation.pages import pages_json
from agentic_qa.state import CommitDraft, CommitFile, CommitResult, WorkflowState
from agentic_qa.tools.mcp_client import ToolCaller

BASE_BRANCH = "main"
_SLUG = re.compile(r"[^a-z0-9-]+")


class GitIntegrationError(RuntimeError):
    pass


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def story_folder(story_id: str) -> str:
    return _SLUG.sub("-", story_id.lower()).strip("-")[:40] or "story"


def approved_files(state: WorkflowState) -> dict[str, str]:
    """repo path -> content: the approved specs, page objects and pages.json of this run.
    fixtures.ts is not committed: it is rendered per checkout (it points at e2e/fixtures)."""
    folder = story_folder(state.story_id)
    files = {f"{folder}/{s.path}": s.code for s in state.scripts}
    files |= {f"{folder}/{p.path}": p.code for p in state.pages}
    if state.pages:
        files[f"{folder}/pages.json"] = pages_json([p.model for p in state.pages])
    return files


def should_commit(state: WorkflowState) -> bool:
    """Only approved scripts whose LAST run was fully green."""
    approved = state.script_approval is not None and state.script_approval.approved
    run = state.execution
    return approved and run is not None and bool(run.outcomes) and not run.failed


def commit_draft(state: WorkflowState) -> CommitDraft | None:
    run = state.execution
    if run is None or not should_commit(state):
        return None
    files = approved_files(state)
    message = (
        f"agentic-qa: {state.story_id} tests ({len(state.scripts)} specs)\n\n"
        f"Run {state.run_id}: {len(run.outcomes)} passed in run {run.run_number}.\n"
        f"Approved by {state.script_approval.reviewer if state.script_approval else '?'}."
    )
    return CommitDraft(
        branch=f"agentic-qa/{state.run_id}",
        message=message,
        files=tuple(CommitFile(path=p, sha256=_sha(c)) for p, c in sorted(files.items())),
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 (fixed argv, no shell, local repo only)
        ["git", "-C", str(repo), *args],  # noqa: S607 (git from PATH)
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def ensure_repo(repo: Path) -> None:
    if (repo / ".git").is_dir():
        return
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", BASE_BRANCH)
    _git(repo, "config", "user.name", "agentic-qa")
    _git(repo, "config", "user.email", "agentic-qa@localhost")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "test repo created by agentic-qa")


def write_approved(repo: Path, draft: CommitDraft, files: Mapping[str, str]) -> list[str]:
    root = repo.resolve()
    written: list[str] = []
    for f in draft.files:
        content = files.get(f.path)
        if content is None or _sha(content) != f.sha256:
            raise GitIntegrationError(f"{f.path} changed after approval")
        target = (repo / f.path).resolve()
        if not target.is_relative_to(root):
            raise GitIntegrationError(f"{f.path} is outside the test repo")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(f.path)
    return written


async def commit_tests(
    git: ToolCaller, repo: Path, draft: CommitDraft, files: Mapping[str, str]
) -> CommitResult:
    """The repo must exist before the server starts (`--repository`): call ensure_repo first."""
    repo_path = await asyncio.to_thread(lambda: str(repo.resolve()))
    await git.call(
        "git_create_branch",
        {"repo_path": repo_path, "branch_name": draft.branch, "base_branch": BASE_BRANCH},
    )
    await git.call("git_checkout", {"repo_path": repo_path, "branch_name": draft.branch})
    written = await asyncio.to_thread(write_approved, repo, draft, files)
    await git.call("git_add", {"repo_path": repo_path, "files": written})
    answer = await git.call("git_commit", {"repo_path": repo_path, "message": draft.message})
    return CommitResult(branch=draft.branch, files=tuple(written), detail=answer[:500])
