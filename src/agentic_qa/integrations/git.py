"""Git (Step 11b, D62, D93): commit the approved, green tests. Two targets, one per run:

- automation_repo (D93): when this run wrote approved changes to the automation repo clone
  (--automation-repo / --repo-tests, apply_repo_changes), the commit is made THERE, on the
  local branch they were written to. `repo_commit_draft` / `commit_written`
- test_repo (D62): otherwise, a DEDICATED local test repo, `sandbox/test-repo/`
  (Settings.test_repo_dir must be inside sandbox/). `commit_draft` / `commit_tests`
- never the repo that holds this agent's code and prompts
- `ensure_repo` (code, fixed argv, no network) creates it once: `git init`, a local identity,
  an empty first commit so branches have a base
- everything after that goes through mcp-server-git (`--repository` confines it to the
  target repo), limited by GIT_TOOLS: branch, checkout, add, commit. No merge, no reset, and the
  server has no push: publishing stays a human's job
- the drafts are pure; `commit_tests` re-checks every file's sha256 against the approved
  draft before writing it, `commit_written` before staging it (as Step 7's verify_approved)
"""

import asyncio
import hashlib
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

from agentic_qa.automation.pages import pages_json
from agentic_qa.state import CommitDraft, CommitFile, CommitResult, ExecutionResult, WorkflowState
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


def _passed(run: ExecutionResult) -> str:
    failed = len(run.failed)
    return (
        f"{len(run.outcomes) - failed} of {len(run.outcomes)}" if failed else str(len(run.outcomes))
    )


def _green(run: ExecutionResult | None) -> bool:
    return run is not None and bool(run.outcomes) and not run.failed


def known_bug_failures(state: WorkflowState) -> dict[str, str]:
    """Failed scenario -> Jira key, when EVERY failure of the last run is a scenario whose
    bug was filed at "Review the tests" (2026-12-18) AND was diagnosed as that product bug:
    the tests fail only because of known bugs, as the story says they should. {} for a green
    run, or any other failure (a broken locator in such a scenario too)."""
    run = state.execution
    if run is None or not run.outcomes or not run.failed:
        return {}
    keys = {i: f.key for f in state.filed_defects for i in f.test_ids}
    bugs = {d.test_id for d in state.diagnoses if d.category == "product_bug"}
    if not all(o.test_id in keys and o.test_id in bugs for o in run.failed):
        return {}
    return {o.test_id: keys[o.test_id] for o in run.failed}


def _accepted(state: WorkflowState) -> bool:
    """The last run may go to the repository: green, or red only because of known bugs."""
    return _green(state.execution) or bool(known_bug_failures(state))


def known_bugs_text(state: WorkflowState) -> str:
    """For a commit message or pull request: the tests that fail because of known bugs."""
    known = known_bug_failures(state)
    if not known:
        return ""
    listed = ", ".join(f"{i} ({k})" for i, k in sorted(known.items()))
    return f"Known bugs: {listed} fail until the app is fixed, as the story expects."


def should_commit(state: WorkflowState) -> bool:
    """Only approved scripts whose LAST run was fully green, or failed only because of bugs
    filed at "Review the tests"."""
    approved = state.script_approval is not None and state.script_approval.approved
    return approved and _accepted(state)


def commit_draft(state: WorkflowState) -> CommitDraft | None:
    run = state.execution
    if run is None or not should_commit(state):
        return None
    files = approved_files(state)
    message = (
        f"agentic-qa: {state.story_id} tests ({len(state.scripts)} specs)\n\n"
        f"Run {state.run_id}: {_passed(run)} passed in run {run.run_number}.\n"
        f"Approved by {state.script_approval.reviewer if state.script_approval else '?'}."
        + (f"\n{text}" if (text := known_bugs_text(state)) else "")
    )
    return CommitDraft(
        branch=f"agentic-qa/{state.run_id}",
        message=message,
        files=tuple(CommitFile(path=p, sha256=_sha(c)) for p, c in sorted(files.items())),
    )


def repo_commit_draft(state: WorkflowState) -> CommitDraft | None:
    """D93: the files apply_repo_changes wrote to the clone (approved, last run green), on
    the branch they were written to. Nothing written (rejected, failed, off): no commit."""
    written, changes, run = state.repo_write, state.repo_changes, state.execution
    approval = state.repo_changes_approval
    if written is None or changes is None or approval is None or not approval.approved:
        return None
    if run is None or not _accepted(state):
        return None
    if state.repo_check is not None and state.repo_check.failed:
        return None  # the repo-style tests fail: never commit or push them
    files = tuple(
        CommitFile(path=f.path, sha256=f.sha256)
        for f in sorted(changes.files, key=lambda f: f.path)
        if f.path in written.files
    )
    if not files:
        return None
    message = (
        f"agentic-qa: {state.story_id} tests ({len(files)} files)\n\n"
        f"Run {state.run_id}: {_passed(run)} passed in run {run.run_number}.\n"
        f"Approved by {approval.reviewer}."
        + (f"\n{text}" if (text := known_bugs_text(state)) else "")
    )
    return CommitDraft(
        target="automation_repo", branch=written.branch, message=message, files=files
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


def check_written(repo: Path, draft: CommitDraft) -> list[str]:
    """D93: every file on disk is byte for byte the approved one, inside the repo."""
    root = repo.resolve()
    for f in draft.files:
        target = repo / f.path
        if not target.resolve().is_relative_to(root):
            raise GitIntegrationError(f"{f.path} is outside the automation repo")
        if target.is_symlink() or not target.is_file():
            raise GitIntegrationError(f"{f.path} is not the file that was approved")
        if _sha(target.read_text(encoding="utf-8")) != f.sha256:
            raise GitIntegrationError(f"{f.path} changed after approval")
    return [f.path for f in draft.files]


async def commit_written(git: ToolCaller, repo: Path, draft: CommitDraft) -> CommitResult:
    """D93: the approved files are already on the branch's working tree (apply_repo_changes).
    Checkout that branch (it exists), re-check the bytes, add, commit. No new branch."""
    repo_path = await asyncio.to_thread(lambda: str(repo.resolve()))
    await git.call("git_checkout", {"repo_path": repo_path, "branch_name": draft.branch})
    paths = await asyncio.to_thread(check_written, repo, draft)
    await git.call("git_add", {"repo_path": repo_path, "files": paths})
    answer = await git.call("git_commit", {"repo_path": repo_path, "message": draft.message})
    return CommitResult(
        target="automation_repo", branch=draft.branch, files=tuple(paths), detail=answer[:500]
    )
