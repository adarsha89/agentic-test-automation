"""Step 9: the run's own branch and its pull request on GitHub.

With repository changes (repo_write), the pull request is opened as a DRAFT before their
review, so the reviewer can read them on GitHub (open_pull_request); "Approve changes" marks it
ready for review, "Reject" closes it (settle_pull_request). The later commit gate is then
skipped: the pull request exists. Without a draft (it could not be opened), the old way stays:
commit the approved files, push, open the pull request, one approval for all three (gate
`approve_pull_request`). Everything can be repeated safely after a crash."""

import hashlib
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

from agentic_qa.automation_repo.checkout import git_env
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import Node, Update
from agentic_qa.integrations.git import (
    GitIntegrationError,
    check_written,
    known_bugs_text,
    repo_commit_draft,
)
from agentic_qa.state import (
    CommitDraft,
    CommitResult,
    NodeEvent,
    OpenedPullRequest,
    PullRequestDraft,
    RepoChanges,
    WorkflowState,
)
from agentic_qa_server.connections.github import GitHub, GitHubError
from agentic_qa_server.schemas import Repository

_BRANCH = re.compile(r"^agentic-qa/[a-z0-9-]{1,50}$")


def _git(
    clone: Path,
    *args: str,
    token: str | None = None,
    env: Mapping[str, str] | None = None,
    stdin: str | None = None,
) -> str:
    identity = [
        "-c",
        "user.name=agentic-qa",
        "-c",
        "user.email=agentic-qa@users.noreply.github.com",
    ]
    done = subprocess.run(  # noqa: S603 (fixed program; arguments are checked by the callers)
        ["git", "-C", str(clone), *identity, *args],  # noqa: S607
        env={**git_env(token), **(env or {})},
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if done.returncode != 0:
        raise GitIntegrationError(f"git {args[0]} failed: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


def commit_approved(clone: Path, draft: CommitDraft) -> None:
    """Exactly the approved files on the run's own branch. Already committed: nothing to do."""
    if not _BRANCH.fullmatch(draft.branch):
        raise GitIntegrationError("unexpected branch name")
    if _git(clone, "branch", "--show-current") != draft.branch:
        raise GitIntegrationError("the copy of the repository is on another branch")
    paths = check_written(clone, draft)
    _git(clone, "add", "--", *paths)
    staged = set(_git(clone, "diff", "--cached", "--name-only").splitlines())
    if extra := staged - set(paths):
        raise GitIntegrationError(f"files that were not approved: {', '.join(sorted(extra))[:200]}")
    if staged:
        _git(clone, "commit", "--no-verify", "-m", draft.message)
    check_written(clone, draft)


def commit_changes(clone: Path, changes: RepoChanges, message: str) -> str:
    """One commit of exactly the reviewed files on top of the pinned commit, made with
    git's plumbing in a private index: the clone's working tree, index and branches stay as
    they are (apply_repo_changes writes them after the approval). Same changes, same commit:
    the dates are the base commit's, so a retried push is a no-op, never a conflict."""
    base = changes.repo_commit
    when = _git(clone, "show", "-s", "--format=%cI", base)
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            "GIT_INDEX_FILE": os.path.join(tmp, "index"),
            "GIT_AUTHOR_DATE": when,
            "GIT_COMMITTER_DATE": when,
        }
        _git(clone, "read-tree", base, env=env)
        for f in changes.files:
            if hashlib.sha256(f.content.encode("utf-8")).hexdigest() != f.sha256:
                raise GitIntegrationError(f"{f.path} changed after it was drafted")
            blob = _git(clone, "hash-object", "-w", "--stdin", env=env, stdin=f.content)
            _git(clone, "update-index", "--add", "--cacheinfo", f"100644,{blob},{f.path}", env=env)
        tree = _git(clone, "write-tree", env=env)
        return _git(clone, "commit-tree", tree, "-p", base, "-m", message, env=env)


def make_publish(
    repository: Repository, github: GitHub, push_url: str | None = None
) -> Callable[[EngineConfig, Path], dict[str, Node]]:
    """push_url: tests push to a local bare repository."""
    base = repository.branch

    def publish(config: EngineConfig, clone: Path) -> dict[str, Node]:
        def token() -> str:
            found = github.token_for(repository)  # an App's token is fresh: lasts an hour
            if found is None:
                raise GitHubError("the GitHub App is not installed on this repository")
            return found

        def open_pull_request(state: WorkflowState) -> Update:
            changes = state.repo_changes
            if changes is None:
                return {}
            if state.pull_request is not None and state.pull_request.branch == changes.branch:
                return {}  # opened before a retry
            if not _BRANCH.fullmatch(changes.branch) or changes.branch == base:
                raise GitIntegrationError("unexpected branch name")
            listed = "\n".join(f"- `{f.path}` (+{f.added} -{f.removed})" for f in changes.files)
            known = known_bugs_text(state)
            body = (
                f"Tests for {state.story_id}, written by Agentic QA (run {state.run_id[:8]}).\n\n"
                f"{changes.notes}\n\n" + (f"{known}\n\n" if known else "") + f"Files:\n{listed}\n\n"
                "Opened as a draft for review in Agentic QA: it is marked ready for review when "
                "the changes are approved there, and closed if they are rejected."
            )[:10_000]
            message = f"agentic-qa: {state.story_id} tests ({len(changes.files)} files)"[:500]
            try:
                sha = commit_changes(clone, changes, message)
                secret = token()
                # no --force: a branch that someone else changed is never overwritten
                target = f"{sha}:refs/heads/{changes.branch}"
                _git(clone, "push", "--no-verify", push_url or repository.url, target, token=secret)
                opened = github.open_draft(
                    secret,
                    repository.full_name,
                    head=changes.branch,
                    base=base,
                    title=f"Tests for {state.story_id}"[:200],
                    body=body,
                )
            except (GitHubError, GitIntegrationError, OSError) as exc:
                # the review still happens; the pull request is then opened after it, as before
                detail = f"error={str(exc)[:300]}"
                return {"events": [NodeEvent(node="open_pull_request", detail=detail)]}
            pr = OpenedPullRequest(branch=changes.branch, commit=sha, **opened)
            detail = f"{pr.url} draft={str(pr.draft).lower()}"
            return {
                "pull_request": pr,
                "events": [NodeEvent(node="open_pull_request", detail=detail)],
            }

        def settle_pull_request(state: WorkflowState) -> Update:
            pr, decision = state.pull_request, state.repo_changes_approval
            if pr is None or pr.state != "draft" or decision is None:
                return {}
            try:
                if decision.approved:
                    github.mark_ready(token(), repository.full_name, pr.number)
                else:
                    github.close_pull_request(token(), repository.full_name, pr.number)
            except GitHubError as exc:
                detail = f"error={str(exc)[:300]} (#{pr.number} is still a draft)"
                return {"events": [NodeEvent(node="settle_pull_request", detail=detail)]}
            if not decision.approved:
                closed = pr.model_copy(update={"state": "closed"})
                event = NodeEvent(node="settle_pull_request", detail=f"closed {pr.url}")
                return {"pull_request": closed, "events": [event]}
            changes = state.repo_changes
            result = CommitResult(
                target="automation_repo",
                branch=pr.branch,
                files=tuple(f.path for f in changes.files) if changes else (),
                detail="pull request ready for review",
                url=pr.url,
            )
            return {
                "pull_request": pr.model_copy(update={"state": "ready"}),
                "commit": result,
                "events": [NodeEvent(node="settle_pull_request", detail=f"ready {pr.url}")],
            }

        def draft_commit(state: WorkflowState) -> Update:
            if state.pull_request is not None:  # opened at the review: nothing left to push
                detail = (
                    f"skipped (pull request {state.pull_request.state}: {state.pull_request.url})"
                )
                return {
                    "commit_draft": None,
                    "events": [NodeEvent(node="draft_commit", detail=detail)],
                }
            draft = repo_commit_draft(state)
            check = state.repo_check
            if draft is not None and (check is None or not check.ran):
                draft = None  # server mode: only tests that ran in the repo may leave
            if draft is None:
                failed = check is not None and check.failed
                why = "the tests fail in the repository" if failed else "nothing approved and green"
                return {
                    "commit_draft": None,
                    "events": [NodeEvent(node="draft_commit", detail=f"skipped ({why})")],
                }
            listed = "\n".join(f"- `{f.path}`" for f in draft.files)
            pull_request = PullRequestDraft(
                repository=repository.full_name,
                base=base,
                title=f"Tests for {state.story_id}"[:200],
                body=f"{draft.message}\n\nFiles:\n{listed}"[:10_000],
            )
            draft = draft.model_copy(update={"pull_request": pull_request})
            return {
                "commit_draft": draft,
                "events": [NodeEvent(node="draft_commit", detail=f"files={len(draft.files)}")],
            }

        def commit_tests(state: WorkflowState) -> Update:
            draft, approval = state.commit_draft, state.commit_approval
            if draft is None or draft.pull_request is None or not (approval and approval.approved):
                raise GitIntegrationError("a pull request without an approval")
            if draft.branch == base:
                raise GitIntegrationError("never push to the base branch")
            try:
                commit_approved(clone, draft)
                secret = token()
                # no --force: a branch that someone else changed is never overwritten
                target = f"HEAD:refs/heads/{draft.branch}"
                _git(clone, "push", "--no-verify", push_url or repository.url, target, token=secret)
                pr = draft.pull_request
                url = github.pull_request(
                    secret,
                    repository.full_name,
                    head=draft.branch,
                    base=base,
                    title=pr.title,
                    body=pr.body,
                )
            except (GitHubError, GitIntegrationError, OSError) as exc:
                detail = f"error={str(exc)[:300]}"
                return {"events": [NodeEvent(node="commit_tests", detail=detail)]}
            result = CommitResult(
                target="automation_repo",
                branch=draft.branch,
                files=tuple(f.path for f in draft.files),
                detail="pull request opened",
                url=url,
            )
            return {"commit": result, "events": [NodeEvent(node="commit_tests", detail=url)]}

        return {
            "open_pull_request": open_pull_request,
            "settle_pull_request": settle_pull_request,
            "draft_commit": draft_commit,
            "commit_tests": commit_tests,
        }

    return publish
