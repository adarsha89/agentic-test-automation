"""Step 11 nodes: code only, no model. Each write runs only after its own human approval.

    execution (failed) -> seed_facts -> failure_analysis        (11c, read-only DB server)
    evaluation -> draft_defects -> [approve_defects] -> file_defects       (11a, Jira writer)
               -> draft_commit  -> [approve_commit]  -> commit_tests          (11b, Git)

11b commits into the automation repo clone when the run wrote approved changes there (D93),
else into sandbox/test-repo (D62).

The `open_*` parameters start one MCP server for the node's work and stop it after; tests
inject fakes. The Jira WRITER is opened only inside file_defects, after approval (D61).
"""

import asyncio
import subprocess
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from pathlib import Path

from agentic_qa.engine.config import PROJECT_ROOT, EngineConfig
from agentic_qa.graph import AsyncNode, Node, Update
from agentic_qa.integrations import db, git, jira
from agentic_qa.state import CommitTarget, DefectDraft, FiledDefect, NodeEvent, WorkflowState
from agentic_qa.tools.mcp_client import ToolCaller, ToolCallError

Opener = Callable[[], AbstractAsyncContextManager[ToolCaller]]
# a failed write is reported in the run (event + report); it doesn't undo the tests' result
WRITE_ERRORS = (
    ToolCallError,
    jira.JiraError,
    git.GitIntegrationError,
    OSError,
    subprocess.SubprocessError,
)


class IntegrationError(RuntimeError):
    """A write node ran without approval: the wiring is broken."""


def _approved(decision: object) -> bool:
    return getattr(decision, "approved", False) is True


# ---- 11c: DB facts ------------------------------------------------------------------------


def make_seed_facts_node(open_db: Opener, users: Mapping[str, str]) -> AsyncNode:
    """users: credentials.<name> in a spec -> the user name (EngineConfig.usernames)."""

    async def seed_facts(state: WorkflowState) -> Update:
        failed = [o.test_id for o in state.execution.failed] if state.execution else []
        names = db.usernames_in(state.scripts, failed, users)
        if not names:
            return {"events": [NodeEvent(node="seed_facts", detail="users=0")]}
        async with open_db() as caller:
            facts = await db.seed_facts(caller, names)
        missing = [f.username for f in facts if not f.exists]
        detail = f"users={len(facts)} missing={','.join(missing) or '-'}"
        return {"seed_facts": facts, "events": [NodeEvent(node="seed_facts", detail=detail)]}

    return seed_facts


# ---- 11a: Jira defects --------------------------------------------------------------------


def make_draft_defects_node(settings: EngineConfig) -> Node:
    def draft_defects(state: WorkflowState) -> Update:
        # a scenario whose bug was filed at "Review the tests" is not filed twice
        early = {i for f in state.filed_defects for i in f.test_ids}
        drafts = jira.defect_drafts(
            [d for d in state.diagnoses if d.test_id not in early],
            state.execution,
            state.plan,
            story_id=state.story_key or state.story_id,
            run_id=state.run_id,
            secrets=settings.secret_values(),
            roots=[PROJECT_ROOT, PROJECT_ROOT.home()],
            mismatches=state.expectation_mismatches,  # one bug per cause
        )
        return {
            "defect_drafts": drafts,
            "events": [NodeEvent(node="draft_defects", detail=f"drafts={len(drafts)}")],
        }

    return draft_defects


def make_file_defects_node(settings: EngineConfig, open_writer: Opener) -> AsyncNode:
    async def file_defects(state: WorkflowState) -> Update:
        if not _approved(state.defect_approval):
            raise IntegrationError("file_defects ran without an approval")
        filed: list[FiledDefect] = []
        error = ""
        try:
            async with open_writer() as writer:  # the writer exists only from here on
                for draft in state.defect_drafts:
                    done = await jira.file_defect(writer, draft, settings.jira_project)
                    filed.append(done.model_copy(update={"test_ids": _scenarios(draft)}))
        except WRITE_ERRORS as exc:
            error = f" error={str(exc)[:200]}"
        keys = ",".join(f"{f.key}{'' if f.created else '(existing)'}" for f in filed)
        return {
            # after those filed at "Review the tests"
            "filed_defects": (*state.filed_defects, *filed),
            "events": [NodeEvent(node="file_defects", detail=f"filed={keys or '-'}{error}")],
        }

    return file_defects


def _scenarios(draft: DefectDraft) -> tuple[str, ...]:
    return draft.scenario_ids or (draft.test_id,)


def make_file_mismatch_bugs_node(settings: EngineConfig, open_writer: Opener) -> AsyncNode:
    """2026-12-18: the bugs approved at "Review the tests" (graph.approve_scripts drafted
    them from the reviewer's text). The same writer as file_defects; "Review the tests" is
    asked again after, with the keys."""

    async def file_mismatch_bugs(state: WorkflowState) -> Update:
        filed: list[FiledDefect] = []
        error = ""
        secrets = settings.secret_values()
        roots = [PROJECT_ROOT, PROJECT_ROOT.home()]
        try:
            async with open_writer() as writer:
                for draft in state.mismatch_bugs:
                    clean = draft.model_copy(
                        update={
                            "summary": jira.redact(draft.summary, secrets, roots)[:120],
                            "description": jira.redact(draft.description, secrets, roots)[:4000],
                        }
                    )
                    done = await jira.file_defect(writer, clean, settings.jira_project)
                    filed.append(done.model_copy(update={"test_ids": _scenarios(draft)}))
        except WRITE_ERRORS as exc:
            error = f" error={str(exc)[:200]}"
        keys = ",".join(f"{f.key}{'' if f.created else '(existing)'}" for f in filed)
        return {
            "filed_defects": (*state.filed_defects, *filed),
            "mismatch_bugs": (),
            "events": [NodeEvent(node="file_mismatch_bugs", detail=f"filed={keys or '-'}{error}")],
        }

    return file_mismatch_bugs


# ---- 11b: Git commit ----------------------------------------------------------------------


def make_draft_commit_node(target: CommitTarget) -> Node:
    """D93: target is fixed at wiring time. automation_repo when the run has an automation
    repo clone (--automation-repo / --repo-tests), else the sandbox test repo (D62)."""

    def draft_commit(state: WorkflowState) -> Update:
        if target == "automation_repo":
            draft = git.repo_commit_draft(state)
            why = "nothing approved was written to the automation repo, or not green"
        else:
            draft = git.commit_draft(state)
            why = "not approved or not green"
        detail = f"target={target} files={len(draft.files)}" if draft else f"skipped ({why})"
        return {"commit_draft": draft, "events": [NodeEvent(node="draft_commit", detail=detail)]}

    return draft_commit


draft_commit = make_draft_commit_node("test_repo")


def make_commit_tests_node(
    settings: EngineConfig, open_git: Opener, clone: Path | None = None
) -> AsyncNode:
    """clone: the automation repo; open_git must start mcp-server-git on the same repo the
    drafts target (cli.integration_nodes)."""

    async def commit_tests(state: WorkflowState) -> Update:
        draft = state.commit_draft
        if draft is None or not _approved(state.commit_approval):
            raise IntegrationError("commit_tests ran without an approved commit")
        if draft.target == "automation_repo" and clone is None:
            raise IntegrationError("an automation repo commit without an automation repo")
        try:
            if draft.target == "automation_repo" and clone is not None:
                async with open_git() as caller:
                    result = await git.commit_written(caller, clone, draft)
            else:
                # before the server starts: --repository must exist
                await asyncio.to_thread(git.ensure_repo, settings.test_repo_dir)
                async with open_git() as caller:
                    result = await git.commit_tests(
                        caller, settings.test_repo_dir, draft, git.approved_files(state)
                    )
        except WRITE_ERRORS as exc:
            return {"events": [NodeEvent(node="commit_tests", detail=f"error={str(exc)[:200]}")]}
        detail = f"target={result.target} branch={result.branch} files={len(result.files)}"
        return {"commit": result, "events": [NodeEvent(node="commit_tests", detail=detail)]}

    return commit_tests
