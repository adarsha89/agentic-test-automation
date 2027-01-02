"""Step 11 permission boundaries through the real graph: a rejected write starts nothing,
an approved one runs once, and no write node runs without its approval."""

import dataclasses
import hashlib
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agentic_qa.agents.integrations import (
    IntegrationError,
    draft_commit,
    make_commit_tests_node,
    make_draft_commit_node,
    make_draft_defects_node,
    make_file_defects_node,
    make_seed_facts_node,
)
from agentic_qa.agents.stubs import Status, stub_nodes
from agentic_qa.config import SANDBOX_ROOT, Settings
from agentic_qa.graph import (
    after_commit_approval,
    after_defect_approval,
    after_draft_commit,
    after_draft_defects,
    build_graph,
    make_checkpointer,
)
from agentic_qa.state import CommitDraft, CommitFile, FailureCategory, WorkflowState
from agentic_qa.tools.mcp_client import ToolCallError
from agentic_qa.tools.mcp_servers import DB_TOOLS, GIT_TOOLS, JIRA_WRITE_TOOLS
from tests.integrations.data import APPROVED, FAILED, GREEN, SCRIPTS, state
from tests.integrations.fakes import FakeCaller, FakeOpener

APPROVE = {"approved": True, "reviewer": "qa"}
REJECT = {"approved": False, "reviewer": "qa"}


@pytest.fixture
def settings() -> Iterator[Settings]:
    root = SANDBOX_ROOT / "pytest" / uuid.uuid4().hex[:12]
    try:
        yield Settings(test_repo_dir=root / "test-repo")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _writer() -> FakeOpener:
    return FakeOpener(
        FakeCaller(
            JIRA_WRITE_TOOLS,
            jira_search=[{"issues": []}],
            jira_create_issue=[{"issue": {"key": "KAN-41"}}],
            jira_create_issue_link=[{}],
        )
    )


def _git() -> FakeOpener:
    return FakeOpener(
        FakeCaller(
            GIT_TOOLS,
            git_create_branch=["ok"],
            git_checkout=["ok"],
            git_add=["ok"],
            git_commit=["Changes committed"],
        )
    )


async def _run(
    settings: Settings,
    statuses: list[Status],
    category: FailureCategory,
    answers: list[dict[str, Any]],
    *,
    writer: FakeOpener | None = None,
    git: FakeOpener | None = None,
    failing_approved: bool = False,
) -> tuple[WorkflowState, list[str]]:
    nodes = stub_nodes(statuses=statuses, category=category)
    extra: dict[str, Any] = {}
    if writer is not None:
        extra |= {
            "draft_defects": make_draft_defects_node(settings),
            "file_defects": make_file_defects_node(settings, writer),
        }
    if git is not None:
        extra |= {
            "draft_commit": draft_commit,
            "commit_tests": make_commit_tests_node(settings, git),
        }
    graph = build_graph(
        dataclasses.replace(nodes, **extra),
        checkpointer=make_checkpointer(),
        max_heal_rounds=0,
        max_clarification_rounds=0,
    )
    run_id = uuid.uuid4().hex
    config: RunnableConfig = {"configurable": {"thread_id": run_id}}
    out = await graph.ainvoke(
        WorkflowState(run_id=run_id, story_id="KAN-7", story="s"), config, version="v2"
    )
    kinds: list[str] = []
    go_on = {"approved": failing_approved, "reviewer": "qa"}  # "Review the failed run"
    for answer in answers:
        while out.interrupts and out.interrupts[0].value["kind"] == "review_failures":
            out = await graph.ainvoke(Command(resume=go_on), config, version="v2")  # continue
        kinds.append(out.interrupts[0].value["kind"])
        out = await graph.ainvoke(Command(resume=answer), config, version="v2")
    while out.interrupts and out.interrupts[0].value["kind"] == "review_failures":
        out = await graph.ainvoke(Command(resume=go_on), config, version="v2")
    assert not out.interrupts
    final: WorkflowState = out.value
    return final, kinds


async def test_a_product_bug_asks_before_filing_and_reject_starts_nothing(
    settings: Settings,
) -> None:
    writer = _writer()
    final, kinds = await _run(settings, ["failed"], "product_bug", [APPROVE, REJECT], writer=writer)
    assert kinds == ["approve_scripts", "approve_defects"]
    assert writer.opened == 0  # the writer server was never even started
    assert final.filed_defects == ()
    assert len(final.defect_drafts) == 1


async def test_approved_defects_are_filed_once(settings: Settings) -> None:
    writer = _writer()
    final, kinds = await _run(
        settings, ["failed"], "product_bug", [APPROVE, APPROVE, REJECT], writer=writer
    )
    assert kinds[-1] == "approve_failing_tests"
    assert writer.opened == 1
    assert [d.key for d in final.filed_defects] == ["KAN-41"]
    assert "file_defects" in [e.node for e in final.events]


async def test_a_healable_failure_never_drafts_a_defect(settings: Settings) -> None:
    writer = _writer()
    final, kinds = await _run(settings, ["failed"], "ui_drift", [APPROVE], writer=writer)
    assert kinds == ["approve_scripts"] and final.defect_drafts == () and writer.opened == 0


async def test_a_green_run_asks_before_committing_and_reject_commits_nothing(
    settings: Settings,
) -> None:
    git = _git()
    final, kinds = await _run(settings, ["passed"], "ui_drift", [APPROVE, REJECT], git=git)
    assert kinds == ["approve_scripts", "approve_commit"]
    assert git.opened == 0 and final.commit is None
    assert not settings.test_repo_dir.exists()


async def test_an_approved_commit_runs_once(settings: Settings) -> None:
    git = _git()
    final, _ = await _run(settings, ["passed"], "ui_drift", [APPROVE, APPROVE], git=git)
    assert git.opened == 1
    assert final.commit is not None and final.commit.branch == f"agentic-qa/{final.run_id}"
    assert git.caller.names() == ["git_create_branch", "git_checkout", "git_add", "git_commit"]


async def test_a_red_run_approved_by_a_person_is_committed_and_named(settings: Settings) -> None:
    """D117: "Review the failed run" approved. The bug is still offered; nobody is asked about
    the failing tests a second time."""
    git = _git()
    final, kinds = await _run(
        settings,
        ["failed"],
        "product_bug",
        [APPROVE, APPROVE, APPROVE],
        writer=_writer(),
        git=git,
        failing_approved=True,
    )
    assert kinds == ["approve_scripts", "approve_defects", "approve_commit"]
    assert final.commit is not None and git.opened == 1
    assert final.commit_draft is not None and "Failing tests: " in final.commit_draft.message


async def test_a_red_run_nobody_approved_is_never_committed(settings: Settings) -> None:
    git = _git()
    final, kinds = await _run(settings, ["failed"], "product_bug", [APPROVE], git=git)
    assert kinds == ["approve_scripts"] and final.commit_draft is None and git.opened == 0


@pytest.mark.parametrize("approved", [True, False])
async def test_tests_failing_because_of_the_filed_bugs_are_approved_or_stay_out(
    settings: Settings, approved: bool
) -> None:
    """D116: the bug is filed after the run, then a person decides about the failing test."""
    git = _git()
    answers = [APPROVE, APPROVE, *([APPROVE, APPROVE] if approved else [REJECT])]
    final, kinds = await _run(
        settings, ["failed"], "product_bug", answers, writer=_writer(), git=git
    )
    asked = ["approve_scripts", "approve_defects", "approve_failing_tests"]
    assert kinds == [*asked, *(["approve_commit"] if approved else [])]
    assert (final.commit is not None) is approved and git.opened == int(approved)
    nodes = [e.node for e in final.events]
    assert nodes.count("draft_defects") == 1 and len(final.defect_drafts) == 1  # kept: reported
    if approved:
        assert final.commit_draft is not None and "KAN-41" in final.commit_draft.message


async def test_a_failure_without_a_filed_bug_is_not_offered_for_approval(
    settings: Settings,
) -> None:
    def failing() -> Any:
        raise ToolCallError("Jira is down")

    writer = _writer()
    writer.caller.call = lambda *_: failing()  # type: ignore[method-assign]
    final, kinds = await _run(
        settings, ["failed"], "product_bug", [APPROVE, APPROVE], writer=writer, git=_git()
    )
    assert kinds == ["approve_scripts", "approve_defects"] and final.commit_draft is None


async def test_integrations_off_change_nothing(settings: Settings) -> None:
    final, kinds = await _run(settings, ["failed"], "product_bug", [APPROVE])
    assert kinds == ["approve_scripts"]
    assert final.defect_drafts == () and final.commit_draft is None


async def test_write_nodes_refuse_to_run_without_approval(settings: Settings) -> None:
    file_defects = make_file_defects_node(settings, _writer())
    commit = make_commit_tests_node(settings, _git())
    with pytest.raises(IntegrationError):
        await file_defects(state())
    with pytest.raises(IntegrationError):
        await commit(state())


async def test_seed_facts_ask_the_db_for_the_failed_tests_users() -> None:
    db = FakeOpener(
        FakeCaller(
            DB_TOOLS, user_exists=[{"username": "locked_out_user", "exists": True, "locked": True}]
        )
    )
    node = make_seed_facts_node(db, {})
    out = await node(state(execution=FAILED.model_copy(update={"outcomes": FAILED.outcomes[1:]})))
    assert [f.username for f in out["seed_facts"]] == ["locked_out_user"]
    assert db.caller.calls == [("user_exists", {"username": "locked_out_user"})]


async def test_seed_facts_without_login_users_start_no_server() -> None:
    db = FakeOpener(FakeCaller(DB_TOOLS))
    s = state(execution=FAILED, scripts=(SCRIPTS[0].model_copy(update={"code": "test()"}),))
    out = await make_seed_facts_node(db, {})(s)
    assert db.opened == 0 and "seed_facts" not in out


def test_the_automation_repo_draft_needs_an_approved_write() -> None:
    node = make_draft_commit_node("automation_repo")
    out = node(state(execution=GREEN))  # green, approved scripts, but nothing written
    assert out["commit_draft"] is None
    assert "nothing approved was written" in out["events"][0].detail


async def test_an_automation_repo_commit_without_a_clone_is_refused(settings: Settings) -> None:
    draft = CommitDraft(
        target="automation_repo",
        branch="agentic-qa/kan-7-00000000",
        message="m",
        files=(CommitFile(path="tests/a.spec.ts", sha256="0" * 64),),
    )
    git = _git()
    node = make_commit_tests_node(settings, git)  # wired for the sandbox test repo
    with pytest.raises(IntegrationError, match="without an automation repo"):
        await node(state(commit_draft=draft, commit_approval=APPROVED))
    assert git.opened == 0


async def test_an_approved_automation_repo_commit_goes_to_the_clone(
    settings: Settings, tmp_path: Path
) -> None:
    text = "test('a', () => {});\n"
    (tmp_path / "a.spec.ts").write_text(text, encoding="utf-8")
    draft = CommitDraft(
        target="automation_repo",
        branch="agentic-qa/kan-7-00000000",
        message="m",
        files=(CommitFile(path="a.spec.ts", sha256=hashlib.sha256(text.encode()).hexdigest()),),
    )
    git = _git()
    out = await make_commit_tests_node(settings, git, tmp_path)(
        state(commit_draft=draft, commit_approval=APPROVED)
    )
    assert out["commit"].target == "automation_repo"
    assert git.caller.names() == ["git_checkout", "git_add", "git_commit"]
    assert not settings.test_repo_dir.exists()  # the sandbox test repo was never made


def test_routers() -> None:
    reject = {"approved": False, "reviewer": "qa"}
    assert after_draft_defects(state()) == "draft_commit"
    assert after_defect_approval(state()) == "draft_commit"
    assert after_defect_approval(state(defect_approval=reject)) == "draft_commit"
    assert after_defect_approval(state(defect_approval=APPROVED)) == "file_defects"
    assert after_draft_commit(state()) == "done"
    assert after_commit_approval(state(commit_approval=reject)) == "done"
    assert after_commit_approval(state(commit_approval=APPROVED)) == "commit_tests"
