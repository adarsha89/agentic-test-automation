"""2026-12-18: "File these as bugs" at "Review the tests". The reviewer edits and approves a
bug per mismatch the writer reported; it is filed in Jira before the tests run, the review is
asked again with the keys, and a later failure of that scenario is not filed twice."""

import dataclasses
import shutil
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import ValidationError

from agentic_qa.agents.integrations import (
    make_draft_defects_node,
    make_file_defects_node,
    make_file_mismatch_bugs_node,
)
from agentic_qa.agents.stubs import stub_nodes
from agentic_qa.config import SANDBOX_ROOT, Settings
from agentic_qa.graph import Workflow, after_script_approval, build_graph, make_checkpointer
from agentic_qa.integrations.jira import mismatch_drafts
from agentic_qa.reporting.outcome import bugs_answer
from agentic_qa.state import (
    ApprovalDecision,
    ExpectationMismatch,
    FiledDefect,
    MismatchBug,
    NodeEvent,
    WorkflowState,
)
from agentic_qa.tools.mcp_client import ToolCallError
from agentic_qa.tools.mcp_servers import JIRA_WRITE_TOOLS
from tests.integrations.data import BUG, FAILED, state
from tests.integrations.fakes import FakeCaller, FakeOpener

SEEN = ExpectationMismatch(scenario_id="SC-1", expected="$5.99", observed="$9.99")
BUG_TEXT = {"scenario_ids": ["SC-1"], "summary": "Cheapest price is wrong", "description": "See"}
FILE = {"approved": False, "reviewer": "ann", "file_bugs": [BUG_TEXT]}
APPROVE = {"approved": True, "reviewer": "qa"}


@pytest.fixture
def settings() -> Iterator[Settings]:
    root = SANDBOX_ROOT / "pytest" / uuid.uuid4().hex[:12]
    try:
        yield Settings(test_repo_dir=root / "test-repo", jira_project="KAN")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _writer() -> FakeOpener:
    return FakeOpener(
        FakeCaller(
            JIRA_WRITE_TOOLS,
            jira_search=[{"issues": []}],
            jira_create_issue=[{"issue": {"key": "KAN-50"}}],
            jira_create_issue_link=[{}],
        )
    )


def _graph(settings: Settings, writer: FakeOpener | None) -> Workflow:
    nodes = stub_nodes(statuses=["failed"], category="product_bug")
    if writer is not None:
        nodes = dataclasses.replace(
            nodes,
            draft_defects=make_draft_defects_node(settings),
            file_defects=make_file_defects_node(settings, writer),
            file_mismatch_bugs=make_file_mismatch_bugs_node(settings, writer),
        )
    return build_graph(
        nodes, checkpointer=make_checkpointer(), max_heal_rounds=0, max_clarification_rounds=0
    )


async def _review(graph: Workflow) -> tuple[RunnableConfig, dict[str, Any]]:
    config: RunnableConfig = {"configurable": {"thread_id": uuid.uuid4().hex}}
    start = WorkflowState(
        run_id="run-1", story_id="KAN-7", story="s", expectation_mismatches=(SEEN,)
    )
    out = await graph.ainvoke(start, config, version="v2")
    return config, out.interrupts[0].value


# ---- through the graph ------------------------------------------------------------------


async def test_approved_bugs_are_filed_then_the_tests_are_reviewed_again(
    settings: Settings,
) -> None:
    writer = _writer()
    graph = _graph(settings, writer)
    config, first = await _review(graph)
    assert (first["filed_bugs"], first["bug_error"]) == ([], "")

    out = await graph.ainvoke(Command(resume=FILE), config, version="v2")
    again = out.interrupts[0].value
    assert again["kind"] == "approve_scripts" and out.value.execution is None
    assert again["filed_bugs"] == [{"scenario_ids": ["SC-1"], "key": "KAN-50", "created": True}]
    assert again["story_key"] == "KAN-7"
    assert again["bug_error"] == ""
    created = dict(writer.caller.calls)["jira_create_issue"]
    assert created["summary"] == "Cheapest price is wrong"
    assert 'Story: KAN-7\nFiled from "Review the tests" by ann' in created["description"]
    link = dict(writer.caller.calls)["jira_create_issue_link"]
    assert (link["inward_issue_key"], link["outward_issue_key"]) == ("KAN-50", "KAN-7")

    # the tests run and SC-1 fails as a product bug: it has its bug, none is drafted again,
    # and "Review the failed run" is not asked: only a known bug fails (2026-12-18)
    out = await graph.ainvoke(Command(resume=APPROVE), config, version="v2")
    assert not out.interrupts
    final: WorkflowState = out.value
    assert final.execution is not None and final.defect_drafts == ()
    assert [(d.key, d.test_ids) for d in final.filed_defects] == [("KAN-50", ("SC-1",))]
    assert writer.opened == 1
    assert ("review_failures", "known_bugs=SC-1=KAN-50") in [
        (e.node, e.detail) for e in final.events
    ]


async def test_with_filing_off_nothing_is_filed_and_the_review_says_why(
    settings: Settings,
) -> None:
    graph = _graph(settings, None)
    config, _ = await _review(graph)
    out = await graph.ainvoke(Command(resume=FILE), config, version="v2")
    again = out.interrupts[0].value
    assert again["filed_bugs"] == [] and again["bug_error"] == "filing bugs is off for this run"
    assert out.value.mismatch_bugs == ()


async def test_a_jira_error_is_shown_and_the_bug_can_be_filed_again(settings: Settings) -> None:
    writer = FakeOpener(FakeCaller(JIRA_WRITE_TOOLS))  # no answers queued: the call fails

    async def failing() -> Any:
        raise ToolCallError("Jira is down")

    writer.caller.call = lambda *_: failing()  # type: ignore[method-assign]
    graph = _graph(settings, writer)
    config, _ = await _review(graph)
    out = await graph.ainvoke(Command(resume=FILE), config, version="v2")
    again = out.interrupts[0].value
    assert again["filed_bugs"] == [] and again["bug_error"] == "Jira is down"


# ---- the pieces --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {**FILE, "approved": True},
        {**FILE, "change_requested": True, "comment": "x"},
        {**FILE, "file_bugs": [BUG_TEXT, BUG_TEXT]},
        {**FILE, "file_bugs": [{**BUG_TEXT, "scenario_ids": []}]},
        {**FILE, "file_bugs": [{**BUG_TEXT, "summary": ""}]},
        {**FILE, "file_bugs": [{**BUG_TEXT, "scenario_ids": ["1"]}]},
    ],
    ids=["approved", "change request", "twice", "no scenario", "no summary", "not a scenario"],
)
def test_filing_bugs_is_its_own_decision(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ApprovalDecision.model_validate(bad)


def test_one_bug_for_the_reported_scenarios_without_a_bug() -> None:
    other = ExpectationMismatch(scenario_id="SC-5", expected="Cheapest is $5.99", observed="$9.99")
    bug = MismatchBug(**{**BUG_TEXT, "scenario_ids": ("SC-1", "SC-5", "SC-9")})
    (draft,) = mismatch_drafts(
        [bug], [SEEN, other], [], story_id="KAN-7", run_id="r", reviewer="ann"
    )
    assert draft.scenario_ids == ("SC-1", "SC-5") and draft.test_id == "SC-1"  # SC-9: not seen
    assert draft.story_key == "KAN-7" and draft.fingerprint.startswith("aqa-")
    assert draft.description.startswith("See\n\n---\nStory: KAN-7\n")
    assert "- $5.99\n- Cheapest is $5.99\nThe app shows: $9.99" in draft.description
    assert "SC-" not in draft.description and "SC-" not in draft.summary

    filed = FiledDefect(fingerprint="aqa-0000abcd", key="KAN-50", created=True, test_ids=("SC-1",))
    (rest,) = mismatch_drafts([bug], [SEEN, other], [filed], story_id="S", run_id="r", reviewer="a")
    assert rest.scenario_ids == ("SC-5",)
    assert rest.story_key is None  # "S" is no Jira key: nothing to link


def test_failures_of_one_cause_are_one_bug_draft(settings: Settings) -> None:
    same = [
        ExpectationMismatch(scenario_id=i, expected="x", observed="Mug shows $9.99.")
        for i in ("SC-1", "SC-2")
    ]
    bugs = tuple(BUG.model_copy(update={"test_id": i}) for i in ("SC-1", "SC-2"))
    node = make_draft_defects_node(settings)
    (draft,) = node(state(execution=FAILED, diagnoses=bugs, expectation_mismatches=same))[
        "defect_drafts"
    ]
    assert draft.scenario_ids == ("SC-1", "SC-2")
    assert " SC-1, SC-2: " in draft.summary
    assert "The same cause also fails:\n- SC-2: " in draft.description
    assert len(node(state(execution=FAILED, diagnoses=bugs))["defect_drafts"]) == 2


def test_a_long_description_keeps_where_it_came_from() -> None:
    bug = MismatchBug(**{**BUG_TEXT, "description": "x" * 4000})
    (draft,) = mismatch_drafts([bug], [SEEN], [], story_id="S", run_id="r", reviewer="ann")
    assert len(draft.description) == 4000 and draft.description.endswith("The app shows: $9.99")


def test_the_router_files_first_and_a_bug_request_with_nothing_left_asks_again() -> None:
    (draft,) = mismatch_drafts(
        [MismatchBug.model_validate(BUG_TEXT)], [SEEN], [], story_id="S", run_id="r", reviewer="a"
    )
    approved = ApprovalDecision(approved=True, reviewer="qa")
    assert after_script_approval(state(mismatch_bugs=(draft,))) == "file_mismatch_bugs"
    asked = [NodeEvent(node="approve_scripts", detail="file_bugs=0")]
    assert after_script_approval(state(script_approval=None, events=asked)) == "approve_scripts"
    later = [*asked, NodeEvent(node="approve_scripts", detail="approved=True")]
    assert after_script_approval(state(script_approval=approved, events=later)) == "execution"


def test_draft_defects_skips_a_scenario_filed_at_review(settings: Settings) -> None:
    filed = FiledDefect(
        fingerprint="aqa-0000abcd", key="KAN-50", created=True, test_ids=(BUG.test_id,)
    )
    node = make_draft_defects_node(settings)
    assert len(node(state(execution=FAILED, diagnoses=(BUG,)))["defect_drafts"]) == 1
    assert (
        node(state(execution=FAILED, diagnoses=(BUG,), filed_defects=(filed,)))["defect_drafts"]
        == ()
    )


def test_the_report_counts_bugs_filed_at_review() -> None:
    filed = FiledDefect(fingerprint="aqa-0000abcd", key="KAN-50", created=True, test_ids=("SC-1",))
    answer = bugs_answer(state(filed_defects=(filed,)), file_bugs=True, status="done")
    assert answer.done and answer.detail == 'Logged in Jira from "Review the tests": KAN-50.'


# ---- red only because of known bugs: on to the pull request (2026-12-18) -----------------

KNOWN = FiledDefect(
    fingerprint="aqa-0000abcd", key="KAN-50", created=True, test_ids=("SC-1", "SC-2")
)
BOTH = (BUG.model_copy(update={"test_id": "SC-1"}), BUG)  # both diagnosed as the bug


def test_a_run_failing_only_because_of_known_bugs_may_go_to_the_repository() -> None:
    from agentic_qa.integrations.git import known_bug_failures, known_bugs_text, should_commit

    known = state(execution=FAILED, filed_defects=(KNOWN,), diagnoses=BOTH)
    assert known_bug_failures(known) == {"SC-1": "KAN-50", "SC-2": "KAN-50"}
    assert should_commit(known)
    assert known_bugs_text(known) == (
        "Known bugs: SC-1 (KAN-50), SC-2 (KAN-50) fail until the app is fixed, as the story"
        " expects. They are marked as expected to fail (test.fail): once the app is fixed they"
        " are reported, and the mark can be removed."
    )
    one = KNOWN.model_copy(update={"test_ids": ("SC-1",)})
    other = state(execution=FAILED, filed_defects=(one,), diagnoses=BOTH)
    assert known_bug_failures(other) == {} and not should_commit(other)  # SC-2: no bug
    assert not should_commit(state(execution=FAILED, diagnoses=BOTH))  # no bug filed at all
    locator = (BUG.model_copy(update={"test_id": "SC-1", "category": "ui_drift"}), BUG)
    broken = state(execution=FAILED, filed_defects=(KNOWN,), diagnoses=locator)
    assert not should_commit(broken)  # SC-1 has its bug, but fails for another reason
    unapproved = state(
        execution=FAILED, filed_defects=(KNOWN,), diagnoses=BOTH, script_approval=None
    )
    assert not should_commit(unapproved)


def test_the_commit_names_the_known_bugs() -> None:
    from agentic_qa.integrations.git import commit_draft

    draft = commit_draft(state(execution=FAILED, filed_defects=(KNOWN,), diagnoses=BOTH))
    assert draft is not None
    assert "0 of 2 passed in run 1" in draft.message
    assert "Known bugs: SC-1 (KAN-50), SC-2 (KAN-50) fail until the app" in draft.message


def test_the_repository_review_lists_the_known_bugs(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentic_qa.graph as graph

    asked: list[dict[str, Any]] = []

    def answer(payload: dict[str, Any], **_: Any) -> ApprovalDecision:
        asked.append(payload)
        return ApprovalDecision(approved=True, reviewer="qa")

    monkeypatch.setattr(graph, "interrupt", answer)
    graph.approve_repo_changes(state(execution=FAILED, filed_defects=(KNOWN,), diagnoses=BOTH))
    assert asked[0]["known_bugs"] == {"SC-1": "KAN-50", "SC-2": "KAN-50"}


def test_bugs_filed_after_the_run_need_the_tests_approved() -> None:
    """D116. Filed at "Review the tests": approved knowing the bug, so nobody is asked again."""
    from agentic_qa.graph import after_file_defects, after_repo_write
    from agentic_qa.integrations.git import should_commit

    yes = ApprovalDecision(approved=True, reviewer="qa")
    late = {"execution": FAILED, "filed_defects": (KNOWN,), "defect_approval": yes}
    asked = state(**late, diagnoses=BOTH)
    assert after_file_defects(asked) == "approve_failing_tests" and not should_commit(asked)
    approved = state(**late, diagnoses=BOTH, failing_tests_approval=yes)
    assert should_commit(approved) and after_repo_write(approved) == "draft_commit"
    no = ApprovalDecision(approved=False, reviewer="qa")
    assert not should_commit(state(**late, diagnoses=BOTH, failing_tests_approval=no))
    other = (BUG.model_copy(update={"test_id": "SC-1", "category": "ui_drift"}), BUG)
    assert after_file_defects(state(**late, diagnoses=other)) == "draft_commit"


def test_a_known_failure_leaves_the_run_marked_as_expected_to_fail() -> None:
    from agentic_qa.integrations.git import approved_files, marked_scripts

    known = state(execution=FAILED, filed_defects=(KNOWN,), diagnoses=BOTH)
    line = "test.fail(true, 'Known bug KAN-50 (SC-1): fails until the app is fixed');"
    code = approved_files(known)["kan-7/sc-1.spec.ts"]
    assert code.splitlines()[1].strip() == line and line not in known.scripts[0].code
    no = ApprovalDecision(approved=False, reviewer="qa")
    yes = ApprovalDecision(approved=True, reviewer="qa")
    refused = known.model_copy(update={"defect_approval": yes, "failing_tests_approval": no})
    assert marked_scripts(refused) == [(s.path, s.code) for s in refused.scripts]
