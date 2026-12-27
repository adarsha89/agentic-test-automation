"""2026-12-17: "Review the failed run" (review_failures). After the new tests ran and failed
(after any repair), the reviewer goes on with the results, or sends the tests back to be
rewritten as the comment says, at most MAX_FAILURE_CHANGES times, apart from the change
requests of "Review the tests". The rewritten tests are reviewed and run again."""

import dataclasses
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, GraphOutput
from pydantic import ValidationError

from agentic_qa.agents.stubs import Status, stub_nodes
from agentic_qa.graph import (
    Workflow,
    after_failure_review,
    build_graph,
    failure_request,
    make_checkpointer,
)
from agentic_qa.state import (
    MAX_FAILURE_CHANGES,
    ApprovalDecision,
    ExecutionResult,
    FailureCategory,
    FailureDiagnosis,
    GeneratedScript,
    NodeEvent,
    RepoChanges,
    RepoFileChange,
    Scenario,
    TestOutcome,
    TestPlan,
    WorkflowState,
)

APPROVE = {"approved": True, "reviewer": "qa"}
CONFIG: RunnableConfig = {"configurable": {"thread_id": "run-1"}}
ERROR = 'Error: expect(locator).toHaveText(expected) failed\n\nExpected: "$5.99"\nReceived: "$9.99"'


def _change(comment: str) -> dict[str, Any]:
    return {"approved": False, "change_requested": True, "reviewer": "qa", "comment": comment}


HEAL = {"approved": False, "try_healing": True, "reviewer": "qa"}
GO_ON = {"approved": False, "reviewer": "qa"}


def _graph(
    statuses: list[Status], category: FailureCategory = "product_bug", max_heal_rounds: int = 0
) -> Workflow:
    return build_graph(
        stub_nodes(statuses=statuses, category=category),
        checkpointer=make_checkpointer(),
        max_heal_rounds=max_heal_rounds,
        max_clarification_rounds=0,
    )


def _start(graph: Workflow) -> GraphOutput[WorkflowState]:
    start = WorkflowState(run_id="run-1", story_id="KAN-1", story="As a user I can log in")
    return graph.invoke(start, CONFIG, version="v2")


def _answer(graph: Workflow, answer: dict[str, Any]) -> GraphOutput[WorkflowState]:
    return graph.invoke(Command(resume=answer), CONFIG, version="v2")


def _kind(out: GraphOutput[WorkflowState]) -> str:
    return str(out.interrupts[0].value["kind"]) if out.interrupts else "-"


def test_a_failed_run_is_reviewed_and_can_go_on() -> None:
    graph = _graph(["failed"])
    _start(graph)
    out = _answer(graph, APPROVE)  # the tests
    assert _kind(out) == "review_failures"
    question = out.interrupts[0].value
    assert question["changes_left"] == MAX_FAILURE_CHANGES == 2
    assert (question["run_number"], question["passed"], question["total"]) == (1, 0, 1)
    [failure] = question["failures"]
    assert failure["diagnosis"] == "product_bug" and failure["root_cause"]
    assert question["healable"] == [] and question["to_repository"] is False
    out = _answer(graph, APPROVE)
    assert not out.interrupts
    nodes = [e.node for e in out.value.events]
    assert nodes[-2:] == ["review_failures", "evaluation"]
    assert out.value.quality is not None and out.value.failure_change_requests == ()


def test_a_green_run_is_not_reviewed() -> None:
    graph = _graph(["passed"])
    _start(graph)
    out = _answer(graph, APPROVE)
    assert not out.interrupts and "review_failures" not in [e.node for e in out.value.events]


def test_the_tests_are_sent_back_at_most_twice_after_failed_runs() -> None:
    graph = _graph(["failed", "failed", "failed"])
    _start(graph)
    out = _answer(graph, APPROVE)
    out = _answer(graph, _change("use the price badge, not the paragraph"))
    # rewritten, then reviewed again: the request names the failure and the comment
    assert _kind(out) == "approve_scripts"
    scripts = out.interrupts[0].value
    [request] = scripts["change_requests"]
    assert request.startswith("After run 1 failed (1 of 1 tests):")
    assert request.endswith("The reviewer asks: use the price badge, not the paragraph")
    assert scripts["changes_left"] == 2  # "Review the tests" keeps its own two
    events = [e.node for e in out.value.events]
    assert events[events.index("review_failures") + 1] == "automation"

    out = _answer(graph, APPROVE)  # the rewritten tests run (run 2) and fail again
    assert _kind(out) == "review_failures"
    assert out.interrupts[0].value["changes_left"] == 1
    assert out.interrupts[0].value["run_number"] == 2
    out = _answer(graph, _change("wait for the cart to load"))
    out = _answer(graph, APPROVE)  # run 3 fails: no change request left, but still a decision
    assert _kind(out) == "review_failures" and out.interrupts[0].value["changes_left"] == 0
    out = _answer(graph, _change("once more"))  # a stale page: not offered, never an approval
    assert not out.interrupts
    final = out.value
    assert len(final.failure_change_requests) == 2
    assert final.script_change_requests == final.failure_change_requests
    assert [e.node for e in final.events].count("review_failures") == 3
    assert final.events[-1].node == "evaluation"
    assert final.failure_review is not None and not final.failure_review.approved


def test_a_change_request_after_tests_review_is_counted_apart() -> None:
    graph = _graph(["failed", "passed"])
    _start(graph)
    out = _answer(graph, _change("shorter names"))  # "Review the tests": one of its two
    assert out.interrupts[0].value["changes_left"] == 1
    out = _answer(graph, APPROVE)
    out = _answer(graph, _change("check the total too"))  # after the failed run
    assert out.interrupts[0].value["changes_left"] == 1  # still one at "Review the tests"
    assert len(out.interrupts[0].value["change_requests"]) == 2  # in order, for the writer
    out = _answer(graph, APPROVE)  # run 2 passes
    assert not out.interrupts and out.value.execution is not None
    assert out.value.execution.run_number == 2


def test_a_change_request_needs_a_comment() -> None:
    graph = _graph(["failed"])
    _start(graph)
    _answer(graph, APPROVE)
    with pytest.raises(ValidationError):
        _answer(graph, {"approved": False, "change_requested": True, "reviewer": "qa"})
    assert graph.get_state(CONFIG).next == ("review_failures",)  # still waiting


def test_the_rewrite_starts_without_the_old_diagnoses_and_repairs() -> None:
    graph = _graph(["failed", "passed"])
    _start(graph)
    _answer(graph, APPROVE)
    _answer(graph, _change("fix it"))
    state = graph.get_state(CONFIG).values
    assert not state["diagnoses"] and state["heal_rounds"] == 0
    assert state["heal_approval"] is None


def test_the_request_names_each_failure_and_why() -> None:
    outcome = TestOutcome(test_id="SC-3", title="t", status="failed", duration_ms=1, error=ERROR)
    diagnosis = FailureDiagnosis(
        test_id="SC-3", category="product_bug", root_cause="the mug costs $9.99", confidence=0.9
    )
    state = WorkflowState(
        run_id="r",
        story_id="K",
        story="s",
        execution=ExecutionResult(outcomes=(outcome,)),
        diagnoses=(diagnosis,),
    )
    assert failure_request(state, " check the badge ") == (
        "After run 1 failed (1 of 1 tests):\n"
        '- SC-3: Error: expect(locator).toHaveText(expected) failed | Expected: "$5.99" | '
        'Received: "$9.99" (analysis: product_bug: the mug costs $9.99)\n'
        "The reviewer asks: check the badge"
    )


def test_only_a_change_request_goes_back_to_the_writer() -> None:
    def state(**kw: Any) -> WorkflowState:
        return WorkflowState.model_validate({"run_id": "r", "story_id": "K", "story": "s", **kw})

    assert after_failure_review(state()) == "evaluation"
    assert after_failure_review(state(failure_review=APPROVE)) == "evaluation"
    assert after_failure_review(state(failure_review=_change("x"))) == "automation"


# ---- D117: a person decides whether to repair; approved tests may fail ------------------


def test_nothing_is_repaired_before_the_reviewer_asks_for_it() -> None:
    graph = _graph(["failed", "passed"], "ui_drift", max_heal_rounds=1)
    _start(graph)
    out = _answer(graph, APPROVE)
    assert _kind(out) == "review_failures" and out.interrupts[0].value["healable"]
    assert "self_healing" not in [e.node for e in out.value.events]
    out = _answer(graph, HEAL)
    assert _kind(out) == "approve_heal"
    out = _answer(graph, APPROVE)  # repaired: run 2 passes
    assert not out.interrupts and out.value.execution is not None
    assert out.value.execution.run_number == 2 and not out.value.execution.failed


def test_a_repair_that_is_rejected_or_not_offered_never_approves_the_tests() -> None:
    from agentic_qa.integrations.git import failures_accepted

    graph = _graph(["failed"], "ui_drift", max_heal_rounds=1)
    _start(graph)
    _answer(graph, APPROVE)
    _answer(graph, HEAL)
    out = _answer(graph, GO_ON)  # the repair is rejected: the reviewer decides again
    assert _kind(out) == "review_failures"
    question = out.interrupts[0].value
    assert question["healable"] == [] and question["repair_tried"] is True
    assert question["changes_left"] == 2
    out = _answer(graph, HEAL)  # a stale page: no round is left
    assert not out.interrupts and not failures_accepted(out.value)


def test_approved_failing_tests_may_go_to_the_repository() -> None:
    from agentic_qa.integrations.git import (
        asks_about_failing_tests,
        commit_draft,
        failures_accepted,
        marked_scripts,
        should_commit,
    )

    graph = _graph(["failed"])
    _start(graph)
    _answer(graph, APPROVE)
    red = graph.get_state(CONFIG).values
    assert not should_commit(WorkflowState.model_validate(red))  # not approved yet
    final = _answer(graph, APPROVE).value
    assert failures_accepted(final) and should_commit(final)
    assert not asks_about_failing_tests(final)
    assert marked_scripts(final) == [(s.path, s.code) for s in final.scripts]  # stays red
    draft = commit_draft(final.model_copy(update={"run_id": "0" * 32}))
    assert draft is not None and "A reviewer approved them as they are" in draft.message
    assert "Failing tests: " in draft.message and "0 of 1 passed" in draft.message


@pytest.mark.parametrize("extra", [{"approved": True}, {"change_requested": True, "comment": "x"}])
def test_trying_a_repair_is_no_other_answer(extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ApprovalDecision.model_validate({**HEAL, **extra})


# ---- the terminal and the policy ---------------------------------------------------------

QUESTION = {
    "kind": "review_failures",
    "run_id": "r",
    "run_number": 1,
    "passed": 1,
    "total": 2,
    "failures": [{"test_id": "SC-2"}],
    "healable": [],
    "changes_left": 2,
    "change_requests": [],
}


@pytest.mark.parametrize(
    ("typed", "extra", "answer"),
    [
        (["y"], {}, APPROVE),
        (["  "], {}, GO_ON),  # nothing typed never approves failing tests
        (["use the badge"], {}, _change("use the badge")),
        (["h"], {"healable": ["SC-2"]}, HEAL),
        (["h", ""], {}, GO_ON),  # no repair on offer: asked again
        (["use the badge", "y"], {"changes_left": 0}, APPROVE),  # none left: asked again
    ],
)
def test_the_terminal_asks_what_to_do_about_the_failures(
    monkeypatch: pytest.MonkeyPatch, typed: list[str], extra: dict[str, Any], answer: dict[str, Any]
) -> None:
    from agentic_qa.cli import ask_human

    answers = iter(typed)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert ask_human({**QUESTION, **extra}, "qa") == answer


@pytest.mark.parametrize("policy", ["scripts", "reject"])
def test_a_policy_repairs_or_goes_on_but_never_approves_failing_tests(policy: Any) -> None:
    from agentic_qa.cli import decide

    assert decide(QUESTION, "qa", policy)["approved"] is False
    answer = decide({**QUESTION, "healable": ["SC-2"]}, "qa", policy)
    assert answer["try_healing"] is True and answer["approved"] is False


def test_the_approval_text_says_what_follows() -> None:
    from agentic_qa.approvals import describe_approval

    text = describe_approval(QUESTION)
    assert "accept run 1 as it is (1/2 passed; failed: SC-2)" in text.approve
    assert "go on to the repository steps" in text.approve
    assert "stay out of the repository" in text.reject


def test_the_error_summary_names_what_was_checked_and_why_it_failed() -> None:
    from agentic_qa.analysis.facts import error_summary

    strict = (
        "Error: expect(locator).toHaveText(expected) failed\n\n"
        "Locator: getByRole('article').getByRole('paragraph')\n"
        'Expected: "$5.99"\n'
        "Error: strict mode violation: getByRole('article').getByRole('paragraph') resolved to 2"
        " elements\n"
    )
    assert error_summary(strict) == (
        'Error: expect(locator).toHaveText(expected) failed | Expected: "$5.99" | '
        "Error: strict mode violation: getByRole('article').getByRole('paragraph') resolved to "
        "2 elements"
    )
    assert error_summary(None) == ""


def test_a_rerun_never_sends_its_tests_back() -> None:
    """2026-12-24: it has the earlier run's plan but only the stub Automation Agent, which
    replaced the test with a placeholder. Also when a stale page still offers it."""
    plan = TestPlan(
        story_id="KAN-1",
        scenarios=(
            Scenario(
                id="SC-1",
                title="Log in",
                kind="positive",
                criterion_ids=("AC-1",),
                steps=("log in",),
                expected=("Products",),
            ),
        ),
    )
    script = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code="// the test")
    start = WorkflowState(
        run_id="run-1", story_id="KAN-1", story="x", entry="execution", plan=plan, scripts=(script,)
    )
    for answer in (APPROVE, _change("use demoPassword")):
        graph = build_graph(
            stub_nodes(statuses=["failed"]),
            checkpointer=make_checkpointer(),
            max_heal_rounds=0,
            max_clarification_rounds=0,
            entry="execution",
        )
        out = graph.invoke(start, CONFIG, version="v2")
        question = out.interrupts[0].value
        assert question["changes_left"] == 0 and question["rerun"] is True
        out = _answer(graph, answer)
        if out.interrupts:  # the failed run is reviewed, but offers no change either
            assert _kind(out) == "review_failures"
            assert out.interrupts[0].value["changes_left"] == 0
            out = _answer(graph, _change("use demoPassword"))
        assert not out.interrupts
        assert out.value.scripts == (script,)
        nodes = [e.node for e in out.value.events]
        assert "automation" not in nodes
        assert ("execution" in nodes) is (answer is APPROVE)


def test_approved_failing_tests_reach_the_draft_pull_request() -> None:
    """The whole way: red run, approved, rewritten for the repository, draft pull request, its
    review; the review names the failing tests."""
    from agentic_qa.integrations.git import should_commit

    changes = RepoChanges(
        repo_commit="c" * 40,
        branch="agentic-qa/kan-1-00000000",
        files=(
            RepoFileChange(
                path="tests/a.spec.ts",
                action="create",
                content="x",
                sha256="0" * 64,
                added=1,
                removed=0,
            ),
        ),
        diff="+x",
    )

    def repo_write(state: WorkflowState) -> dict[str, Any]:
        written = {"repo_changes": changes} if should_commit(state) else {}
        return {**written, "events": [NodeEvent(node="repo_write")]}

    def open_pull_request(state: WorkflowState) -> dict[str, Any]:
        return {"events": [NodeEvent(node="open_pull_request")]}

    for answer, opened in ((APPROVE, True), (GO_ON, False)):
        graph = build_graph(
            dataclasses.replace(
                stub_nodes(statuses=["failed"], category="product_bug"),
                repo_write=repo_write,
                open_pull_request=open_pull_request,
            ),
            checkpointer=make_checkpointer(),
            max_heal_rounds=1,
            max_clarification_rounds=0,
        )
        _start(graph)
        _answer(graph, APPROVE)
        out = _answer(graph, answer)
        assert ("open_pull_request" in [e.node for e in out.value.events]) is opened
        if opened:
            assert _kind(out) == "approve_repo_changes"
            assert len(out.interrupts[0].value["failing_tests"]) == 1
