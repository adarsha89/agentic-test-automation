"""2026-12-17: "Review the failed run" (review_failures). After the new tests ran and failed
(after any repair), the reviewer goes on with the results, or sends the tests back to be
rewritten as the comment says, at most MAX_FAILURE_CHANGES times, apart from the change
requests of "Review the tests". The rewritten tests are reviewed and run again."""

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
    ExecutionResult,
    FailureCategory,
    FailureDiagnosis,
    TestOutcome,
    WorkflowState,
)

APPROVE = {"approved": True, "reviewer": "qa"}
CONFIG: RunnableConfig = {"configurable": {"thread_id": "run-1"}}
ERROR = 'Error: expect(locator).toHaveText(expected) failed\n\nExpected: "$5.99"\nReceived: "$9.99"'


def _change(comment: str) -> dict[str, Any]:
    return {"approved": False, "change_requested": True, "reviewer": "qa", "comment": comment}


def _graph(statuses: list[Status], category: FailureCategory = "product_bug") -> Workflow:
    return build_graph(
        stub_nodes(statuses=statuses, category=category),
        checkpointer=make_checkpointer(),
        max_heal_rounds=0,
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
    out = _answer(graph, APPROVE)  # continue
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
    out = _answer(graph, APPROVE)  # run 3 fails: none left, so no question: the run goes on
    assert not out.interrupts
    final = out.value
    assert len(final.failure_change_requests) == 2
    assert final.script_change_requests == final.failure_change_requests
    # asked twice; the third time there is nothing to ask (no event): the run goes on
    assert [e.node for e in final.events].count("review_failures") == 2
    assert final.events[-1].node == "evaluation" and final.failure_review is None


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


# ---- the terminal and the policy ---------------------------------------------------------

QUESTION = {
    "kind": "review_failures",
    "run_id": "r",
    "run_number": 1,
    "passed": 1,
    "total": 2,
    "failures": [{"test_id": "SC-2"}],
    "changes_left": 2,
    "change_requests": [],
}


def test_the_terminal_goes_on_or_sends_the_tests_back(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_qa.cli import ask_human

    monkeypatch.setattr("builtins.input", lambda _: "  ")
    assert ask_human(QUESTION, "qa") == APPROVE
    monkeypatch.setattr("builtins.input", lambda _: "use the badge")
    assert ask_human(QUESTION, "qa") == _change("use the badge")


def test_a_policy_always_goes_on(capsys: pytest.CaptureFixture[str]) -> None:
    from agentic_qa.cli import decide

    assert decide(QUESTION, "qa", "reject")["approved"] is True
    assert "review_failures: approved" in capsys.readouterr().out


def test_the_approval_text_says_what_follows() -> None:
    from agentic_qa.approvals import describe_approval

    text = describe_approval(QUESTION)
    assert "keep run 1 as it is (1/2 passed; failed: SC-2)" in text.approve
    assert "a red run never goes to the repository" in text.approve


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
