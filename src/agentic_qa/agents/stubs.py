"""Fixed outputs for every agent. Deterministic: no randomness, no clock, no I/O."""

from collections.abc import Sequence
from typing import Literal

from agentic_qa.graph import AgentNodes, Node, Update
from agentic_qa.state import (
    AcceptanceCriterion,
    ExecutionResult,
    FailureCategory,
    FailureDiagnosis,
    GeneratedScript,
    HealingPatch,
    Locator,
    LocatorSpec,
    NodeEvent,
    QualityReport,
    Question,
    RequirementSpec,
    Scenario,
    TestOutcome,
    TestPlan,
    WorkflowState,
)

Status = Literal["passed", "failed", "timedOut"]

SCRIPT_PATH = "sc-1-valid-login.spec.ts"


def _event(node: str) -> list[NodeEvent]:
    return [NodeEvent(node=node, detail="stub")]


def make_requirement(questions: Sequence[Sequence[Question]] | None = None) -> Node:
    """None: no questions, any number of runs (stateless, like the Step 2 stub).

    Scripted: questions[0] on the first run, questions[1] after clarification, … A run
    beyond the script raises StopIteration, so an unexpected extra run fails the test.
    """
    remaining = iter(questions) if questions is not None else None

    def requirement(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        spec = RequirementSpec(
            story_id=state.story_id,
            title="Standard user logs in",
            actors=("standard user",),
            acceptance_criteria=(
                AcceptanceCriterion(id="AC-1", text="valid login shows Products"),
            ),
            questions=() if remaining is None else tuple(next(remaining)),
        )
        return {"requirement": spec, "events": _event("requirement")}

    return requirement


def test_design(state: WorkflowState) -> Update:
    plan = TestPlan(
        story_id=state.story_id,
        scenarios=(
            Scenario(
                id="SC-1",
                title="Valid login",
                kind="positive",
                criterion_ids=("AC-1",),
                steps=("log in with valid credentials",),
                expected=("the Products page is shown",),
            ),
        ),
    )
    return {"plan": plan, "events": _event("test_design")}


def automation(state: WorkflowState) -> Update:
    script = GeneratedScript(
        path=SCRIPT_PATH,
        scenario_ids=("SC-1",),
        code="// stub: the Automation Agent (Step 6) writes the real spec\n",
    )
    return {"scripts": (script,), "events": _event("automation")}


def make_execution(statuses: Sequence[Status]) -> Node:
    """Scripted runs: statuses[0] for the first execution, statuses[1] for the re-run, …"""
    remaining = iter(statuses)

    def execution(state: WorkflowState) -> Update:
        status = next(remaining)
        outcome = TestOutcome(
            test_id="SC-1",
            title="SC-1: valid login shows the Products page",
            status=status,
            duration_ms=1200,
            error=None if status == "passed" else "locator not found",
        )
        number = state.execution.run_number + 1 if state.execution else 1
        result = ExecutionResult(run_number=number, outcomes=(outcome,), duration_ms=1500)
        return {"execution": result, "run_history": [result], "events": _event("execution")}

    return execution


def make_failure_analysis(category: FailureCategory) -> Node:
    def failure_analysis(state: WorkflowState) -> Update:
        if state.execution is None:  # the router guarantees it; fail loudly if wiring breaks
            raise RuntimeError("failure_analysis ran without an execution result")
        diagnoses = tuple(
            FailureDiagnosis(
                test_id=o.test_id, category=category, root_cause="stub", confidence=0.9
            )
            for o in state.execution.failed
        )
        return {"diagnoses": diagnoses, "events": _event("failure_analysis")}

    return failure_analysis


_OLD = LocatorSpec(target=Locator(test_id="cart-badge"))
_NEW = LocatorSpec(target=Locator(test_id="basket-count"))


def stub_patch(test_id: str) -> HealingPatch:
    return HealingPatch(
        test_id=test_id,
        page_path="pages/cart.page.ts",
        element="CartPage.badge",
        old_spec=_OLD,
        new_spec=_NEW,
        old_locator="page.getByTestId('cart-badge')",
        new_locator="page.getByTestId('basket-count')",
        strategy="test_id",
        probe_counts={"page.getByTestId('basket-count')": 1},
        affected_specs=(SCRIPT_PATH,),
        diff="stub",
        page_code="// stub",
        confidence=0.8,
        rationale="stub",
    )


def self_healing(state: WorkflowState) -> Update:
    patches = tuple(stub_patch(d.test_id) for d in state.diagnoses if d.healable)
    return {
        "patches": patches,
        "heal_rounds": state.heal_rounds + 1,
        "events": _event("self_healing"),
    }


def evaluation(state: WorkflowState) -> Update:
    report = QualityReport(scores={"stub": 1.0}, summary="stub evaluation")
    return {"quality": report, "events": _event("evaluation")}


def stub_nodes(
    *,
    statuses: Sequence[Status] = ("passed",),
    category: FailureCategory = "ui_drift",
    questions: Sequence[Sequence[Question]] | None = None,
) -> AgentNodes:
    return AgentNodes(
        requirement=make_requirement(questions),
        test_design=test_design,
        automation=automation,
        execution=make_execution(statuses),
        failure_analysis=make_failure_analysis(category),
        self_healing=self_healing,
        evaluation=evaluation,
    )
