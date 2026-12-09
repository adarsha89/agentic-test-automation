"""Quality Evaluation Agent (D55): metrics computed by code from a run's state."""

from agentic_qa.agents.evaluation import evaluate, make_evaluation_node
from agentic_qa.agents.stubs import stub_patch
from agentic_qa.state import (
    AcceptanceCriterion,
    ApprovalDecision,
    ExecutionResult,
    FailureDiagnosis,
    GeneratedScript,
    HealFailure,
    ModelUsage,
    RequirementSpec,
    Scenario,
    TestOutcome,
    TestPlan,
    WorkflowState,
)

REQ = RequirementSpec(
    story_id="KAN-7",
    title="t",
    acceptance_criteria=(
        AcceptanceCriterion(id="AC-1", text="a"),
        AcceptanceCriterion(id="AC-2", text="b"),
    ),
)
PLAN = TestPlan(
    story_id="KAN-7",
    scenarios=(
        Scenario(
            id="SC-1",
            title="x",
            kind="positive",
            criterion_ids=("AC-1",),
            steps=("s",),
            expected=("e",),
        ),
        Scenario(
            id="SC-2",
            title="y",
            kind="negative",
            criterion_ids=("AC-1",),
            steps=("s",),
            expected=("e",),
        ),
    ),
)
SCRIPT = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code="//")


def _o(t: str, status: str) -> TestOutcome:
    return TestOutcome(test_id=t, status=status, duration_ms=1)


def _state(**update: object) -> WorkflowState:
    base = WorkflowState(
        run_id="r", story_id="KAN-7", story="s", requirement=REQ, plan=PLAN, scripts=(SCRIPT,)
    )
    return base.model_copy(update=update)


def test_coverage_traceability_and_pass_rate() -> None:
    run = ExecutionResult(outcomes=(_o("SC-1", "passed"), _o("SC-2", "failed")))
    usage = [ModelUsage(node="n", prompt_version="v", input_tokens=10, output_tokens=2)]
    report = evaluate(_state(execution=run, usage=usage))
    assert report.scores == {
        "criteria_coverage": 0.5,  # AC-2 has no scenario
        "scenario_traceability": 0.5,  # SC-2 has no spec
        "pass_rate": 0.5,
    }
    assert "criteria without a scenario: AC-2" in report.findings
    assert "SC-2 failed in run 1" in report.findings
    assert report.counts["input_tokens"] == 10 and report.counts["model_calls"] == 1


def test_healing_is_measured_and_product_bugs_healed_is_counted() -> None:
    run2 = ExecutionResult(run_number=2, outcomes=(_o("SC-1", "passed"), _o("SC-2", "passed")))
    diagnoses = (
        FailureDiagnosis(test_id="SC-1", category="ui_drift", root_cause="r", confidence=0.9),
        FailureDiagnosis(
            test_id="SC-3", category="product_bug", root_cause="tax off", confidence=0.9
        ),
    )
    failures = (
        HealFailure(test_id="SC-2", stage="count", reason="no candidate is unique"),
        HealFailure(test_id="SC-4", stage="duplicate", reason="covered"),  # not an attempt
    )
    report = evaluate(
        _state(
            execution=run2,
            diagnoses=diagnoses,
            patches=(stub_patch("SC-1"),),
            heal_failures=failures,
            heal_approval=ApprovalDecision(approved=True, reviewer="me"),
        )
    )
    assert report.scores["heal_success"] == 0.5
    assert report.scores["healed_tests_pass"] == 1.0
    assert report.counts["product_bugs_healed"] == 0
    assert report.counts["heals_approved"] == 1
    assert any(f.startswith("SC-3: likely product bug") for f in report.findings)
    assert any("not healed SC-2 at count" in f for f in report.findings)


def test_the_node_returns_the_report_and_an_event() -> None:
    update = make_evaluation_node()(_state())
    assert update["quality"].scores["criteria_coverage"] == 0.5
    assert update["events"][0].detail.startswith("criteria_coverage=0.50")
    empty = evaluate(WorkflowState(run_id="r", story_id="s", story="s"))
    assert empty.summary == "nothing to measure"
