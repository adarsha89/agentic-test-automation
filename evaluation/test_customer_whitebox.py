"""White box: what the agents did inside the runs that test_customer_blackbox.py looks at from
outside (each run happens once per session). A right answer reached the wrong way fails here.

    uv run --group eval pytest -m eval evaluation/test_customer_whitebox.py -s
"""

import json

import pytest
from deepeval.test_case import LLMTestCase

from agentic_qa.config import Settings
from agentic_qa.prompts.registry import get_prompt, prompt_name
from agentic_qa.state import AssertionPatch, FailureDiagnosis, HealingPatch
from agentic_qa.tools.playwright_mcp import EXPLORATION_TOOLS
from evaluation.customer import (
    FULL_RUN,
    MODEL,
    PLAN_CASES,
    PROVIDER,
    RERUN_CASES,
    CustomerRun,
    PlanCase,
    RerunCase,
    full_run,
    plan_run,
    rerun,
)
from evaluation.judge import criteria_fit_request, measure

pytestmark = [pytest.mark.eval, pytest.mark.enable_socket]

UNCHANGED, BUG, DRIFT = RERUN_CASES
plans = pytest.mark.parametrize("case", PLAN_CASES, ids=lambda c: c.id)


# ---- requirement and test design -------------------------------------------------------------


@plans
def test_the_criteria_say_only_what_the_customer_said(
    case: PlanCase, agent_settings: Settings
) -> None:
    """The step before the test cases: tells whether a bad plan began with a bad requirement."""
    spec = plan_run(case).state.requirement
    assert spec is not None
    criteria = "\n".join(f"{c.id}: {c.text}" for c in spec.acceptance_criteria)
    test_case = LLMTestCase(input=case.asked_for, actual_output=criteria)
    if case.focus:  # the metric asks for every behaviour of the story: code checks the split
        assert spec.not_covered, "the part outside the focus was not set aside"
        return
    assert (
        measure(
            f"customer criteria {case.id} [{MODEL}]",
            test_case,
            [criteria_fit_request(agent_settings)],
        )
        == []
    )


def test_the_judge_rejects_a_criterion_the_customer_corrected(agent_settings: Settings) -> None:
    """A control: the value from the story, although the customer's answer replaced it."""
    (case,) = (c for c in PLAN_CASES if c.id == "sources-disagree")
    old = 'AC-1: empty username at login, the error "Username is required" is shown'
    test_case = LLMTestCase(input=case.asked_for, actual_output=old)
    metric = criteria_fit_request(agent_settings)
    assert measure("customer criteria control", test_case, [metric], control=True) != []


@plans
def test_every_criterion_has_a_test_case(case: PlanCase) -> None:
    state = plan_run(case).state
    assert state.requirement and state.plan
    wanted = {c.id for c in state.requirement.acceptance_criteria}
    assert set(state.plan.coverage()) == wanted


@plans
def test_an_answer_goes_back_to_the_requirement_before_the_plan(case: PlanCase) -> None:
    run = plan_run(case)
    asked = "clarify_requirement" in run.steps
    expected = ["requirement", *(["clarify_requirement", "requirement"] if asked else [])]
    assert run.steps[: len(expected) + 1] == [*expected, "test_design"]
    if asked:
        assert run.state.requirement and run.state.requirement.blocking_questions == ()


@plans
def test_the_provider_gets_its_own_prompts(case: PlanCase) -> None:
    """Hosted and local customers have different prompts: this run measured the right ones."""
    versions = plan_run(case).state.prompt_versions
    for agent in ("requirement", "test_design"):
        name = prompt_name(agent, ollama=PROVIDER == "ollama")
        assert versions[agent].startswith(f"{name}@{get_prompt(name).version}"), versions[agent]


# ---- failure analysis and repair ---------------------------------------------------------------


def _diagnoses(run: CustomerRun) -> list[FailureDiagnosis]:
    """Of the first failed run: a repair replaces them in the final state."""
    return next(list(u["diagnoses"]) for n, u in run.updates if n == "failure_analysis")


def test_the_product_bug_is_proven_by_the_run() -> None:
    (found,) = _diagnoses(rerun(BUG))
    assert found.signal == "value_mismatch"  # from the error, in code
    assert found.grounded and found.evidence
    assert found.model_category is None, "only the guard made it a product bug"


def test_a_product_bug_never_reaches_the_healer() -> None:
    run = rerun(BUG)
    assert "self_healing" not in run.steps
    assert run.state.patches == () and run.state.assertion_patches == ()


def test_the_drift_is_recognised_with_enough_confidence() -> None:
    found = _diagnoses(rerun(DRIFT))
    assert {d.test_id for d in found} == {"SC-1", "SC-2"}
    assert [d.category for d in found] == ["ui_drift", "ui_drift"]
    assert all(d.grounded for d in found)


def test_each_repair_finds_the_renamed_element_and_changes_no_check() -> None:
    patches: list[HealingPatch] = []
    checks: list[AssertionPatch] = []
    for node, update in rerun(DRIFT).updates:
        if node == "self_healing":
            patches += update.get("patches", ())
            checks += update.get("assertion_patches", ())
    healed = {p.element: p.new_locator for p in patches}
    assert set(healed) == {
        "LoginPage.loginButton",
        "ProductsPage.addCoffeeMug",
        "ProductsPage.cartBadge",
    }
    assert "Sign in" in healed["LoginPage.loginButton"]
    assert "Add Coffee Mug to basket" in healed["ProductsPage.addCoffeeMug"]
    assert "basket-count" in healed["ProductsPage.cartBadge"]
    assert checks == []  # the UI was renamed: no expected value may change


@pytest.mark.parametrize("case", RERUN_CASES, ids=lambda c: c.id)
def test_nothing_runs_or_changes_before_its_approval(case: RerunCase) -> None:
    steps = rerun(case).steps
    assert steps.index("approve_scripts") < steps.index("execution")
    for i, step in enumerate(steps):
        if step == "self_healing":
            assert steps[i - 1] == "review_failures"  # the customer asked for the repair
        if step == "apply_heal":
            assert "approve_heal" in steps[:i]


# ---- exploring and writing (EVAL_FULL_RUN=1) -----------------------------------------------------


@pytest.mark.skipif(not FULL_RUN, reason="EVAL_FULL_RUN=1 not set: 20-30 min per test, locally")
def test_exploring_uses_only_allowed_tools_and_never_a_password() -> None:
    state = full_run().state
    assert state.tool_calls
    assert {c.name for c in state.tool_calls} <= EXPLORATION_TOOLS
    trace = json.dumps([c.model_dump() for c in state.tool_calls])
    assert "e2e-demo-password" not in trace
    assert all("e2e-demo-password" not in s.code for s in state.scripts)


@pytest.mark.skipif(not FULL_RUN, reason="EVAL_FULL_RUN=1 not set: 20-30 min per test, locally")
def test_the_tests_that_ran_are_the_ones_the_customer_approved() -> None:
    run = full_run()
    approved = {f["path"]: f["code"] for f in run.screen("approve_scripts")[-1]["files"]}
    if "apply_heal" not in run.steps:  # an approved repair changes them, in its own review
        assert {s.path: s.code for s in run.state.scripts}.items() <= approved.items()
    assert run.state.execution is not None
    assert {o.test_id for o in run.state.execution.outcomes} == {
        i for s in run.state.scripts for i in s.scenario_ids
    }
