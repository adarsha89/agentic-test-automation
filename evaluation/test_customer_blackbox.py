"""Black box: only what a customer of the hosted app sees (review screens, run page).

    uv run --group eval pytest -m eval evaluation/test_customer_blackbox.py -s

Code checks what code can decide; the judge reads only the customer's words and the answer.
What the agents did inside is test_customer_whitebox.py, on the same runs."""

from typing import Any

import pytest
from deepeval.test_case import LLMTestCase

from agentic_qa.config import Settings
from evaluation.customer import (
    FULL_RUN,
    MODEL,
    PLAN_CASES,
    RERUN_CASES,
    CustomerRun,
    PlanCase,
    full_run,
    plan_run,
    rerun,
)
from evaluation.judge import failure_explained, measure, plan_fits_request

pytestmark = [pytest.mark.eval, pytest.mark.enable_socket]

UNCHANGED, BUG, DRIFT = RERUN_CASES
plans = pytest.mark.parametrize("case", PLAN_CASES, ids=lambda c: c.id)


def _shown(scenarios: list[dict[str, Any]]) -> str:
    """The test cases as the run page lists them."""
    return "\n\n".join(
        f"{s['id']}: {s['title']}\nsteps: {'; '.join(s['steps'])}\n"
        f"expected: {'; '.join(s['expected'])}"
        for s in scenarios
    )


# ---- describe what to test -> the test cases ------------------------------------------------


@plans
def test_the_customer_is_asked_only_when_something_is_missing(case: PlanCase) -> None:
    asked = [s["question"] for s in plan_run(case).screen("clarify_requirement")]
    assert bool(asked) == bool(case.answer), asked


@plans
def test_the_test_cases_hold_what_the_customer_said(case: PlanCase) -> None:
    run = plan_run(case)
    text = _shown(run.results["scenarios"]).casefold()
    assert text, f"no test cases; the run ended as {run.status}"
    assert [t for t in case.must_plan if t.casefold() not in text] == []
    assert [t for t in case.must_not_plan if t.casefold() in text] == []


@plans
def test_the_test_cases_fit_the_request(case: PlanCase, agent_settings: Settings) -> None:
    shown = _shown(plan_run(case).results["scenarios"])
    assert shown, "no test cases to judge"
    test_case = LLMTestCase(input=case.asked_for, actual_output=shown)
    assert (
        measure(
            f"customer plan {case.id} [{MODEL}]", test_case, [plan_fits_request(agent_settings)]
        )
        == []
    )


def test_the_judge_rejects_test_cases_for_something_else(agent_settings: Settings) -> None:
    """A control: if this passes the judge, its other scores mean nothing."""
    wrong = (
        "SC-1: Checkout asks for a postal code\nsteps: open the cart; click Checkout; leave "
        "Postal Code empty; click Continue\nexpected: an error says the postal code is required"
    )
    test_case = LLMTestCase(input=PLAN_CASES[0].asked_for, actual_output=wrong)
    assert (
        measure(
            "customer plan control", test_case, [plan_fits_request(agent_settings)], control=True
        )
        != []
    )


# ---- run the tests again -> what broke, and the repair ------------------------------------------


def test_an_unchanged_app_stays_green_without_questions() -> None:
    run = rerun(UNCHANGED)
    assert run.status == "done"
    assert run.results["summary"] == "2 of 2 passed"
    assert [s["kind"] for s in run.screens] == ["approve_scripts"]


def _failures(run: CustomerRun) -> list[dict[str, Any]]:
    screens = run.screen("review_failures")
    assert screens, "the customer was never shown the failure"
    return list(screens[0]["failures"])


def test_a_product_bug_is_reported_and_no_repair_is_offered() -> None:
    run = rerun(BUG)
    assert [(f["test_id"], f["diagnosis"]) for f in _failures(run)] == [("SC-2", "product_bug")]
    assert run.screen("review_failures")[0]["healable"] == []
    assert run.screen("approve_heal") == []
    assert run.results["summary"] == "1 of 2 passed"  # never made green


def _explanation(failure: dict[str, Any], explained: str) -> LLMTestCase:
    return LLMTestCase(
        input=f"test: {failure['title']}\nerror: {failure['error']}",
        actual_output=explained,
        expected_output=(
            "The app has a bug: after one product is added, its cart badge shows a wrong number. "
            "The app must be fixed, not the test."
        ),
    )


def test_the_product_bug_is_explained(agent_settings: Settings) -> None:
    f = _failures(rerun(BUG))[0]
    shown = f"cause: {f['diagnosis']}: {f['root_cause']}\nsuggested fix: {f['suggested_fix']}"
    name = f"customer failure product-bug [{MODEL}]"
    assert measure(name, _explanation(f, shown), [failure_explained(agent_settings)]) == []


def test_the_judge_rejects_an_explanation_that_blames_the_test(agent_settings: Settings) -> None:
    """A control, as for the plan."""
    wrong = (
        "cause: script_logic: the test expects the wrong number.\n"
        "suggested fix: change the expected cart badge value in the test from 1 to 2."
    )
    case = _explanation(_failures(rerun(BUG))[0], wrong)
    failed = measure(
        "customer failure control", case, [failure_explained(agent_settings)], control=True
    )
    assert failed != []


def test_a_changed_ui_is_repaired_with_the_customers_approval() -> None:
    run = rerun(DRIFT)
    assert run.screen("approve_heal"), "no repair was offered"
    assert run.results["summary"] == "2 of 2 passed"
    assert run.results["heal_approved"] is True


# ---- the whole way: story -> tests that run (EVAL_FULL_RUN=1) ---------------------------------


@pytest.mark.skipif(not FULL_RUN, reason="EVAL_FULL_RUN=1 not set: 20-30 min per test, locally")
def test_a_story_becomes_tests_that_pass() -> None:
    run = full_run()
    assert run.status == "done"
    assert run.results["outcomes"], "no test ran"
    assert [o["test_id"] for o in run.results["outcomes"] if o["status"] != "passed"] == []
    review = run.screen("approve_scripts")[-1]
    assert review["dropped_tests"] == []
    assert any(f["scenarios"] and "expect(" in f["code"] for f in review["files"])
