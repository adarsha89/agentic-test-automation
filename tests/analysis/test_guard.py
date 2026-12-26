"""Grounding and the product-bug guard: pure code, no doubles needed."""

import pytest

from agentic_qa.agents.failure_analysis import facts_message
from agentic_qa.analysis.facts import FailureFacts, build_facts
from agentic_qa.analysis.guard import (
    GUARD_NOTE,
    apply_guard,
    drift_guard,
    role_guard,
    ungrounded,
)
from agentic_qa.state import FailureCategory, FailureDiagnosis, Scenario, Signal, TestOutcome
from tests.data.failures import load


@pytest.fixture
def shown() -> str:
    """The message the model saw for a recorded case: Expected "1", Received "2"."""
    case = load("pb-badge-count")
    return facts_message(build_facts(case.outcome, case.folder, case.scripts, case.plan))


@pytest.mark.parametrize(
    "line",
    [
        'Received: "2"',  # from <error>
        'Expected:   "1"',  # whitespace differs: normalised
        "`await expect(page.getByTestId('cart-badge')).toHaveText('1');`",  # wrapped in `…`
        "the cart badge shows 1",  # from <scenario>
        '- text: "2"',  # from <page_at_failure> (the found element's own snapshot)
        "- text: '2'",  # re-quoted with single quotes (qwen2.5 does this): still a quote
        "Signal: value_mismatch",  # a line code wrote into the message: the model saw it
        "expected: the cart badge shows 1",  # a scenario line as rendered
    ],
)
def test_exact_quotes_are_grounded(shown: str, line: str) -> None:
    assert ungrounded([line], shown) == []


@pytest.mark.parametrize(
    "line",
    [
        "The badge shows two items instead of one",  # a paraphrase
        "Received: 2",  # close, but not what Playwright printed
        "the",  # in every text: too short to prove anything
        "data-testid=basket-count",  # not in anything the model was shown
    ],
)
def test_paraphrases_and_inventions_are_not(shown: str, line: str) -> None:
    assert ungrounded(['Received: "2"', line], shown) == [line]


def _diag(category: FailureCategory, signal: Signal) -> FailureDiagnosis:
    return FailureDiagnosis(
        test_id="SC-1", category=category, root_cause="r", confidence=0.9, signal=signal
    )


@pytest.mark.parametrize("category", ["ui_drift", "locator_issue"])
def test_value_mismatch_is_never_healable(category: FailureCategory) -> None:
    guarded = apply_guard(_diag(category, "value_mismatch"))
    assert guarded.category == "product_bug" and not guarded.healable
    assert guarded.model_category == category  # what the model said is kept
    assert guarded.root_cause == "r" + GUARD_NOTE
    assert guarded.confidence == 0.9


@pytest.mark.parametrize(
    ("category", "signal"),
    [
        ("ui_drift", "element_missing"),  # a renamed element: healing may apply (Step 9)
        ("locator_issue", "timeout"),  # only value_mismatch is forced
        ("locator_issue", "other"),
        ("script_logic", "value_mismatch"),  # not healable anyway: left as the model said
        ("product_bug", "value_mismatch"),
    ],
)
def test_other_combinations_are_left_alone(category: FailureCategory, signal: Signal) -> None:
    d = _diag(category, signal)
    assert apply_guard(d) == d


@pytest.mark.parametrize(
    ("name", "blocked"),
    [
        ("pb-locked-user", "alert"),  # product bug: logged in, so no alert anywhere
        ("loc-wrong-role", "link"),  # a real locator issue, blocked too: the safe direction
        ("drift-sign-in", None),  # buttons exist: the renamed one may be healed
        ("drift-badge-testid", None),  # a test id locator: no role to check
        ("loc-typo-name", None),  # headings exist
    ],
)
def test_role_guard(name: str, blocked: str | None) -> None:
    case = load(name)
    facts = build_facts(case.outcome, case.folder, case.scripts, case.plan)
    d = _diag("ui_drift", facts.signal)
    guarded = role_guard(d, facts)
    if blocked is None:
        assert guarded == d and guarded.healable
    else:
        assert guarded.heal_blocked == f"no element with role {blocked!r} on the page at failure"
        assert guarded.category == "ui_drift" and not guarded.healable


def test_role_guard_ignores_categories_that_are_not_healable() -> None:
    case = load("pb-locked-user")
    facts = build_facts(case.outcome, case.folder, case.scripts, case.plan)
    d = _diag("product_bug", facts.signal)
    assert role_guard(d, facts) == d


def _diagnosis(category: FailureCategory, signal: Signal = "element_missing") -> FailureDiagnosis:
    return FailureDiagnosis(
        test_id="SC-1", category=category, root_cause="r", confidence=0.9, signal=signal
    )


@pytest.mark.parametrize(
    ("name", "said", "expected"),
    [
        ("drift-sign-in", "locator_issue", "ui_drift"),  # matched before: the app changed
        ("drift-sign-in", "ui_drift", "ui_drift"),
        ("loc-typo-name", "ui_drift", "locator_issue"),  # never matched: the script is wrong
        ("drift-badge-testid", "locator_issue", "locator_issue"),  # unknown: model decides
        ("drift-sign-in", "product_bug", "product_bug"),  # never moves INTO the healable set
        ("drift-sign-in", "script_logic", "script_logic"),
    ],
)
def test_drift_guard(name: str, said: FailureCategory, expected: FailureCategory) -> None:
    case = load(name)
    facts = build_facts(
        case.outcome, case.folder, case.scripts, case.plan, old_pages=case.old_pages
    )
    d = drift_guard(_diagnosis(said), facts)
    assert d.category == expected
    assert d.model_category == (said if expected != said else None)
    assert d.healable == _diagnosis(said).healable  # healable set unchanged


def test_the_fact_is_not_shown_to_the_model() -> None:
    """Code decides with it (drift_guard); in the prompt it misled qwen2.5 on other classes."""
    case = load("drift-sign-in")
    facts = build_facts(
        case.outcome, case.folder, case.scripts, case.plan, old_pages=case.old_pages
    )
    assert facts.matched_before is True
    assert "when the test was written" not in facts_message(facts)


# ---- the story fact (SHOP-20, 2026-12-17) --------------------------------------------------


def _story_facts(
    error: str, expected: str = "The first product in the list costs $5.99"
) -> FailureFacts:

    scenario = Scenario(
        id="SC-3",
        title="First product costs $5.99",
        kind="positive",
        criterion_ids=("AC-3",),
        steps=("Sort by price, low to high",),
        expected=(expected,),
    )
    outcome = TestOutcome(test_id="SC-3", status="failed", duration_ms=1, error=error)
    return FailureFacts(
        outcome=outcome,
        scenario=scenario,
        spec_code="",
        page_at_failure="",
        signal="value_mismatch",
    )


PRICE_ERROR = (
    'Error: expect(locator).toHaveText(expected) failed\n\nExpected: "$5.99"\nReceived: "$9.99"\n'
)


@pytest.mark.parametrize("said", ["script_logic", "test_data", "ui_drift", "locator_issue"])
def test_a_value_the_story_asks_for_is_a_product_bug(said: FailureCategory) -> None:
    from agentic_qa.analysis.guard import story_guard

    guarded = story_guard(_diag(said, "value_mismatch"), _story_facts(PRICE_ERROR))
    assert (guarded.category, guarded.model_category) == ("product_bug", said)
    assert "the scenario expects '$5.99'" in guarded.root_cause
    assert not guarded.healable


def test_a_reported_mismatch_is_a_product_bug_too() -> None:
    from agentic_qa.analysis.guard import story_guard
    from agentic_qa.state import ExpectationMismatch

    facts = _story_facts('Expected: "Coffee Mug"\nReceived: "Zip Hoodie"\n', "The cheapest first")
    d = _diag("script_logic", "value_mismatch")
    assert story_guard(d, facts) == d  # the value is not in the scenario: the model decides
    seen = ExpectationMismatch(scenario_id="SC-3", expected="$5.99", observed="$9.99")
    other = seen.model_copy(update={"scenario_id": "SC-4"})
    assert story_guard(d, facts, [other]) == d  # another scenario's
    guarded = story_guard(d, facts, [seen])
    assert guarded.category == "product_bug"
    assert "the plan expects '$5.99'; the app showed '$9.99'" in guarded.root_cause


def test_the_story_fact_needs_a_value_mismatch() -> None:
    from dataclasses import replace

    from agentic_qa.analysis.guard import story_guard

    facts = replace(_story_facts(PRICE_ERROR), signal="element_missing")
    d = _diag("locator_issue", "element_missing")
    assert story_guard(d, facts) == d
