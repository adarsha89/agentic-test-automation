"""Facts and signals from RECORDED runs (tests/data/failures), plus the file-safety edges."""

import dataclasses
from pathlib import Path

import pytest

from agentic_qa.analysis.facts import (
    MAX_CONTEXT_FILE_BYTES,
    build_facts,
    find_scenario,
    find_script,
    locator_on_page,
    page_snapshot,
    read_old_pages,
    read_page_at_failure,
    signal,
)
from agentic_qa.state import GeneratedScript, Signal, TestOutcome
from tests.data.failures import all_cases, load

# What code must read from each recorded error. A signal is a fact, not the label: five
# labels share element_missing, and the script_logic URL case is a value_mismatch.
EXPECTED_SIGNAL: dict[str, Signal] = {
    "pb-tax-rounding": "value_mismatch",
    "pb-badge-count": "value_mismatch",
    "pb-sort-price": "value_mismatch",
    "pb-locked-user": "element_missing",
    "drift-badge-testid": "element_missing",
    "drift-sign-in": "element_missing",
    "drift-add-to-basket": "element_missing",
    "loc-typo-name": "element_missing",
    "loc-wrong-role": "element_missing",
    "loc-wrong-label": "element_missing",
    "data-unknown-user": "element_missing",
    "data-wrong-password": "element_missing",
    "logic-products-url": "value_mismatch",
    "logic-assert-before-click": "element_missing",
    "timing-slow-inventory": "timeout",
    "env-unreachable": "other",
}


def test_the_labelled_set_is_complete() -> None:
    cases = all_cases()
    assert {c.name for c in cases} == set(EXPECTED_SIGNAL)
    labels = [c.label for c in cases]
    assert labels.count("product_bug") == 4 and labels.count("ui_drift") == 3
    assert labels.count("locator_issue") == 3 and labels.count("test_data") == 2
    assert labels.count("script_logic") == 2
    assert labels.count("timing") == 1 and labels.count("environment") == 1
    assert all(c.outcome.status in {"failed", "timedOut"} and c.outcome.error for c in cases)


@pytest.mark.parametrize("name", sorted(EXPECTED_SIGNAL))
def test_signal_of_each_recorded_error(name: str) -> None:
    assert signal(load(name).outcome) == EXPECTED_SIGNAL[name]


def _outcome(error: str | None, status: str = "failed") -> TestOutcome:
    return TestOutcome.model_validate(
        {"test_id": "SC-1", "status": status, "duration_ms": 1, "error": error}
    )


@pytest.mark.parametrize(
    ("error", "status", "expected"),
    [
        # a test timeout after the locator DID resolve (e.g. an action on a disabled button)
        (
            "Test timeout of 30000ms exceeded.\n  - waiting for getByRole('button')\n"
            "    - locator resolved to <button disabled>",
            "timedOut",
            "timeout",
        ),
        ("Test timeout of 30000ms exceeded.", "failed", "timeout"),
        # the limit of one action: the test then fails, it does not time out
        (
            "TimeoutError: locator.click: Timeout 10000ms exceeded.\nCall log:\n"
            "  - waiting for getByRole('button')\n    - locator resolved to <button disabled>",
            "failed",
            "timeout",
        ),
        (
            "TimeoutError: locator.click: Timeout 10000ms exceeded.\nCall log:\n"
            "  - waiting for getByRole('button', { name: 'Add Coffee Mug to cart' })",
            "failed",
            "element_missing",
        ),
        (None, "timedOut", "timeout"),
        # strict mode: the locator matched TWO elements, it is not missing
        (
            "strict mode violation: getByRole('button') resolved to 2 elements:\n"
            "  - waiting for getByRole('button')",
            "failed",
            "other",
        ),
        ("Expected: visible\nReceived: hidden", "failed", "value_mismatch"),
        ("page.goto: net::ERR_CONNECTION_REFUSED", "failed", "other"),
        (None, "failed", "other"),
    ],
)
def test_signal_edges(error: str | None, status: str, expected: Signal) -> None:
    assert signal(_outcome(error, status)) == expected


def test_only_the_aria_snapshot_is_kept() -> None:
    text = (load("loc-typo-name").folder / "error-context.md").read_text()
    assert text.startswith("# Instructions")  # written by Playwright for an AI assistant
    page = page_snapshot(text)
    assert page.startswith("- ") and 'heading "Products"' in page
    assert "Instructions" not in page and "Explain why" not in page
    assert page_snapshot("# Error details\nno snapshot") == ""
    # a found element (value mismatch): Playwright writes only that element's snapshot
    badge = (load("pb-badge-count").folder / "error-context.md").read_text()
    assert "# Page snapshot" not in badge and page_snapshot(badge) == '- text: "2"'


def test_page_at_failure_is_read_inside_the_run_folder_only(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (tmp_path / "secret.md").write_text("```yaml\n- secret\n```")
    (run / "ok.md").write_text('```yaml\n- heading "Products"\n```')
    (run / "big.md").write_text("```yaml\n" + "x" * MAX_CONTEXT_FILE_BYTES + "\n```")

    def read(rel: str | None) -> str:
        o = _outcome("e").model_copy(update={"error_context": rel})
        return read_page_at_failure(o, run)

    assert read("ok.md") == '- heading "Products"'
    assert read("../secret.md") == ""  # escapes the run folder
    assert read(str(tmp_path / "secret.md")) == ""  # absolute path outside it
    assert read("missing.md") == ""
    assert read("big.md") == ""  # over the size cap
    assert read(None) == ""


def test_spec_and_scenario_lookup() -> None:
    case = load("loc-typo-name")
    other = GeneratedScript(path="sc-2.spec.ts", scenario_ids=("SC-2",), code="// other")
    assert find_script(case.outcome, (other, *case.scripts)) == case.spec
    by_file = case.outcome.model_copy(update={"test_id": "a title without an id"})
    assert find_script(by_file, (other, *case.scripts)) == case.spec  # via error_location
    assert find_script(by_file, (other,)) == ""
    assert find_scenario(case.outcome, case.plan) == case.scenario
    assert find_scenario(by_file, case.plan) is None
    assert find_scenario(case.outcome, None) is None


def test_build_facts_of_a_recorded_case() -> None:
    case = load("drift-sign-in")
    facts = build_facts(case.outcome, case.folder, case.scripts, case.plan)
    assert facts.signal == "element_missing" and facts.scenario == case.scenario
    assert "getByRole('button', { name: 'Login' })" in facts.spec_code
    assert 'button "Sign in"' in facts.page_at_failure  # the evidence for ui_drift


def test_missing_locator_and_absent_role() -> None:
    def facts(name: str) -> tuple[str | None, str | None]:
        c = load(name)
        f = build_facts(c.outcome, c.folder, c.scripts, c.plan)
        return f.missing_locator, f.missing_role

    # an action that timed out: the locator comes from the second error's call log
    assert facts("drift-sign-in") == ("getByRole('button', { name: 'Login' })", None)
    assert facts("drift-badge-testid") == ("getByTestId('cart-badge')", None)
    assert facts("pb-locked-user") == ("getByRole('alert')", "alert")
    assert facts("pb-badge-count") == (None, None)  # value_mismatch: nothing is missing
    assert facts("loc-typo-name")[1] is None  # other headings are on the page
    # an element-only snapshot (no main/banner) is not the page: no role conclusion from it
    case = load("loc-typo-name")
    f = build_facts(case.outcome, case.folder, case.scripts, case.plan)
    assert dataclasses.replace(f, page_at_failure='- text: "2"').missing_role is None


def test_page_objects_the_spec_uses_and_the_one_the_error_points_at() -> None:
    from agentic_qa.analysis.facts import find_page_objects
    from tests.data.generated_specs import GOOD_SC2, PAGES

    login, products = PAGES  # pages/login.page.ts (loginPage), pages/products.page.ts
    outcome = _outcome("e")
    text = find_page_objects(outcome, GOOD_SC2, PAGES)  # SC-2 asks for loginPage only
    assert text.startswith(f"// {login.path}\n{login.code}")
    assert products.path not in text
    inside = outcome.model_copy(update={"error_location": f"{products.path}:12"})
    assert products.path in find_page_objects(inside, GOOD_SC2, PAGES)  # failed in there
    assert find_page_objects(outcome, GOOD_SC2, ()) == ""  # pre-POM run: nothing to add


# ---- the old-page fact (P8-1): did the locator match the page the test was written from? --


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("drift-sign-in", True),  # v1 had button "Login": the app changed
        ("drift-add-to-basket", True),  # v1 had "Add Coffee Mug to cart"
        ("drift-badge-testid", None),  # a test id: ARIA snapshots can't tell
        ("loc-typo-name", False),  # "Productz" never existed
        ("loc-wrong-label", False),  # "User name" never existed
        ("loc-wrong-role", False),  # v1 had no link "Login"
    ],
)
def test_matched_before_on_the_recordings(name: str, expected: bool | None) -> None:
    case = load(name)
    facts = build_facts(
        case.outcome, case.folder, case.scripts, case.plan, old_pages=case.old_pages
    )
    assert facts.matched_before is expected


def test_no_old_pages_means_unknown() -> None:
    case = load("drift-sign-in")
    facts = build_facts(case.outcome, case.folder, case.scripts, case.plan, old_pages=())
    assert facts.matched_before is None


PAGE = """- main [ref=e1]:
  - heading "Login" [level=1] [ref=e2]
  - textbox "Username" [ref=e3]
  - textbox "Search" [ref=e4]:
    - /placeholder: "Find a product"
  - img "Coffee Mug" [ref=e5]
  - paragraph [ref=e6]: It's 1 item
  - button "Log in" [ref=e7]
"""


@pytest.mark.parametrize(
    ("locator", "expected"),
    [
        ("getByRole('button', { name: 'Log in' })", True),
        ("getByRole('button', { name: 'log' })", True),  # substring, any case
        ("getByRole('button', { name: 'log', exact: true })", False),
        ("getByRole('link', { name: 'Log in' })", False),  # wrong role
        ("getByRole('heading')", True),
        ("getByLabel('Username')", True),
        ("getByLabel('Login')", False),  # a heading is not a labelled control
        ("getByPlaceholder('Find a product', { exact: true })", True),
        ("getByAltText('Coffee Mug')", True),
        ("getByText('It\\'s 1 item', { exact: true })", True),
        ("getByText('Nope')", False),
        ("getByTestId('cart-badge')", None),
        ("getByTitle('Close')", None),
        ("locator('#x')", None),
        (
            "getByRole('main').filter({ has: getByRole('heading', { name: 'Login' }) })"
            ".getByRole('button', { name: 'Log in', exact: true })",
            True,  # the TARGET (last call) decides
        ),
    ],
)
def test_locator_on_page(locator: str, expected: bool | None) -> None:
    assert locator_on_page(locator, PAGE) is expected


def test_old_pages_are_read_from_the_run_folder(tmp_path: Path) -> None:
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "01.md").write_text("one")
    (tmp_path / "snapshots" / "02.md").write_text("two")
    (tmp_path / "snapshots" / "big.md").write_text("x" * 200_001)
    assert read_old_pages(tmp_path) == ("one", "two")
    assert read_old_pages(tmp_path / "missing") == ()
