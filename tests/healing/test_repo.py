"""§4.0 for the team repo's page objects (D90): found by text AND by location."""

import json
from pathlib import Path

import pytest

from agentic_qa.automation_repo.locators import elements_of
from agentic_qa.execution.report import parse_report
from agentic_qa.healing.locate import NotFound
from agentic_qa.healing.repo import locate_repo
from agentic_qa.state import Locator, LocatorSpec, RepoSuite, TestOutcome

DATA = Path(__file__).parents[1] / "data" / "repo_runs"
FILES = DATA / "files"
PAGES = ["pages/shopflow/login.page.ts", "pages/shopflow/products.page.ts"]
ELEMENTS = elements_of([(p, (FILES / p).read_text()) for p in PAGES])


def _read(path: str) -> str:
    return (FILES / path).read_text()


def _recorded_failure() -> TestOutcome:
    from agentic_qa.automation_repo.suite import listed_tests

    listed = listed_tests(json.loads((DATA / "list.json").read_text()), "chromium")
    suite = RepoSuite(
        repo_url="u", repo_commit="a" * 40, project="chromium", tests=tuple(listed), manifest={}
    )
    text = (DATA / "probe-discover.json").read_text().replace("<run>", "/copy")
    (outcome,) = parse_report(json.loads(text), Path("/copy"), repo=suite)
    return outcome


def test_a_click_inside_the_page_object() -> None:
    old, element = locate_repo(_recorded_failure(), ELEMENTS, _read)
    assert old.qualified == "LoginPage.loginButton" and old.page is None
    assert old.op == "click"
    assert element.page_path == "pages/shopflow/login.page.ts" and element.line == 19
    assert old.element.locator == LocatorSpec(
        target=Locator(role="button", name="Login", exact=False)
    )


def test_an_assertion_in_the_spec_via_new_page_object() -> None:
    # line 22 of the spec: await expect(productsPage.productList).toBeVisible();
    outcome = TestOutcome(
        test_id="t",
        status="failed",
        duration_ms=1,
        error="Locator: getByRole('region', { name: 'Product list' })\nelement(s) not found",
        error_location="tests/ui/shopflow/login.spec.ts:22",
    )
    old, element = locate_repo(outcome, ELEMENTS, _read)
    assert old.qualified == "ProductsPage.productList"
    assert old.matcher == "toBeVisible" and element.class_name == "ProductsPage"


@pytest.mark.parametrize(
    ("error", "location", "reason"),
    [
        ("no locator here", "pages/shopflow/login.page.ts:30", "names no locator"),
        ("Locator: getByRole('button', { name: 'Login' })", "nowhere", "bad error location"),
        # the heading uses { level: 1 }: not modelled, so never matched by text
        ("Locator: getByRole('heading', { name: 'Products', level: 1 })",
         "tests/ui/shopflow/login.spec.ts:21", "not modelled: ProductsPage.heading"),
        # text says the button, the line says another element: the two ways disagree
        ("Locator: getByRole('button', { name: 'Login' })",
         "tests/ui/shopflow/login.spec.ts:22", "0 matching elements"),
    ],
)  # fmt: skip
def test_no_single_agreeing_element_is_not_found(error: str, location: str, reason: str) -> None:
    outcome = TestOutcome(
        test_id="t", status="failed", duration_ms=1, error=error, error_location=location
    )
    with pytest.raises(NotFound, match=reason):
        locate_repo(outcome, ELEMENTS, _read)
