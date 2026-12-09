import pytest

from agentic_qa.healing.locate import NotFound, locate
from tests.data.healing import BADGE, LOGIN_CLICK, PAGES, SCRIPTS


def test_an_action_in_a_page_object_is_found_by_text_and_location() -> None:
    old = locate(LOGIN_CLICK, SCRIPTS, PAGES)
    assert old.qualified == "LoginPage.loginButton"
    assert (old.op, old.matcher) == ("click", None)


def test_an_assertion_in_a_spec_names_the_element_and_its_value() -> None:
    old = locate(BADGE, SCRIPTS, PAGES)
    assert old.qualified == "ProductsPage.cartBadge"
    assert (old.matcher, old.expected) == ("toHaveText", "1")


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"error": "Test timeout of 30000ms exceeded."}, "names no locator"),
        ({"error_location": None}, "no error location"),
        # the error's locator is the badge, but the line is the login click: they disagree
        ({"error": BADGE.error}, "is not the element"),
        ({"error_location": "pages/login.page.ts:999"}, "not in the file"),
        ({"error_location": "other.spec.ts:3"}, "not an approved spec"),
    ],
)
def test_no_heal_when_the_two_ways_disagree_or_are_missing(
    update: dict[str, object], match: str
) -> None:
    with pytest.raises(NotFound, match=match):
        locate(LOGIN_CLICK.model_copy(update=update), SCRIPTS, PAGES)


def test_an_unknown_locator_is_not_found() -> None:
    error = "Call log:\n  - waiting for getByRole('button', { name: 'Nope', exact: true })"
    with pytest.raises(NotFound, match="no page-object element"):
        locate(LOGIN_CLICK.model_copy(update={"error": error}), SCRIPTS, PAGES)
