"""D120: what exploring did and the test case does not say. The actions are SHOP-15's, as recorded
on 2026-12-26 (runs 935cd94c and 4bdaf67b)."""

import json

import pytest

from agentic_qa.automation.left_out import left_out
from agentic_qa.state import ToolCall


def _call(name: str, element: str, code: str) -> ToolCall:
    code = f"await page.{code};" if code else ""
    return ToolCall(name=name, args=json.dumps({"element": element}), result_excerpt="", code=code)


def _click(element: str, locator: str) -> ToolCall:
    return _call("browser_click", element, f"{locator}.click()" if locator else "")


LOGIN = [
    _call("browser_navigate", "", "goto('http://127.0.0.1:8000/login')"),
    _call("browser_type", "Username", "getByRole('textbox', { name: 'Username' }).fill('u')"),
    _call("browser_type", "Password", "getByRole('textbox', { name: 'Password' }).fill('p')"),
    _click("Login", "getByRole('button', { name: 'Login' })"),
]
ADD = _click("Add Coffee Mug to cart", "getByRole('button', { name: 'Add Coffee Mug to cart' })")
CART = _click("Cart 1", "getByTestId('cart-link')")
CHECKOUT = _click("Checkout link", "getByTestId('checkout-link')")
CANCEL = _click("Cancel", "getByRole('link', { name: 'Cancel' })")
SHOPPING = _click("Continue shopping", "getByRole('link', { name: 'Continue shopping' })")
CALLS = [*LOGIN, _click("Cart", "getByTestId('cart-link')"), ADD, CART, CHECKOUT, CANCEL, SHOPPING]
LOGIN_STEPS = [
    "Open the login page",
    'Type "standard_user" into the Username textbox',
    'Type "{{secret:standard}}" into the Password textbox',
    "Click the Login button",
]
END = ["Click the Checkout link", "Click the Cancel link on the checkout page"]


def test_the_lost_add_to_cart_is_found() -> None:
    steps = [*LOGIN_STEPS, "Open the cart page via the Cart link", *END]
    assert left_out(steps, CALLS) == ['"Add Coffee Mug to cart" was used before "Cart"']


def test_a_check_is_not_the_action() -> None:
    steps = [*LOGIN_STEPS, "Verify that Add Coffee Mug to cart worked", *END]
    assert len(left_out(steps, CALLS)) == 1


@pytest.mark.parametrize(
    "add",
    [
        "Add Coffee Mug to cart",
        'Click the "Add Coffee Mug to cart" button',
        "Add the Coffee Mug to the cart by clicking its button on the inventory page",
    ],
)
def test_the_action_in_any_words_is_enough(add: str) -> None:
    assert left_out([*LOGIN_STEPS, add, "Open /cart", *END], CALLS) == []


def test_links_and_what_came_after_the_test_case_do_not_count() -> None:
    steps = [*LOGIN_STEPS, "Add Coffee Mug to cart", "Open /cart", "Click the Checkout link"]
    late = _click("Remove", "getByRole('button', { name: 'Remove Coffee Mug' })")
    assert left_out(steps, [*CALLS, late]) == []  # no Cart link, Cancel or late Remove


def test_an_action_that_failed_or_a_repeated_one_is_not_reported_twice() -> None:
    failed = _click("Add Coffee Mug to cart", "")
    steps = [*LOGIN_STEPS, *END]
    assert len(left_out(steps, [*LOGIN, failed, ADD, ADD, CHECKOUT, CANCEL])) == 1
    assert left_out(steps, [*LOGIN, failed, CHECKOUT, CANCEL]) == []


def test_a_field_that_was_filled_in_counts_too() -> None:
    zip_code = _call("browser_type", "Zip", "getByLabel('Postal Code').fill('1')")
    calls = [*LOGIN, CHECKOUT, zip_code, _click("Next", "getByRole('button', { name: 'Next' })")]
    steps = [*LOGIN_STEPS, "Click the Checkout link", "Click the Next button"]
    assert left_out(steps, calls) == ['"Postal Code" was used before "Next"']


def test_nothing_to_compare() -> None:
    assert left_out(["Do something else"], CALLS) == [] and left_out(LOGIN_STEPS, []) == []
