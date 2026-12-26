"""SHOP-15, 2026-12-24: exploring opened /cart twice, the test case it wrote left both out."""

import pytest

from agentic_qa.automation.page_path import first_guess, step_coverage_gaps, wrong_pages
from agentic_qa.state import ToolCall

ORIGIN = "http://127.0.0.1:8000"


def page(path: str, *lines: str, whole: bool = True) -> str:
    shown = "\n".join(f"  {line}" for line in lines)
    end = "\n```" if whole else ""
    return f"### Page\n- Page URL: {ORIGIN}{path}\n### Snapshot\n```yaml\n- main:\n{shown}{end}"


def did(code: str, then: str, name: str = "browser_click") -> ToolCall:
    ran = f"### Ran Playwright code\n```js\nawait page.{code};\n```"
    text = f"{ran}\n### Page\n- Page URL: {ORIGIN}{then}"
    return ToolCall(name=name, args="{}", result_excerpt=text, code=f"await page.{code};")


CART_LINK = ('- link "Cart" [ref=e1]:', "  - /url: /cart")
PAGES = [
    page("/login", '- textbox "Username"', '- textbox "Password"', '- button "Login"'),
    page("/inventory", *CART_LINK, '- button "Add Cap"'),
    page("/cart", *CART_LINK, '- button "Remove Cap"', '- link "Checkout"'),
    page("/checkout", *CART_LINK, '- textbox "First Name"', '- button "Continue"'),
]
CALLS = [
    did(f"goto('{ORIGIN}/login')", "/login", "browser_navigate"),
    did("getByRole('button', { name: 'Login' }).click()", "/inventory"),
    did("getByRole('button', { name: 'Add Cap' }).click()", "/inventory"),
    did(f"goto('{ORIGIN}/cart')", "/cart", "browser_navigate"),
    did("getByTestId('checkout-link').click()", "/checkout"),
    did("getByRole('button', { name: 'Continue' }).click()", "/checkout"),
    did(f"goto('{ORIGIN}/cart')", "/cart", "browser_navigate"),
    did("getByRole('button', { name: 'Remove Cap' }).click()", "/cart"),
]
LOGIN = [
    f"Open the start page: {ORIGIN}/login",
    'Fill the Username textbox with "standard_user"',
    'Click the "Login" button',
    'Click the "Add Cap" button',
]
SKIPS = [
    *LOGIN,
    'Click the "checkout-link" (test id) to go to the checkout page',
    'Click the "Continue" button',
    'Verify the alert "Error: First Name is required"',
    'Fill the First Name textbox with "John"',
    'Click the "Remove Cap" button',
]


def test_a_step_on_another_page_is_reported() -> None:
    assert wrong_pages(SKIPS, PAGES, CALLS) == [
        'Step 5 uses "checkout-link", which is on /cart, but after the steps before it the test '
        "is on /inventory.",
        'Step 9 uses "Remove Cap", which is on /cart, but after the steps before it the test is '
        "on /checkout.",
    ]


@pytest.mark.parametrize("opens", ["Open the cart page: /cart", 'Click the "Cart" link'])
def test_opening_the_page_first_is_right(opens: str) -> None:
    steps = [*SKIPS[:4], opens, *SKIPS[4:8], opens, SKIPS[8]]
    assert wrong_pages(steps, PAGES, CALLS) == []


@pytest.mark.parametrize(
    "unknown",
    [
        "Open the cart page",  # which address?
        "Go back",
        "Press Enter",
        "Empty the cart",
        'Click the "Basket" button',  # never seen
        'Click the "Checkout" link',  # on /cart; where it leads was not seen
    ],
)
def test_what_it_cannot_tell_is_not_reported(unknown: str) -> None:
    steps = [LOGIN[0], unknown, 'Click the "Remove Cap" button']
    assert not any("Step 3" in p for p in wrong_pages(steps, PAGES, CALLS))


def test_a_snapshot_that_was_cut_off_proves_nothing() -> None:
    cut = [*PAGES[:3], page("/checkout", '- button "Continue"', whole=False)]
    steps = ["Open /checkout", 'Click the "Remove Cap" button']
    assert wrong_pages(steps, cut, CALLS) == []
    assert len(wrong_pages(steps, PAGES, CALLS)) == 1


def test_nothing_seen_nothing_reported() -> None:
    assert wrong_pages(SKIPS, [], []) == []


EMPTIED = [*SKIPS[:4], "Open /cart", 'Click the "Remove Cap" button']


def test_a_control_that_is_gone_is_reported() -> None:
    """An empty cart has no Checkout link."""
    after = {("/cart", "Remove Cap"): {"Cart"}}
    gone = [*EMPTIED, 'Click the "Checkout" link']
    assert wrong_pages(gone, PAGES, CALLS, after) == [
        'Step 7 uses "Checkout", which /cart does not show any more after the steps before it.'
    ]
    code = "Go back to checkout: `getByRole('link', { name: 'Checkout' }).click()` (`/checkout`)"
    assert len(wrong_pages([*EMPTIED, code], PAGES, CALLS, after)) == 1
    assert wrong_pages([*EMPTIED, "Open /checkout", 'Click "Continue"'], PAGES, CALLS, after) == []
    assert wrong_pages(gone, PAGES, CALLS) == []  # never seen after that click


def test_a_link_with_a_count_is_the_same_link() -> None:
    """ "Cart" is "Cart 1" once a product is in it (a false alarm, 2026-12-24)."""
    pages = [*PAGES[:2], page("/cart", '- link "Cart 1"', '- button "Remove Cap"'), PAGES[3]]
    assert wrong_pages([*LOGIN, 'Click the "Cart 1" link'], pages, CALLS) == []


@pytest.mark.parametrize(
    ("last", "guessed"),
    [
        ("Verify that the browser is on /checkout/overview", True),  # never open
        ('Click the "Cancel" button', True),  # on /checkout, never clicked
        ('Click the "Continue" button', False),
        ('Click the "Cart" link', False),  # never clicked, but a link to a page it saw
        ('Click the "checkout-link" (test id)', False),
        ('Fill the First Name textbox with "John"', False),
        ("Verify that the alert is shown", False),
        ('Click the "Finish" button', False),  # never seen: can't tell, the wording may differ
    ],
)
def test_the_first_step_exploring_never_saw(last: str, guessed: bool) -> None:
    pages = [*PAGES, page("/checkout", '- button "Cancel"')]
    assert first_guess([*LOGIN, last], pages, CALLS) == (len(LOGIN) if guessed else None)


def test_a_click_is_known_by_the_name_the_model_gave_it_too() -> None:
    """The browser ran it by its test id."""
    done = did("getByTestId('go').click()", "/checkout")
    named = done.model_copy(update={"args": '{"element": "Cancel button"}'})
    pages = [*PAGES, page("/checkout", '- button "Cancel"')]
    assert first_guess(['Click the "Cancel" button'], pages, [*CALLS, named]) is None


# ---- checks written without quotes (SHOP-15, 2026-12-26: the whole run stopped) -----------

CHECKOUT = page(
    "/checkout",
    *CART_LINK,
    '- textbox "First Name"',
    '- textbox "Postal Code"',
    '- button "Continue"',
    '- link "Cancel"',
)
SEEN = {"/checkout": {"First Name", "Postal Code", "Continue", "Cancel", "Cart"}}


def gaps(step: str, verified: dict[str, set[str]] = SEEN) -> list[str]:
    steps = [f"Navigate to {ORIGIN}/checkout", step]
    return [g.reason for g in step_coverage_gaps(steps, [CHECKOUT], [], verified)]


@pytest.mark.parametrize(
    "step",
    [
        "Verify that the First Name textbox is visible",
        "Verify that the Continue button is visible",
        "Verify that the link Cancel is visible",
        'Verify that the Postal Code textbox still contains "12345"',
        'Verify that the "First Name" textbox is visible',
    ],
)
def test_a_check_may_name_a_seen_control_without_quotes(step: str) -> None:
    assert gaps(step) == []


@pytest.mark.parametrize(
    "step",
    [
        "Verify that the Last Name textbox is visible",  # no page showed it
        "Verify that the Cart page is shown",  # not the Cart link
        "Verify that the First Name and Postal Code are visible",
        'Verify that the text "Error: First Name is required" is displayed',
        'Verify that the First Name textbox shows the error "First Name is required"',
        'Verify that "Error: x" is displayed under the First Name textbox',
    ],
)
def test_a_check_of_something_not_seen_is_still_a_gap(step: str) -> None:
    assert gaps(step)


def test_an_unquoted_control_still_needs_its_verified_locator() -> None:
    assert (
        "no successfully verified locator"
        in gaps("Verify that the First Name textbox is visible", {"/checkout": {"Continue"}})[0]
    )


# ---- the wordings that stopped earlier SHOP-15 runs (replayed 2026-12-26) ------------------

SHOP = page("/inventory", *CART_LINK, '- button "Add Baseball Cap to cart"')
SHOP_SEEN = {**SEEN, "/inventory": {"Add Baseball Cap to cart", "Cart"}}


def blocking(*steps: str) -> list[str]:
    found = step_coverage_gaps(
        [f"Navigate to {ORIGIN}/inventory", *steps], [SHOP, CHECKOUT], [], SHOP_SEEN
    )
    return [g.reason for g in found if not g.check]


@pytest.mark.parametrize(
    "steps",
    [
        ("Add the Baseball Cap to the cart",),
        ('Add the first product by clicking the "Add Baseball Cap to cart" button',),
        ("Navigate to the checkout page", 'Fill in the first name field with "John"'),
        ("Click the Cart link in the navigation",),
    ],
)
def test_an_action_may_name_what_was_seen_in_other_words(steps: tuple[str, ...]) -> None:
    assert blocking(*steps) == []


@pytest.mark.parametrize(
    "steps",
    [
        ("Add the Water Bottle to the cart",),  # no page showed it
        ("Remove the Baseball Cap from the cart",),
        ("Add a product to the cart",),
        ("Navigate to the orders page",),
        ("Navigate to the checkout page", 'Fill in the coupon field with "X"'),
        ("Click the Orders link",),
    ],
)
def test_an_action_on_something_not_seen_still_stops(steps: tuple[str, ...]) -> None:
    assert blocking(*steps)


def test_a_check_nothing_matches_is_reported_not_blocking() -> None:
    steps = [f"Navigate to {ORIGIN}/checkout", "Verify the cart count in the navigation shows 1"]
    (gap,) = step_coverage_gaps(steps, [CHECKOUT], [], SEEN)
    assert gap.check and "Step 2" in gap.describe()
    unseen = step_coverage_gaps(
        [*steps[:1], f"Verify that the URL is {ORIGIN}/orders"], [CHECKOUT], [], SEEN
    )
    assert [g.check for g in unseen] == [False]  # a page it never reached still stops


def test_where_a_link_points_is_not_the_page_the_test_is_on() -> None:
    assert (
        blocking(f"Navigate to {ORIGIN}/checkout", 'Verify the "Cancel" link has href "/cart"')
        == []
    )
