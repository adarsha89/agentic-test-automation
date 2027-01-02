"""A flat test -> page objects and back. Pure code: real parser and renderer, no doubles."""

import pytest

from agentic_qa.automation.flat import (
    Method,
    Seen,
    added_ending,
    element_name,
    page_name,
    runs,
    to_flat,
    to_page_objects,
    with_methods,
    worked_locators,
)
from agentic_qa.automation.logins import typed_password_fields
from agentic_qa.automation.page_path import SeenApp, seen_app
from agentic_qa.automation.pages import render_page
from agentic_qa.automation_repo.locators import parse_locator
from tests.fakes import LOGIN_PAGE, PRODUCTS_PAGE

SEEN = Seen(
    (PRODUCTS_PAGE, LOGIN_PAGE),
    SeenApp(leads_to={("/login", "Login"): {"/inventory"}}),
    {"/inventory": ["getByTestId('cart-count')"]},
)
LOGIN = """\
  await page.goto('/login');
  await page.getByLabel('Username', { exact: true }).fill(credentials.standard.username);
  await page.getByLabel('Password', { exact: true }).fill(credentials.standard.password);
  await page.getByRole('button', { name: 'Login', exact: true }).click();
"""


def flat(body: str, fixtures: str = "page, credentials") -> str:
    return (
        "import { expect, test } from './fixtures';\n\n"
        f"test('SC-1: x', {{ tag: '@S-1' }}, async ({{ {fixtures} }}) => {{\n{body}}});\n"
    )


def test_locators_become_elements_of_the_page_they_are_on() -> None:
    made = to_page_objects(
        flat(
            LOGIN
            + "  await expect(page).toHaveURL('/inventory');\n"
            + "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n"
            + "  await expect(page.getByTestId('cart-count')).toHaveText('0');\n"
        ),
        SEEN,
    )
    assert made.problems == ()
    login, products = made.pages
    assert (login.name, login.url_path) == ("LoginPage", "/login")
    assert [e.name for e in login.elements] == ["usernameField", "passwordField", "loginButton"]
    assert (products.name, products.url_path) == ("InventoryPage", "/inventory")
    assert [e.name for e in products.elements] == ["productsHeading", "cartCount"]
    assert made.code == flat(
        "  await loginPage.goto();\n"
        "  await loginPage.usernameField.fill(credentials.standard.username);\n"
        "  await loginPage.passwordField.fill(credentials.standard.password);\n"
        "  await loginPage.loginButton.click();\n"
        "  await expect(page).toHaveURL('/inventory');\n"
        "  await expect(inventoryPage.productsHeading).toBeVisible();\n"
        "  await expect(inventoryPage.cartCount).toHaveText('0');\n",
        "page, loginPage, inventoryPage, credentials",
    )


def test_the_way_back_is_the_same_test() -> None:
    """So nothing was lost or changed: not a step, a check or an option of a locator."""
    source = flat(
        LOGIN + "  await page.getByRole('article').filter({ has: page.getByRole('heading', "
        "{ name: 'Coffee Mug' }) }).getByRole('button', { name: 'Add Coffee Mug to cart' })"
        ".click();\n"
        "  // it's in\n"
        "  await expect(page.getByText('Products').filter({ hasText: 'x' })).not.toBeVisible();\n"
        "  await page.keyboard.press('Enter');\n"
        "  await page.goto('/inventory?sort=price');\n"
    )
    seen = Seen((*SEEN.snapshots, "- Page URL: /x\n- text: x\n"), SEEN.app)
    made = to_page_objects(source, seen)
    assert made.problems == () and "getBy" not in made.code
    assert "page.goto('/inventory?sort=price')" in made.code  # goto() opens the bare path only
    assert to_flat(made.code, made.pages) == source


def test_the_same_locator_is_one_element_and_shared_text_stays_on_the_page() -> None:
    made = to_page_objects(
        flat(
            LOGIN.replace("'/login'", "'/inventory'").splitlines()[0] + "\n"
            "  await page.getByRole('link', { name: 'Cart' }).click();\n"
            "  await page.getByRole('link', { name: 'Cart' }).click();\n"
        ),
        SEEN,
    )
    (page,) = made.pages
    assert page.name == "InventoryPage" and [e.name for e in page.elements] == ["cartLink"]


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("await page.locator('#login').click();", "locator() is not allowed"),
        ("await page.getByRole('button').first().click();", ".first() is not allowed"),
        ("await page.getByRole('list').locator('li').click();", ".locator() is not allowed"),
        ("await page.getByRole('button', { name: /log/i }).click();", "not a literal"),
        ("await page.getByText(credentials.standard.password).click();", "not a string literal"),
        ("await dialog.getByRole('button').click();", "start every locator at page"),
        ("await page.getByRole('button', { name: 'Sign in' }).click();", 'shows: button "Login"'),
        ("await page.getByText('Login'.click();", "not valid TypeScript"),
    ],
)
def test_what_page_objects_cannot_hold_goes_back_to_the_model(line: str, why: str) -> None:
    source = flat(f"  await page.goto('/login');\n  {line}\n")
    made = to_page_objects(source, SEEN)
    assert made.code == source and made.pages == ()
    ((number, said),) = made.problems
    assert number == 5 and why in said


def test_a_test_without_elements_or_callback_is_refused() -> None:
    assert (
        "uses no element" in to_page_objects(flat("  await page.goto('/');\n"), SEEN).problems[0][1]
    )
    assert "async ({ page })" in to_page_objects("test('x', () => {});", SEEN).problems[0][1]


def test_an_error_is_told_in_the_line_the_model_wrote() -> None:
    made = to_page_objects(
        flat("  await page\n    .getByRole('button', { name: 'Login' })\n    .click();\n  oops;\n"),
        SEEN,
    )
    now = made.code.splitlines()
    line = now.index("  oops;") + 1
    assert line < made.flat_line(line) == 7


@pytest.mark.parametrize(
    ("locator", "name"),
    [
        ("getByRole('button', { name: 'Login' })", "loginButton"),
        ("getByRole('button', { name: 'Page' })", "pageButton"),
        ("getByRole('alert')", "alert"),
        ("getByRole('link', { name: 'My link' })", "myLink"),
        ("getByText('$9.99')", "item999Text"),
        ("getByText('购物车')", "text"),
        ("getByTestId('page')", "page2"),  # `page` is every page object's own
        ("getByRole('article').filter({ hasText: 'Mug' }).getByRole('button')", "mugButton"),
        ("getByText('" + "very long words " * 12 + "')", "veryLongWordsVeryLongWordsVeryLongText"),
    ],
)
def test_element_names(locator: str, name: str) -> None:
    assert element_name(parse_locator(locator), set()) == name


@pytest.mark.parametrize(
    ("path", "name"),
    [("/", "HomePage"), ("/checkout/overview", "CheckoutOverviewPage"),
     ("/product/7", "ProductPage"), ("/sign-in", "SignInPage"), ("/2fa", "At2faPage")],
)  # fmt: skip
def test_page_names(path: str, name: str) -> None:
    assert page_name(path) == name


def test_a_path_page_objects_cannot_have_keeps_its_own_goto() -> None:
    seen = Seen((LOGIN_PAGE.replace("/login", "/login.html"),))
    made = to_page_objects(flat(LOGIN.replace("/login", "/login.html")), seen)
    assert "await page.goto('/login.html')" in made.code and made.pages[0].url_path == "/login"


# ---- methods ---------------------------------------------------------------------------------


def _logged_in() -> tuple[str, tuple]:  # type: ignore[type-arg]
    made = to_page_objects(
        flat(LOGIN + "  await page.getByRole('link', { name: 'Cart' }).click();\n"), SEEN
    )
    return made.code, made.pages


def test_neighbouring_steps_become_a_method() -> None:
    code, pages = _logged_in()
    ((user, password, click),) = runs(code, pages)  # the click on another page is on its own
    assert (user.number, password.argument, click.op) == (
        1,
        "credentials.standard.password",
        "click",
    )
    new, models, kept = with_methods(code, pages, [Method(1, 3, "login")])
    assert kept == ["LoginPage.login"]
    assert (
        "  await loginPage.login(credentials.standard.username, credentials.standard.password);\n"
        in new
    )
    assert ".fill(" not in new
    assert "async login(username: string, password: string)" in render_page(models[0])
    # and open again: the test that the model wrote
    assert to_flat(new, models) == to_flat(code, pages)


@pytest.mark.parametrize(
    "method",
    [
        Method(1, 1, "typeUser"),  # one step is no method
        Method(2, 9, "login"),  # past the group
        Method(7, 8, "login"),
        Method(1, 3, "loginButton"),  # an element's name
        Method(1, 3, "goto"),
    ],
)
def test_a_method_that_does_not_hold_changes_nothing(method: Method) -> None:
    code, pages = _logged_in()
    assert with_methods(code, pages, [method]) == (code, pages, [])


def test_steps_belong_to_one_method_and_the_same_method_is_written_once() -> None:
    code, pages = _logged_in()
    new, _, kept = with_methods(code, pages, [Method(1, 2, "fillIn"), Method(2, 3, "send")])
    assert kept == ["LoginPage.fillIn"] and "loginButton.click()" in new
    twice = code.replace("  await loginPage.goto();\n", "").replace(
        "  await loginPage.usernameField",
        "  await loginPage.goto();\n  await loginPage.usernameField",
    )
    body = twice.split("=> {\n")[1].removesuffix("});\n")
    twice = twice.replace(body, body + body)
    new, models, kept = with_methods(twice, pages, [Method(1, 3, "login"), Method(5, 7, "login")])
    assert len(kept) == 2 and new.count("loginPage.login(") == 2 and len(models[0].actions) == 1


def test_a_check_or_an_option_ends_a_group() -> None:
    code, pages = _logged_in()
    checked = code.replace(
        "  await loginPage.passwordField",
        "  await expect(loginPage.loginButton).toBeVisible();\n  await loginPage.passwordField",
    )
    assert [len(r) for r in runs(checked, pages)] == [2]
    assert (
        runs(code.replace("(credentials.standard.username)", "('a', { force: true })"), pages)[0][
            0
        ].op
        == "fill"
    )


# ---- what it reads -----------------------------------------------------------------------------


def test_stored_locators_are_read_as_playwright_prints_them() -> None:
    stored = {"http://h/cart/": [{"locator": 'getByText("a")'}, {"locator": "locator('x').nth(1)"}]}
    assert worked_locators(stored) == {"/cart": ["getByText('a')"]}


def test_a_made_up_password_in_a_field() -> None:
    code, pages = _logged_in()
    assert typed_password_fields(code, pages) == []
    made_up = code.replace("fill(credentials.standard.password)", "fill('secret_sauce')")
    assert typed_password_fields(made_up, pages) == [(6, "loginPage.passwordField.fill(...)")]


def test_a_text_the_plan_expects_may_be_checked_but_not_used() -> None:
    """SHOP-15: no snapshot had the error messages, so every test that checked them was refused."""
    message = "Error: First Name is required"
    seen = Seen(SEEN.snapshots, SEEN.app, {}, f'Verify that "{message}" is shown')
    check = "  await page.goto('/login');\n"
    check += f"  await expect(page.getByText('{message}')).toBeVisible();\n"
    assert to_page_objects(flat(check), seen).problems == ()
    assert to_page_objects(flat(check), SEEN).problems  # the plan does not say so
    act = f"  await page.getByText('{message}').click();\n"
    assert "not on any page" in to_page_objects(flat(act), seen).problems[0][1]
    named = f"  await expect(page.getByRole('status', {{ name: '{message}' }})).toBeVisible();\n"
    assert "check it as a text" in to_page_objects(flat(named), seen).problems[0][1]


ALERT = "Error: Postal Code is required"
NAMED_ALERT = f"getByRole('alert', {{ name: '{ALERT}', exact: true }})"


@pytest.mark.parametrize(
    ("line", "worked", "accepted"),
    [
        ("", (), False),  # exploring missed the message
        (f"- alert: '{ALERT}'", (), False),  # its text, not its name (SHOP-15 SC-4)
        (f"- alert: {ALERT}", (), False),
        (f'- alert "{ALERT}"', (), True),  # the app labelled it
        (f"- alert: '{ALERT}'", (NAMED_ALERT,), True),  # it worked in the browser
    ],
)
def test_an_alert_is_found_by_role_alone(
    line: str, worked: tuple[str, ...], accepted: bool
) -> None:
    seen = Seen(
        (f"{LOGIN_PAGE}\n{line}\n", PRODUCTS_PAGE),
        SEEN.app,
        {"/login": worked},
        f'Verify an alert with the text "{ALERT}" is visible',
    )
    start = "  await page.goto('/login');\n"
    named = to_page_objects(
        flat(f"{start}  await expect(page.{NAMED_ALERT}).toBeVisible();\n"), seen
    )
    assert (named.problems == ()) is accepted
    advice = f"await expect(page.getByRole('alert')).toHaveText('{ALERT}')"
    if not accepted:
        assert advice in named.problems[0][1]
    # what the message asks for gets through
    assert to_page_objects(flat(f"{start}  {advice};\n"), seen).problems == ()


def test_an_alert_with_a_made_up_text_gets_no_advice_to_check_it() -> None:
    check = "  await page.goto('/login');\n"
    check += "  await expect(page.getByRole('alert', { name: 'Made up' })).toBeVisible();\n"
    assert "not on any page" in to_page_objects(flat(check), SEEN).problems[0][1]


CART_PAGE = """\
### Page
- Page URL: http://127.0.0.1:8000/cart
### Snapshot
```yaml
- link "Checkout" [ref=e1]:
  - /url: /checkout
```"""
ADD = "  await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();\n"
CHECKOUT = "page.getByRole('link', { name: 'Checkout' })"
STAYS = {("/inventory", "Add Coffee Mug to cart"): {"/inventory"}}


def _with_cart(leads_to: dict[tuple[str, str], set[str]], partial: set[str]) -> Seen:
    snapshots = (CART_PAGE, PRODUCTS_PAGE, LOGIN_PAGE)
    app = seen_app(snapshots[::-1], ())
    app.leads_to |= {("/login", "Login"): {"/inventory"}} | leads_to
    app.partial |= partial
    return Seen(snapshots, app)


@pytest.mark.parametrize(
    ("leads_to", "partial", "opens", "refused"),
    [
        (STAYS, set(), "", True),  # SHOP-15 SC-4: nothing opened the cart
        (STAYS, set(), "  await page.goto('/cart');\n", False),
        (STAYS, set(), "  await expect(page).toHaveURL('/cart');\n", False),
        ({}, set(), "", False),  # where the click leads is unknown: it may be the cart
        ({("/inventory", "Add Coffee Mug to cart"): {"/inventory", "/cart"}}, set(), "", False),
        ({("/inventory", "Add Coffee Mug to cart"): {"/cart"}}, set(), "", False),
        (STAYS, {"/inventory"}, "", False),  # cut off: the link may be further down
    ],
)
def test_an_element_of_a_page_the_test_did_not_open(
    leads_to: dict[tuple[str, str], set[str]], partial: set[str], opens: str, refused: bool
) -> None:
    body = f"{LOGIN}{ADD}{opens}  await expect({CHECKOUT}).toBeVisible();\n"
    code = flat(f"{body}  await {CHECKOUT}.click();\n")
    problems = to_page_objects(code, _with_cart(leads_to, partial)).problems
    if not refused:
        assert problems == ()
        return
    ((line, why),) = problems  # once, not for every line after it
    assert "expect(page.getByRole('link'" in code.splitlines()[line - 1]
    assert "on /cart, but the test is still on /inventory" in why
    assert "await page.goto('/cart')" in why


CHECKOUT_PAGE = """\
### Page
- Page URL: http://127.0.0.1:8000/checkout
### Snapshot
```yaml
- 'heading "Checkout: your information" [level=1] [ref=e1]'
- link "Cancel" [ref=e2]:
  - /url: /cart
```"""


def test_a_heading_with_a_colon_is_on_its_own_page() -> None:
    """SHOP-15 SC-5 (2026-12-27): the test was thought to be back on /cart, so Cancel was
    refused five times and the test dropped."""
    snapshots = (CHECKOUT_PAGE, CART_PAGE)
    heading = "Checkout: your information"
    seen = Seen(snapshots, seen_app(snapshots[::-1], ()), {}, heading)
    made = to_page_objects(
        flat(
            f"  await page.goto('/cart');\n  await {CHECKOUT}.click();\n"
            f"  await expect(page.getByRole('heading', {{ name: '{heading}' }})).toBeVisible();\n"
            "  await page.getByRole('link', { name: 'Cancel' }).click();\n"
        ),
        seen,
    )
    assert made.problems == ()
    assert {p.url_path: len(p.elements) for p in made.pages} == {"/cart": 1, "/checkout": 2}


def test_a_message_belongs_to_the_page_that_was_left_only_in_theory() -> None:
    """SHOP-15 SC-2: Continue leads to the overview, but with an empty field it shows an error.
    The messages went to the overview's page object, and a cart link used there to /inventory."""
    login = "  await page.getByRole('button', { name: 'Login' }).click();\n"
    cart = "  await page.getByTestId('cart-count').click();\n"
    seen = Seen(SEEN.snapshots, SEEN.app, SEEN.worked, "Name is required")
    body = (
        f"  await page.goto('/login');\n{login}"
        "  await expect(page.getByText('Name is required')).toBeVisible();\n"
        f"{login}{cart}"  # it worked on /inventory, where the button leads
        f"  await expect(page).toHaveURL('/other');\n{cart}"  # now the address is known
    )
    made = to_page_objects(flat(body), seen)
    assert made.problems == ()
    assert {p.name: [e.name for e in p.elements] for p in made.pages} == {
        "LoginPage": ["loginButton", "nameIsRequiredText"],
        "InventoryPage": ["cartCount"],
        "OtherPage": ["cartCount"],
    }


ERROR = 'Verify that an alert with the text "Your cart is empty" is displayed'


@pytest.mark.parametrize(
    ("last", "expected", "earlier", "refused"),
    [
        (ERROR, (), False, True),
        (ERROR, ("The user is on /inventory",), True, True),  # step 5's check, once more
        (ERROR, ("The user is on /inventory",), False, False),  # the plan wants it
        ("Verify that the URL is /inventory", (), False, False),
        ("Verify that the products page is shown", (), False, False),
    ],
)
def test_an_address_check_after_the_last_step(
    last: str, expected: tuple[str, ...], earlier: bool, refused: bool
) -> None:
    check = "  await expect(page).toHaveURL('/inventory');\n"
    code = flat((check if earlier else "") + "  await page.goto('/cart');\n" + check)
    found = added_ending(code, ["Click it", last], expected)
    assert (found is not None) is refused
    if found:
        assert found[0] == code[: code.rindex("  await expect")].count("\n") + 1
    # not the end of the test: it may be a step in other words
    assert added_ending(code.replace("});\n", LOGIN + "});\n"), [last], expected) is None


CANCEL = [
    "Click the Cancel link",
    "Verify the current page URL is /cart",
    "Verify the mug is there",
]


@pytest.mark.parametrize(
    ("steps", "asked", "address", "refused"),
    [
        (CANCEL, (), "'/cart'", False),  # among the closing checks, not the last (2026-12-26)
        (CANCEL, (), r"/\/cart$/", False),  # the same, as a pattern
        (CANCEL, (), "'/checkout'", True),  # made up
        (CANCEL, (), "'/car'", True),
        (["Open /cart", "Click the Cancel link", "Verify the mug is there"], (), "'/cart'", True),
        (["Click it", ERROR], ("then check that the URL is /cart.",), "'/cart'", False),
        (["Click it", ERROR], ("use the exact name",), "'/cart'", True),
    ],
)
def test_an_ending_the_test_case_or_the_reviewer_asks_for(
    steps: list[str], asked: tuple[str, ...], address: str, refused: bool
) -> None:
    code = flat(f"  await page.goto('/cart');\n  await expect(page).toHaveURL({address});\n")
    assert (added_ending(code, steps, (), asked) is not None) is refused
