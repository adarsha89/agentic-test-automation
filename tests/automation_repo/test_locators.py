"""D90: the team repo's page objects as locator data: parse, print, patch exactly one."""

from pathlib import Path

import pytest

from agentic_qa.automation_repo.locators import (
    RepoPatchError,
    check_repo_patch,
    parse_page_file,
    patch_source,
    printed,
)
from agentic_qa.state import Locator, LocatorSpec

FILES = Path(__file__).parents[1] / "data" / "repo_runs" / "files"
LOGIN = (FILES / "pages" / "shopflow" / "login.page.ts").read_text()
SIGN_IN = LocatorSpec(target=Locator(role="button", name="Sign in", exact=True))


def _page(*assignments: str) -> str:
    body = "".join(f"    {a}\n" for a in assignments)
    return (
        "export class CartPage extends BasePage {\n"
        "  constructor(page: Page) {\n"
        "    super(page);\n"
        f"{body}"
        "  }\n"
        "}\n"
    )


def test_the_recorded_login_page() -> None:
    found = {e.qualified: (printed(e), e.receiver, e.line) for e in parse_page_file("p", LOGIN)}
    assert found == {
        "LoginPage.usernameInput": ("getByLabel('Username')", "page", 17),
        "LoginPage.passwordInput": ("getByLabel('Password')", "page", 18),
        "LoginPage.loginButton": ("getByRole('button', { name: 'Login' })", "page", 19),
        "LoginPage.errorMessage": ("getByRole('alert')", "page", 20),
    }


@pytest.mark.parametrize(
    "expression",
    [
        "page.getByRole('button', { name: 'Checkout', exact: true })",
        "page.getByText('Total')",
        "page.getByPlaceholder('Search', { exact: true })",
        "page.getByAltText('Logo')",
        "page.getByTitle('Close')",
        "page.getByTestId('cart-badge')",
        "this.page.getByLabel('Qty')",
        "page.getByRole('listitem').filter({ hasText: 'Mug' })",
        "page.getByRole('article').getByRole('button', { name: 'Add' })",
        "page.getByRole('article').filter({ hasText: 'Mug' }).getByRole('button', { name: 'Add' })",
        "page.getByRole('article').filter({ has: page.getByText('Mug') }).getByText('Add')",
    ],
)
def test_supported_shapes_print_back_as_written(expression: str) -> None:
    (element,) = parse_page_file("p", _page(f"this.x = {expression};"))
    assert element.spec is not None, element.reason
    assert element.receiver == expression.partition(".getBy")[0]
    # Playwright prints locators without a receiver, also inside has:
    assert printed(element) == expression.replace("this.page.", "").replace("page.", "")


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("page.locator('#checkout')", "not a getBy"),
        ("page.getByRole('heading', { level: 1, name: 'Products' })", "not a literal"),
        ("page.getByRole('button').first()", "not a getBy"),
        ("page.getByText(`Total ${n}`)", "not a string literal"),
        ("page.getByText(label)", "not a string literal"),
        ("other.getByText('x')", "not page / this.page"),
        ("page.getByRole('nosuchrole')", "getByRole()"),
    ],
)
def test_unsupported_shapes_are_kept_with_a_reason(expression: str, reason: str) -> None:
    (element,) = parse_page_file("p", _page(f"this.x = {expression};"))
    assert element.spec is None and reason in element.reason


def test_a_patch_rewrites_only_that_expression() -> None:
    button = next(e for e in parse_page_file("p", LOGIN) if e.name == "loginButton")
    patched = patch_source(LOGIN, button, SIGN_IN)
    check_repo_patch("p", LOGIN, patched, button, SIGN_IN)
    changed = [
        (a, b) for a, b in zip(LOGIN.splitlines(), patched.splitlines(), strict=True) if a != b
    ]
    assert changed == [
        (
            "    this.loginButton = page.getByRole('button', { name: 'Login' });",
            "    this.loginButton = page.getByRole('button', { name: 'Sign in', exact: true });",
        )
    ]


def test_the_scope_check_refuses_anything_else() -> None:
    button = next(e for e in parse_page_file("p", LOGIN) if e.name == "loginButton")
    patched = patch_source(LOGIN, button, SIGN_IN)
    with pytest.raises(RepoPatchError, match="outside"):
        check_repo_patch("p", LOGIN, patched + "// more\n", button, SIGN_IN)
    other = patched.replace("getByLabel('Username')", "getByLabel('User')")
    with pytest.raises(RepoPatchError, match="changed"):
        check_repo_patch("p", LOGIN, other, button, SIGN_IN)
    with pytest.raises(RepoPatchError, match="does not parse"):
        check_repo_patch("p", LOGIN, patched.replace("{ name", "{{ name"), button, SIGN_IN)
