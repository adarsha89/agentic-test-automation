"""D118: a file for the team's repo uses only what is really there."""

from pathlib import Path

import pytest

from agentic_qa.automation_repo.port_checks import port_problems

BASE = (
    "export class BasePage {\n  constructor(protected readonly page: Page) {}\n"
    "  async goto() {}\n}\n"
)
CART = (
    "import { BasePage } from '../base.page';\n\nexport class CartPage extends BasePage {\n"
    "  readonly checkoutLink = this.page.getByRole('link', { name: 'Checkout', exact: true });\n"
    "  async open() { await this.goto('/cart'); }\n}\n"
)
FIXTURES = (
    "import { test as base } from '@playwright/test';\n"
    "export const test = base.extend<{ loggedIn: Page }>({\n"
    "  loggedIn: async ({ page }, use) => { await use(page); },\n});\n"
    "export { expect } from '@playwright/test';\n"
)
SEEN = "page.getByRole('link', { name: 'Checkout', exact: true });\npage.getByLabel('Zip');"
KNOWN = {"pages/base.page.ts", "pages/shop/cart.page.ts", "fixtures/index.ts"}
SPEC = "tests/ui/cart.spec.ts"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for path, text in {
        "pages/base.page.ts": BASE,
        "pages/shop/cart.page.ts": CART,
        "fixtures/index.ts": FIXTURES,
    }.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


def _check(root: Path, path: str, text: str, **written: str) -> list[str]:
    files = {"pages/shop/new.page.ts": written["new"]} if "new" in written else {}
    return port_problems(path, text, root=root, known=KNOWN, written=files, generated=[SEEN])


def _spec(body: str, source: str = "../../fixtures", fixture: str = "loggedIn") -> str:
    return (
        f"import {{ test, expect }} from '{source}';\n"
        "import { CartPage } from '../../pages/shop/cart.page';\n"
        f"test('x', async ({{ {fixture} }}) => {{\n"
        f"  const cart = new CartPage({fixture});\n  {body}\n}});\n"
    )


def test_a_guessed_locator_is_named_with_the_ones_that_ran(root: Path) -> None:
    text = (
        "this.a = page.locator('input[name=\"zip\"]');\nawait this.page.click('text=Checkout');\n"
        "this.b = page.getByRole('link', { name: 'Checkout' });\n"  # not exact: another locator
    )
    (problem,) = _check(root, "pages/shop/new.page.ts", text)
    assert (
        "input[name=" in problem and "text=Checkout" in problem and "getByLabel('Zip')" in problem
    )


@pytest.mark.parametrize(
    "line",
    [
        'page.getByRole("link", {name: "Checkout", exact: true})',  # only spelled differently
        "page.getByRole('link', {\n  name: 'Checkout',\n  exact: true,\n})",
        "page.getByRole('button', { name: new RegExp(`Add ${name}`) })",  # not readable: passes
    ],
)
def test_a_locator_that_ran_or_cannot_be_read_passes(root: Path, line: str) -> None:
    assert _check(root, "pages/shop/new.page.ts", f"this.a = {line};") == []


def test_what_an_extended_file_had_already_is_not_questioned(root: Path) -> None:
    (root / "pages/shop/cart.page.ts").write_text(CART + "// page.getByText('Old')\n")
    assert _check(root, "pages/shop/cart.page.ts", CART + "// page.getByText('Old')\n") == []


def test_a_fixture_needs_the_test_that_has_it(root: Path) -> None:
    good = _spec("await cart.open();")
    assert _check(root, SPEC, good) == []
    (problem,) = _check(root, SPEC, _spec("await cart.open();", "@playwright/test"))
    assert "has no fixture loggedIn" in problem and "own fixtures file" in problem
    assert _check(root, SPEC, _spec("await cart.open();", "@playwright/test", "page")) == []


def test_only_public_members_of_a_page_object_with_its_bases(root: Path) -> None:
    assert _check(root, SPEC, _spec("await cart.goto(); await cart.checkoutLink.click();")) == []
    (problem,) = _check(root, SPEC, _spec("await cart.page.reload(); await cart.pay();"))
    assert "CartPage has no public member page, pay" in problem and "checkoutLink" in problem


def test_a_class_written_in_this_change_or_unreadable(root: Path) -> None:
    text = (
        "import { NewPage } from '../../pages/shop/new.page';\n"
        "test('x', async ({ page }) => {\n  const p = new NewPage(page);\n  await p.pay();\n});\n"
    )
    (problem,) = _check(root, SPEC, text, new="export class NewPage {\n  async open() {}\n}\n")
    assert "NewPage has no public member pay" in problem
    outside = "import { Lib } from 'some-lib';\nexport class NewPage extends Lib {}\n"
    assert _check(root, SPEC, text, new=outside) == []  # its base is not ours to judge
