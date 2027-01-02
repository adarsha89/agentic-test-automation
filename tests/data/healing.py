"""Step 9 test data: v1 page objects (as Step 6 would write them) and v2 pages at failure."""

from pathlib import Path

from agentic_qa.automation.pages import to_generated
from agentic_qa.state import GeneratedScript, PageModel, TestOutcome

FAILURES = Path(__file__).parent / "failures"

LOGIN = PageModel.model_validate(
    {
        "name": "LoginPage",
        "url_path": "/login",
        "elements": [
            {"name": "username", "locator": {"target": {"label": "Username"}}},
            {"name": "password", "locator": {"target": {"label": "Password"}}},
            {
                "name": "loginButton",
                "locator": {"target": {"role": "button", "name": "Login"}},
                "meaning": "submits the login form",
            },
        ],
        "actions": [
            {
                "name": "login",
                "params": ["username", "password"],
                "steps": [
                    {"element": "username", "op": "fill", "arg": "username"},
                    {"element": "password", "op": "fill", "arg": "password"},
                    {"element": "loginButton", "op": "click"},
                ],
            }
        ],
    }
)
PRODUCTS = PageModel.model_validate(
    {
        "name": "ProductsPage",
        "url_path": "/inventory",
        "elements": [
            {"name": "heading", "locator": {"target": {"role": "heading", "name": "Products"}}},
            {
                "name": "addCoffeeMug",
                "locator": {"target": {"role": "button", "name": "Add Coffee Mug to cart"}},
                "meaning": "adds the Coffee Mug to the cart",
            },
            {
                "name": "cartBadge",
                "locator": {"target": {"test_id": "cart-badge"}},
                "meaning": "cart counter in the header",
            },
        ],
        "actions": [
            {"name": "addCoffeeMugToCart", "steps": [{"element": "addCoffeeMug", "op": "click"}]}
        ],
    }
)
PAGES = tuple(to_generated([LOGIN, PRODUCTS]))

SC1 = """import { expect, test } from './fixtures';

test('SC-1: valid login shows the Products page', async ({ page, loginPage, productsPage, credentials }) => {
  await loginPage.goto();
  await loginPage.login(credentials.standard.username, credentials.standard.password);
  await expect(productsPage.heading).toBeVisible();
});
"""  # noqa: E501
SC2 = """import { expect, test } from './fixtures';

test('SC-2: the cart badge counts one added product', async ({ page, loginPage, productsPage, credentials }) => {
  await loginPage.goto();
  await loginPage.login(credentials.standard.username, credentials.standard.password);
  await productsPage.addCoffeeMugToCart();
  await expect(productsPage.cartBadge).toHaveText('1');
});
"""  # noqa: E501
SC3 = """import { expect, test } from './fixtures';

test('SC-3: login page shows the form', async ({ page, loginPage }) => {
  await loginPage.goto();
  await expect(loginPage.username).toBeVisible();
});
"""
SCRIPTS = (
    GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=SC1),
    GeneratedScript(path="sc-2.spec.ts", scenario_ids=("SC-2",), code=SC2),
)

LOGIN_V2 = """# Page snapshot

```yaml
- banner:
  - paragraph:
    - strong: ShopFlow
- main:
  - heading "Login" [level=1]
  - text: Username
  - textbox "Username"
  - text: Password
  - textbox "Password": e2e-demo-password
  - button "Sign in"
```
"""
# recorded 2026-12-08 on ShopFlow v2 (the page after "Add Coffee Mug to basket")
PRODUCTS_V2 = (FAILURES / "drift-badge-testid" / "error-context.md").read_text(encoding="utf-8")


def line_of(code: str, text: str) -> int:
    return next(i for i, line in enumerate(code.splitlines(), 1) if text in line)


LOGIN_CLICK_LINE = line_of(PAGES[0].code, "this.loginButton.click()")
LOGIN_CLICK = TestOutcome(
    test_id="SC-1",
    title="SC-1: valid login shows the Products page",
    status="failed",
    duration_ms=5400,
    error=(
        "TimeoutError: locator.click: Timeout 5000ms exceeded.\nCall log:\n"
        "  - waiting for getByRole('button', { name: 'Login', exact: true })"
    ),
    error_location=f"pages/login.page.ts:{LOGIN_CLICK_LINE}",
    error_context="error-context.md",
)
BADGE = TestOutcome(
    test_id="SC-2",
    title="SC-2: the cart badge counts one added product",
    status="failed",
    duration_ms=5400,
    error=(
        "Error: expect(locator).toHaveText(expected) failed\n\n"
        "Locator: getByTestId('cart-badge')\nExpected: \"1\"\nError: element(s) not found\n\n"
        "Call log:\n  - waiting for getByTestId('cart-badge')"
    ),
    error_location=f"sc-2.spec.ts:{line_of(SC2, 'cartBadge')}",
    error_context="error-context.md",
)
