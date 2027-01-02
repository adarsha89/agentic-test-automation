"""Generated-code fixtures for the gate, writer, runner and agent tests (Page Object Model).

PAGE_MODELS are what the model returns as data (grounded in tests/data/snapshots/*.md);
PAGES are the page objects code renders from them. GOOD_SC1/2 are specs that use them as
fixtures; the bad specs each break ONE rule.

Kept as Python strings (not .ts files) so they are never type-checked or linted as part of
the project; the tests write them into a throwaway run folder inside the sandbox.
"""

from typing import Any

from agentic_qa.automation.pages import to_generated
from agentic_qa.state import PageModel

LOGIN_PAGE_DATA: dict[str, Any] = {
    "name": "LoginPage",
    "url_path": "/login",
    "elements": [
        {
            "name": "heading",
            "meaning": "the Login page heading",
            "locator": {"target": {"role": "heading", "name": "Login"}},
        },
        {
            "name": "username",
            "meaning": "username field",
            "locator": {"target": {"label": "Username"}},
        },
        {
            "name": "password",
            "meaning": "password field",
            "locator": {"target": {"label": "Password"}},
        },
        {
            "name": "signIn",
            "meaning": "button that submits the login form",
            "locator": {"target": {"role": "button", "name": "Login"}},
        },
        {
            "name": "error",
            "meaning": "the login error message",
            "locator": {"target": {"role": "alert"}},
        },
    ],
    "actions": [
        {
            "name": "login",
            "params": ["username", "password"],
            "steps": [
                {"element": "username", "op": "fill", "arg": "username"},
                {"element": "password", "op": "fill", "arg": "password"},
                {"element": "signIn", "op": "click"},
            ],
        }
    ],
}

PRODUCTS_PAGE_DATA: dict[str, Any] = {
    "name": "ProductsPage",
    "url_path": "/inventory",
    "elements": [
        {
            "name": "heading",
            "meaning": "the Products page heading",
            "locator": {"target": {"role": "heading", "name": "Products"}},
        },
        {
            "name": "addCoffeeMug",
            "meaning": "add-to-cart button of the Coffee Mug card",
            "locator": {
                "within": {"role": "article"},
                "within_has": {"role": "heading", "name": "Coffee Mug"},
                "target": {"role": "button", "name": "Add Coffee Mug to cart"},
            },
        },
    ],
}

PAGES_DRAFT: list[dict[str, Any]] = [LOGIN_PAGE_DATA, PRODUCTS_PAGE_DATA]
PAGE_MODELS = [PageModel.model_validate(p) for p in PAGES_DRAFT]
PAGES = tuple(to_generated(PAGE_MODELS))

GOOD_SC1 = """import { expect, test } from './fixtures';

test('SC-1: valid login shows the Products page', async ({ page, loginPage, productsPage, credentials }) => {
  await loginPage.goto();
  await loginPage.login(credentials.standard.username, credentials.standard.password);
  await expect(page).toHaveURL(/inventory/);
  await expect(productsPage.heading).toBeVisible();
});
"""  # noqa: E501 (a generated spec: one long test signature, as the model writes it)

GOOD_SC2 = """import { expect, test } from './fixtures';

test('SC-2: wrong password shows an error', async ({ page, loginPage }) => {
  await loginPage.goto();
  await loginPage.login('standard_user', 'not-the-password');
  await expect(loginPage.error).toBeVisible();
  await expect(page).toHaveURL(/\\/login$/);
});
"""


def _sc1(body: str, *, head: str = "import { expect, test } from './fixtures';\n") -> str:
    return (
        f"{head}\n"
        "test('SC-1: valid login shows the Products page', "
        "async ({ page, loginPage, credentials }) => {\n"
        "  await loginPage.goto();\n"
        f"{body}"
        "  await loginPage.password.fill(credentials.standard.password);\n"
        "  await expect(loginPage.heading).toBeVisible();\n"
        "});\n"
    )


# name -> (spec, ESLint rule id that must reject it). Each passes the Python checks, so the
# case proves the ESLint strict block (the AST ban list) catches it.
ESLINT_BAD: dict[str, tuple[str, str]] = {
    "node-import": (
        _sc1(
            "",
            head=(
                "import { expect, test } from './fixtures';\nimport fs from 'node:fs';\nvoid fs;\n"
            ),
        ),
        "no-restricted-imports",
    ),
    "page-object-import": (
        _sc1(
            "",
            head=(
                "import { expect, test } from './fixtures';\n"
                "import { LoginPage } from './pages/login.page';\nvoid LoginPage;\n"
            ),
        ),
        "no-restricted-imports",
    ),
    "process-env": (_sc1("  void process.env.HOME;\n"), "no-restricted-globals"),
    "fetch": (_sc1("  await fetch('/health');\n"), "no-restricted-globals"),
    "dynamic-import": (
        _sc1("  await import('node:child_process');\n"),
        "no-restricted-syntax",
    ),
    "evaluate": (
        _sc1("  await page.evaluate(() => document.cookie);\n"),
        "no-restricted-syntax",
    ),
    "wait-for-timeout": (_sc1("  await page.waitForTimeout(1000);\n"), "no-restricted-syntax"),
    "locator-in-spec": (
        _sc1("  await page.getByLabel('Username').fill(credentials.standard.username);\n"),
        "no-restricted-syntax",
    ),
    "new-page-object": (
        _sc1("  await new LoginPage(page).goto();\n"),
        "no-restricted-syntax",
    ),
    "raw-css-locator": (
        _sc1("  await page.locator('#username').fill(credentials.standard.username);\n"),
        "playwright/no-raw-locators",
    ),
    "force-click": (
        _sc1("  await loginPage.signIn.click({ force: true });\n"),
        "playwright/no-force-option",
    ),
    "if-in-test": (
        _sc1("  if (credentials) { await loginPage.username.fill('x'); }\n"),
        "playwright/no-conditional-in-test",
    ),
    "unused-variable": (_sc1("  const unused = 1;\n"), "@typescript-eslint/no-unused-vars"),
    "test-skip": (_sc1("  test.skip();\n"), "no-restricted-syntax"),
    "missing-await": (
        _sc1("  expect(loginPage.username).toBeVisible();\n"),
        "playwright/missing-playwright-await",
    ),
}

TSC_BAD = """import { expect, test } from './fixtures';

test('SC-1: valid login shows the Products page', async ({ page, loginPage, credentials }) => {
  await loginPage.goto();
  await loginPage.username.fill(credentials.standard.username);
  await expect(page).toHaveURl(/login/);
});
"""

# A page object that breaks the page-object ESLint block: assertions and a value import.
BAD_PAGE = """import { expect, type Locator, type Page } from '@playwright/test';

export class BadPage {
  readonly heading: Locator;

  constructor(readonly page: Page) {
    this.heading = page.getByRole('heading', { name: 'Login', exact: true });
  }

  async goto(): Promise<void> {
    await this.page.goto('/login');
    await expect(this.heading).toBeVisible();
  }
}
"""


def _hosted_locator(loc: dict[str, Any]) -> dict[str, Any]:
    exact = {"exact": loc["exact"]} if "exact" in loc else {}
    if "role" in loc:
        named = {"value": loc["name"]} if "name" in loc else {}
        return {"strategy": "role", "role": loc["role"], **named, **exact}
    ((strategy, value),) = [(k, v) for k, v in loc.items() if k != "exact"]
    return {"strategy": strategy, "value": value, **exact}


def hosted_draft(draft: dict[str, Any]) -> dict[str, Any]:
    """DRAFT in the hosted answer format: {"strategy", "role", "value"} locators."""
    spec_keys = ("target", "within", "within_has")

    def spec(s: dict[str, Any]) -> dict[str, Any]:
        return {k: _hosted_locator(v) if k in spec_keys else v for k, v in s.items()}

    pages = [
        {**p, "elements": [{**e, "locator": spec(e["locator"])} for e in p["elements"]]}
        for p in draft["pages"]
    ]
    return {**draft, "pages": pages}
