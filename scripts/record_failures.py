"""Record the Step 8 labelled failure set from REAL Playwright runs (D37). Not part of the package.

    uv run python scripts/record_failures.py              # every case
    uv run python scripts/record_failures.py pb-tax       # cases whose name starts with pb-tax

For each case: write its spec into sandbox/recording/<case>/, run it with the Step 7 runner
against a fresh ShopFlow with the case's seeded bugs / UI variant, and save to
tests/data/failures/<case>/:

    case.json         label, switches, scenario, why (the label is for tests, never the model)
    spec.ts           the spec that ran
    outcome.json      the TestOutcome, error_context renamed to error-context.md
    error-context.md  Playwright's error context (ARIA snapshot at failure), as written

Never edit a recorded error by hand: re-record instead.
"""

import json
import shutil
import sys
from dataclasses import dataclass, field

from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import PROJECT_ROOT, SANDBOX_ROOT, Settings
from agentic_qa.execution.report import parse_report
from agentic_qa.execution.runner import run_playwright
from agentic_qa.state import FailureCategory, GeneratedScript, Scenario

OUT = PROJECT_ROOT / "tests" / "data" / "failures"
HEAD = "import { expect, test } from './fixtures';\n\n"
LOGIN = """  await page.goto('/login');
  await page.getByLabel('Username').fill('standard_user');
  await page.getByLabel('Password').fill(demoPassword);
  await page.getByRole('button', { name: 'Login' }).click();
"""


@dataclass(frozen=True)
class Case:
    name: str
    label: FailureCategory
    why: str
    title: str  # the test title after "SC-1: "
    body: str  # the test body
    steps: tuple[str, ...]
    expected: tuple[str, ...]
    bugs: str = ""
    ui_variant: str = "v1"
    fixtures: str = "page, demoPassword"
    before: str = ""  # code before test(), e.g. test.use(...)
    test_data: tuple[str, ...] = field(default=())

    def spec(self) -> str:
        return (
            f"{HEAD}{self.before}test('SC-1: {self.title}', async ({{ {self.fixtures} }}) => {{\n"
            f"{self.body}}});\n"
        )

    def scenario(self) -> Scenario:
        return Scenario(
            id="SC-1",
            title=self.title,
            kind="positive",
            criterion_ids=("AC-1",),
            steps=self.steps,
            expected=self.expected,
            test_data=self.test_data,
        )


LOGIN_STEPS = ("open the login page", "log in as standard_user with the demo password")
ADD_MUG = "  await page.getByRole('button', { name: 'Add Coffee Mug to cart' }).click();\n"
# v2 cases drift in ONE place only: everything before the drifted line uses v2 copy.
V2_LOGIN = LOGIN.replace("name: 'Login'", "name: 'Sign in'")

CASES: tuple[Case, ...] = (
    # ---- product_bug: the app is wrong, the spec is right ----------------------------------
    Case(
        "pb-tax-rounding",
        "product_bug",
        "tax truncated (0.79) instead of rounded half up (0.80)",
        "tax on a 9.99 order is 0.80",
        LOGIN
        + ADD_MUG
        + "  await page.getByTestId('cart-link').click();\n"
        + "  await page.getByRole('link', { name: 'Checkout' }).click();\n"
        + "  await page.getByLabel('First Name').fill('Ada');\n"
        + "  await page.getByLabel('Last Name').fill('Lovelace');\n"
        + "  await page.getByLabel('Postal Code').fill('10115');\n"
        + "  await page.getByRole('button', { name: 'Continue' }).click();\n"
        + "  await expect(page.getByTestId('tax')).toHaveText('$0.80');\n"
        + "  await expect(page.getByTestId('total')).toHaveText('$10.79');\n",
        (*LOGIN_STEPS, "add Coffee Mug to the cart", "check out with valid information"),
        ("tax is $0.80 (8 % rounded half up)", "total is $10.79"),
        bugs="tax_rounding",
    ),
    Case(
        "pb-badge-count",
        "product_bug",
        "the cart badge shows 2 for one item",
        "cart badge counts one added product",
        LOGIN + ADD_MUG + "  await expect(page.getByTestId('cart-badge')).toHaveText('1');\n",
        (*LOGIN_STEPS, "add Coffee Mug to the cart"),
        ("the cart badge shows 1",),
        bugs="cart_badge_off_by_one",
    ),
    Case(
        "pb-sort-price",
        "product_bug",
        "Price (low to high) sorts high to low",
        "sort by price low to high",
        LOGIN
        + "  await page.getByLabel('Sort by').selectOption('Price (low to high)');\n"
        + "  await page.getByRole('button', { name: 'Apply sort' }).click();\n"
        + "  await expect(\n"
        + "    page.getByRole('region', { name: 'Product list' }).getByRole('heading'),\n"
        + "  ).toHaveText(['Coffee Mug', 'Sticker Pack', 'Baseball Cap', 'Classic T-Shirt',"
        + " 'Water Bottle', 'Zip Hoodie']);\n",
        (*LOGIN_STEPS, "sort by Price (low to high)"),
        ("products are listed from the lowest to the highest price",),
        bugs="sort_price_reversed",
    ),
    Case(
        "pb-locked-user",
        "product_bug",
        "a locked user is logged in instead of being blocked",
        "locked out user cannot log in",
        "  await page.goto('/login');\n"
        "  await page.getByLabel('Username').fill('locked_out_user');\n"
        "  await page.getByLabel('Password').fill(demoPassword);\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n"
        "  await expect(page.getByRole('alert')).toHaveText(\n"
        "    'Epic sadface: Sorry, this user has been locked out.',\n"
        "  );\n",
        ("open the login page", "log in as locked_out_user with the demo password"),
        ("the error 'Epic sadface: Sorry, this user has been locked out.' is shown",),
        bugs="locked_user_can_login",
    ),
    # ---- ui_drift: ShopFlow v2, same behaviour, renamed things ------------------------------
    Case(
        "drift-badge-testid",
        "ui_drift",
        "v2 renames the badge test id cart-badge -> basket-count",
        "cart badge counts one added product",
        V2_LOGIN
        + "  await page.getByRole('button', { name: 'Add Coffee Mug to basket' }).click();\n"
        + "  await expect(page.getByTestId('cart-badge')).toHaveText('1');\n",
        (*LOGIN_STEPS, "add Coffee Mug to the cart"),
        ("the cart badge shows 1",),
        ui_variant="v2",
    ),
    Case(
        "drift-sign-in",
        "ui_drift",
        "v2 renames the Login button to Sign in",
        "valid login shows the Products page",
        LOGIN + "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
        ui_variant="v2",
    ),
    Case(
        "drift-add-to-basket",
        "ui_drift",
        "v2 renames 'Add … to cart' to 'Add … to basket'",
        "add a product to the cart",
        V2_LOGIN
        + ADD_MUG
        + "  await expect(page.getByRole('button', { name: 'Remove Coffee Mug from cart' }))"
        + ".toBeVisible();\n",
        (*LOGIN_STEPS, "add Coffee Mug to the cart"),
        ("Coffee Mug can be removed from the cart",),
        ui_variant="v2",
    ),
    # ---- locator_issue: the spec's locator never matched the unchanged page ------------------
    Case(
        "loc-typo-name",
        "locator_issue",
        "typo in the accessible name: Productz",
        "valid login shows the Products page",
        LOGIN + "  await expect(page.getByRole('heading', { name: 'Productz' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
    ),
    Case(
        "loc-wrong-role",
        "locator_issue",
        "Login is a button, the spec looks for a link",
        "valid login shows the Products page",
        "  await page.goto('/login');\n"
        "  await page.getByLabel('Username').fill('standard_user');\n"
        "  await page.getByLabel('Password').fill(demoPassword);\n"
        "  await page.getByRole('link', { name: 'Login' }).click();\n"
        "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
    ),
    Case(
        "loc-wrong-label",
        "locator_issue",
        "the field's label is Username, not User name",
        "valid login shows the Products page",
        "  await page.goto('/login');\n"
        "  await page.getByLabel('User name').fill('standard_user');\n"
        "  await page.getByLabel('Password').fill(demoPassword);\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n"
        "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
    ),
    # ---- test_data: the data does not exist / is not valid ----------------------------------
    Case(
        "data-unknown-user",
        "test_data",
        "the user standard-user does not exist (standard_user does)",
        "valid login shows the Products page",
        "  await page.goto('/login');\n"
        "  await page.getByLabel('Username').fill('standard-user');\n"
        "  await page.getByLabel('Password').fill(demoPassword);\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n"
        "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
        test_data=("user: standard_user", "password: the demo password"),
    ),
    Case(
        "data-wrong-password",
        "test_data",
        "a hard-coded password that is not the demo password",
        "valid login shows the Products page",
        "  await page.goto('/login');\n"
        "  await page.getByLabel('Username').fill('standard_user');\n"
        "  await page.getByLabel('Password').fill('secret_sauce');\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n"
        "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
        fixtures="page",
        test_data=("user: standard_user", "password: the demo password"),
    ),
    # ---- script_logic: the spec checks something the scenario doesn't say -------------------
    Case(
        "logic-products-url",
        "script_logic",
        "the spec invented a /products URL; the app uses /inventory (Step 7 end-to-end run)",
        "Correct credentials show Products page",
        LOGIN
        + "  await expect(page).toHaveURL(/\\/products/);\n"
        + "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
    ),
    Case(
        "logic-assert-before-click",
        "script_logic",
        "the spec checks the Products page before clicking Login",
        "valid login shows the Products page",
        "  await page.goto('/login');\n"
        "  await page.getByLabel('Username').fill('standard_user');\n"
        "  await page.getByLabel('Password').fill(demoPassword);\n"
        "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
    ),
    # ---- timing: the page is slow; the element appears later ---------------------------------
    Case(
        "timing-slow-inventory",
        "timing",
        "/inventory answers after 35 s; the test times out at 30 s while the click waits",
        "valid login shows the Products page",
        LOGIN + "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
        bugs="slow_inventory",
    ),
    # ---- environment: nothing is listening --------------------------------------------------
    Case(
        "env-unreachable",
        "environment",
        "the test's base URL points at a port where nothing listens (59999)",
        "valid login shows the Products page",
        LOGIN + "  await expect(page.getByRole('heading', { name: 'Products' })).toBeVisible();\n",
        LOGIN_STEPS,
        ("the Products page is shown",),
        before="test.use({ baseURL: 'http://127.0.0.1:59999' });\n\n",
    ),
)


def record(case: Case, settings: Settings) -> str:
    folder = run_dir(settings, case.name)
    shutil.rmtree(folder, ignore_errors=True)
    script = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=case.spec())
    write_scripts(folder, [script])
    case_settings = settings.model_copy(
        update={"target_bugs": case.bugs, "target_ui_variant": case.ui_variant}
    )
    out = run_playwright(folder, case_settings)
    if out.report is None:
        return f"no report (exit {out.exit_code}): {out.stderr_tail}"
    (outcome,) = parse_report(out.report, folder)
    if outcome.status not in {"failed", "timedOut"}:
        return f"expected a failure, got {outcome.status}"

    target = OUT / case.name
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    if outcome.error_context:
        shutil.copyfile(folder / outcome.error_context, target / "error-context.md")
    stored = outcome.model_copy(
        update={
            "error_context": "error-context.md" if outcome.error_context else None,
            "trace": None,  # large binaries stay in the sandbox
            "screenshot": None,
        }
    )
    meta = {
        "label": case.label,
        "why": case.why,
        "target_bugs": case.bugs,
        "ui_variant": case.ui_variant,
        "scenario": case.scenario().model_dump(mode="json"),
    }
    (target / "case.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (target / "spec.ts").write_text(script.code, encoding="utf-8")
    (target / "outcome.json").write_text(stored.model_dump_json(indent=2) + "\n", "utf-8")
    shutil.rmtree(folder, ignore_errors=True)  # its specs break the gate's rules on purpose
    first = (outcome.error or "").splitlines()[0] if outcome.error else ""
    return f"{outcome.status}: {first}"


def main(prefixes: list[str]) -> int:
    target = json.loads((PROJECT_ROOT / "target_app" / "target.json").read_text("utf-8"))
    settings = Settings(**target, sandbox_dir=SANDBOX_ROOT / "recording")
    settings.sandbox_dir.mkdir(parents=True, exist_ok=True)
    chosen = [c for c in CASES if not prefixes or c.name.startswith(tuple(prefixes))]
    failed = 0
    for case in chosen:
        result = record(case, settings)
        ok = result.startswith(("failed", "timedOut"))
        failed += not ok
        print(f"{'OK ' if ok else 'ERR'} {case.name:<26} {case.label:<14} {result}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
