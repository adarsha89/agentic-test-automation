"""D99 test data: SHOP-11's sort page. Errors and snapshots recorded on Playwright 1.65.2 and
ShopFlow, 2026-12-12."""

from agentic_qa.automation.pages import to_generated
from agentic_qa.state import GeneratedScript, PageModel, TestOutcome
from tests.data.healing import LOGIN

INVENTORY = PageModel.model_validate(
    {
        "name": "InventoryPage",
        "url_path": "/inventory",
        "elements": [
            {
                "name": "sortBy",
                "locator": {"target": {"role": "combobox", "name": "Sort by"}},
                "meaning": "chooses the sort order",
            },
            {
                "name": "applySort",
                "locator": {"target": {"role": "button", "name": "Apply sort"}},
                "meaning": "applies the sort order",
            },
        ],
        "actions": [
            {
                "name": "selectSort",
                "params": ["option"],
                "steps": [
                    {"element": "sortBy", "op": "select_option", "arg": "option"},
                    {"element": "applySort", "op": "click"},
                ],
            }
        ],
    }
)
SORT_PAGES = tuple(to_generated([LOGIN, INVENTORY]))
LABELS = ["Name (A to Z)", "Name (Z to A)", "Price (low to high)", "Price (high to low)"]


def spec(body: str) -> GeneratedScript:
    """The body starts at line 7."""
    code = f"""import {{ expect, test }} from './fixtures';

test('SC-6: the box shows the option', async ({{ page, loginPage, inventoryPage, credentials }}) => {{
  await loginPage.goto();
  await loginPage.login(credentials.standard.username, credentials.standard.password);
  await inventoryPage.goto();
{body}}});
"""  # noqa: E501
    return GeneratedScript(path="sc-6.spec.ts", scenario_ids=("SC-6",), code=code)


def combobox(selected: str, labels: list[str] = LABELS) -> str:
    lines = [f'  - option "{o}"' + (" [selected]" if o == selected else "") for o in labels]
    return '```yaml\n- combobox "Sort by":\n' + "\n".join(lines) + "\n```\n"


def mismatch(line: int, expected: str, received: str) -> TestOutcome:
    return TestOutcome(
        test_id="SC-6",
        title="SC-6: the box shows the option",
        status="failed",
        duration_ms=5400,
        error=(
            "Error: expect(locator).toHaveValue(expected) failed\n\n"
            "Locator:  getByRole('combobox', { name: 'Sort by', exact: true })\n"
            f'Expected: "{expected}"\nReceived: "{received}"\nTimeout:  5000ms\n'
        ),
        error_location=f"sc-6.spec.ts:{line}",
        error_context="error-context.md",
        failure_url="http://127.0.0.1:50225/inventory?sort=name_desc",
    )
