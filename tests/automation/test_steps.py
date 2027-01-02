"""Tool-call trace -> proven steps. Results recorded from @playwright/mcp 0.0.86 (2026-12-12)."""

from agentic_qa.automation.steps import MAX_STEPS, proven_steps, ran_code
from agentic_qa.state import ToolCall

ORIGIN = "http://127.0.0.1:8000"


def _call(name: str, code: str, url: str = "") -> ToolCall:
    page = f"\n### Page\n- Page URL: {ORIGIN}{url}" if url else ""
    result = f"### Ran Playwright code\n```js\n{code}\n```{page}"
    return ToolCall(
        name=f"browser_{name}", args="{}", result_excerpt=result[:500], code=ran_code(result)
    )


def test_a_login_and_a_sort() -> None:
    fill = (
        "await page.getByRole('textbox', { name: 'Username' }).fill('standard_user');\n"
        "await page.getByRole('textbox', { name: 'Password' }).fill('{{secret:standard}}');"
    )
    enter = "// Press Enter\nawait page.keyboard.press('Enter');"
    apply = "await page.getByRole('button', { name: 'Apply sort' }).click();"
    calls = [
        _call("navigate", f"await page.goto('{ORIGIN}/login');", "/login"),
        _call("fill_form", fill),  # its result has no page section
        _call("press_key", enter, "/inventory"),
        _call("select_option", "await page.getByLabel('Sort by').selectOption('A');", "/inventory"),
        _call("click", apply, "/inventory?sort=a"),
    ]
    assert proven_steps(calls) == [
        f"/login: goto('{ORIGIN}/login')",
        "/login: getByRole('textbox', { name: 'Username' }).fill('standard_user')",
        "/login: getByRole('textbox', { name: 'Password' }).fill('{{secret:standard}}')",
        "/login: keyboard.press('Enter') (then on /inventory)",
        "/inventory: getByLabel('Sort by').selectOption('A')",
        "/inventory: getByRole('button', { name: 'Apply sort' }).click() "
        "(then on /inventory?sort=a)",
    ]


def test_checks_waits_and_failed_calls_are_no_steps() -> None:
    error = "### Error\nError: Ref e9 not found in the current page snapshot."
    failed = ToolCall(name="browser_click", args="{}", result_excerpt=error, code=ran_code(error))
    check = _call("verify_text_visible", "await expect(page.getByText('a')).toBeVisible();")
    assert proven_steps([failed, check, _call("close", "await browser.close();")]) == []


def test_the_list_is_capped() -> None:
    assert len(proven_steps([_call("click", "await page.x().click();")] * 99)) == MAX_STEPS
