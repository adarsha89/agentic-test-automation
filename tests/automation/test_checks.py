"""Verify answers -> facts. The result texts are @playwright/mcp 0.0.86's own."""

import json
from typing import Any

import pytest

from agentic_qa.automation.checks import MAX_CHECKS, observed_checks
from agentic_qa.state import ToolCall

DONE = "### Result\nDone\n### Ran Playwright code\n```js\nawait expect(x).toBeVisible();\n```"


def _call(name: str, result: str, **args: Any) -> ToolCall:
    return ToolCall(name=f"browser_{name}", args=json.dumps(args), result_excerpt=result)


def _page(path: str) -> ToolCall:
    return _call("navigate", f"### Page\n- Page URL: http://127.0.0.1:8000{path}")


def _value(value: str, result: str, type: str = "combobox") -> ToolCall:
    return _call("verify_value", result, type=type, element="Sort by", target="e3", value=value)


OTHER = '### Error\nExpected value "Name (Z to A)", but got "name_desc"'
SELECT = _call("select_option", "### Ran Playwright code", target="e3", values=["Name (Z to A)"])


def test_a_wrong_guess_gives_the_real_value() -> None:
    assert observed_checks([_page("/?sort=x"), SELECT, _value("Name (Z to A)", OTHER)]) == [
        '/: "Sort by" (combobox) has value "name_desc", not "Name (Z to A)" '
        '(after selecting "Name (Z to A)")'
    ]


def test_a_right_value_and_visibility() -> None:
    calls = [
        _page("/cart"),
        _value("name_desc", DONE),
        _call("verify_element_visible", DONE, role="button", accessibleName="Checkout"),
        _call("verify_text_visible", "### Error\nText not found", text="Empty"),
    ]
    assert observed_checks(calls) == [
        '/cart: "Sort by" (combobox) has value "name_desc"',
        '/cart: button "Checkout" is visible',
        '/cart: text "Empty" was not found',
    ]


def test_a_list_and_a_locator() -> None:
    calls = [
        _page("/cart"),
        _call("verify_list_visible", DONE, element="Items", target="e1", items=["Mug", "Cap"]),
        _call(
            "verify_list_visible",
            '### Error\nItem "Ring" not found',
            element="Items",
            target="e1",
            items=["Mug", "Ring"],
        ),
        _call("generate_locator", "### Result\ngetByTestId('total')", element="Sum", target="e2"),
        _call("generate_locator", "### Error\nRef e9 not found", element="x", target="e9"),
    ]
    assert observed_checks(calls) == [
        '/cart: list "Items" shows "Mug", "Cap" (any order)',
        '/cart: list "Items" does not show "Ring"',
        "/cart: Playwright finds \"Sum\" with getByTestId('total')",
    ]


def test_another_page_forgets_the_selection() -> None:
    lines = observed_checks([_page("/"), SELECT, _page("/cart"), _value("1", DONE)])
    assert lines == ['/cart: "Sort by" (combobox) has value "1"']


@pytest.mark.parametrize(
    "call",
    [
        _value("x", "blocked: target 'sort' is not a ref."),
        _value("x", "### Error\nRef e3 not found in the current page snapshot."),
        _value("x", '### Error\nExpected value "x", but got "{{secret:standard}}"', "textbox"),
        _value("{{secret:standard}}", DONE, "textbox"),
        _call("click", DONE, target="e3"),
    ],
)
def test_no_answer_or_a_password_gives_no_fact(call: ToolCall) -> None:
    assert observed_checks([call]) == []


def test_repeats_are_dropped_and_the_list_is_capped() -> None:
    assert len(observed_checks([_value("a", DONE)] * 3)) == 1
    assert len(observed_checks([_value(str(i), DONE) for i in range(50)])) == MAX_CHECKS


def test_page_text_stays_on_one_line() -> None:
    [line] = observed_checks([_call("verify_text_visible", DONE, text='a\n"b"')])
    assert line == '?: text "a\\n\\"b\\"" is visible'
