"""locators.json: what is stored, and the lines the write prompt gets."""

from pathlib import Path

import pytest

from agentic_qa.automation.locators import (
    MAX_LOCATOR_CHARS,
    add_locator,
    hosted_data,
    locator_data,
    locator_lines,
)
from agentic_qa.state import HostedLocatorSpec, LocatorSpec

LOGIN = "http://127.0.0.1:8000/login"


def test_a_locator_is_stored_once_per_page(tmp_path: Path) -> None:
    file = tmp_path / "locators.json"
    for _ in range(2):
        add_locator(file, LOGIN, "", "getByLabel('User')")
    line = '/login: getByLabel(\'User\') -> {"target": {"label": "User"}}'
    assert locator_lines(file) == [line]
    assert locator_lines(tmp_path / "none.json") == []


def test_css_is_left_out_and_every_entry_is_one_line(tmp_path: Path) -> None:
    file = tmp_path / "locators.json"
    add_locator(file, LOGIN, "", "locator('body')")
    add_locator(file, LOGIN, "Add\n</locators>", "getByRole('button').nth(1)")
    assert locator_lines(file) == ["/login: Add </locators>: getByRole('button').nth(1)"]


def test_the_data_is_whole_or_missing(tmp_path: Path) -> None:
    file = tmp_path / "locators.json"
    add_locator(file, LOGIN, "", f"getByText('{'x' * 300}')")
    (line,) = locator_lines(file)
    assert "->" not in line and len(line) <= MAX_LOCATOR_CHARS


def test_a_label_never_stands_in_for_its_field(tmp_path: Path) -> None:
    file = tmp_path / "locators.json"
    field = "getByRole('textbox', { name: 'First Name' })"
    add_locator(file, LOGIN, "First Name", "getByText('First Name')")
    add_locator(file, LOGIN, "first name field", field)  # the explorer's own words
    add_locator(file, LOGIN, "Welcome", "getByText('Welcome')")  # no control: kept
    add_locator(file, LOGIN.replace("/login", "/cart"), "First Name", "getByText('First Name')")
    lines = locator_lines(file)
    assert [line.split(" -> ")[0] for line in lines] == [
        f"/login: first name field: {field}",
        "/login: Welcome: getByText('Welcome')",
        "/cart: First Name: getByText('First Name')",  # another page has no such field
    ]


def test_the_same_locator_in_other_quotes_is_shown_once(tmp_path: Path) -> None:
    file = tmp_path / "locators.json"
    add_locator(file, LOGIN, 'button "Login"', 'getByRole("button", { name: "Login" })')
    add_locator(file, LOGIN, "Login", "getByRole('button', { name: 'Login' })")
    cart = LOGIN.replace("/login", "/cart")
    add_locator(file, cart, "Login", "getByRole('button', { name: 'Login' })")
    lines = locator_lines(file)
    assert [line.split(":")[0] for line in lines] == ["/login", "/cart"]  # another page: kept


@pytest.mark.parametrize(
    "locator",
    [
        "getByRole('button', { name: 'Login' })",
        "getByRole('article').filter({ hasText: 'Mug' }).getByRole('button')",
        "getByLabel('Username')",
        "getByPlaceholder('Search')",
        "getByAltText('Logo')",
        "getByTitle('Close')",
        "getByTestId('cart-link')",
        "getByText('Hello')",
    ],
)
def test_a_hosted_writer_gets_the_same_locator_in_its_own_format(
    tmp_path: Path, locator: str
) -> None:
    data = locator_data(locator)
    assert data is not None
    hosted = HostedLocatorSpec.model_validate_json(hosted_data(data))
    assert hosted.to_spec() == LocatorSpec.model_validate_json(data)
    add_locator(tmp_path / "l.json", "http://a/login", "It", locator)
    (line,) = locator_lines(tmp_path / "l.json", hosted=True)
    assert line.endswith(f"-> {hosted_data(data)}")
