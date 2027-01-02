"""SHOP-15, 2026-12-24: the writer made up a password, and every check passed."""

import pytest

from agentic_qa.automation.logins import typed_passwords
from agentic_qa.state import PageModel


def _page(name: str, path: str, action: str) -> PageModel:
    def field(n: str) -> dict[str, object]:
        return {"name": n, "locator": {"target": {"label": n}}}

    return PageModel.model_validate(
        {
            "name": name,
            "url_path": path,
            "elements": [field("username"), field("password")],
            "actions": [
                {
                    "name": action,
                    "params": ["user", "secret"],
                    "steps": [
                        {"element": "username", "op": "fill", "arg": "user"},
                        {"element": "password", "op": "fill", "arg": "secret"},
                    ],
                }
            ],
        }
    )


LOGIN = _page("LoginPage", "/login", "login")


@pytest.mark.parametrize(
    ("code", "typed"),
    [
        ("await loginPage.login('standard_user', 'secret_sauce');", True),
        ('await loginPage.login(\n  "a, (b", `x`,\n);', True),
        ("const pw: string = 'x';\nawait loginPage.login('a', pw);", True),
        (
            "await loginPage.login(credentials.standard.username, credentials.standard.password);",
            False,
        ),
        ("await loginPage.login(credentials.a.username, credentials.a.password);", False),
        ("const { password } = credentials.a;\nawait loginPage.login('a', password);", False),
        ("await otherPage.login('a', 'b');", False),
        ("await loginPage.login('a'", False),  # cut off: tsc's business
    ],
)
def test_a_password_typed_into_a_login(code: str, typed: bool) -> None:
    assert bool(typed_passwords(code, [LOGIN])) is typed


def test_the_line_is_the_calls() -> None:
    code = "// SC-1\n\nawait loginPage.login('a', 'b');"
    assert typed_passwords(code, [LOGIN]) == [(3, "loginPage.login(...)")]


def test_a_password_to_sign_up_with_is_test_data() -> None:
    page = _page("RegisterPage", "/register", "register")
    assert typed_passwords("await registerPage.register('a', 'b');", [page]) == []
