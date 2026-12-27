"""Page objects of several writers -> one set: what is the same is kept once, what clashes is
renamed, and every spec follows."""

from typing import Any

import pytest

from agentic_qa.automation.merge import merge_drafts
from agentic_qa.state import PageModel


def page(name: str, path: str, elements: dict[str, dict[str, Any]], *actions: Any) -> PageModel:
    return PageModel.model_validate(
        {
            "name": name,
            "url_path": path,
            "elements": [{"name": n, "locator": {"target": t}} for n, t in elements.items()],
            "actions": list(actions),
        }
    )


def click(name: str, element: str) -> dict[str, Any]:
    return {"name": name, "steps": [{"element": element, "op": "click"}]}


def fill(name: str, element: str, param: str) -> dict[str, Any]:
    step = {"element": element, "op": "fill", "arg": param}
    return {"name": name, "params": [param], "steps": [step]}


USER, LOGIN = {"label": "Username"}, {"role": "button", "name": "Login"}


def test_the_same_page_is_kept_once_with_what_each_test_adds() -> None:
    first = page("LoginPage", "/login", {"username": USER})
    second = page("LoginPage", "/login", {"username": USER, "signIn": LOGIN})
    codes, pages, renamed = merge_drafts(
        [("loginPage.username;", [first]), ("loginPage.signIn;", [second])]
    )
    assert codes == ["loginPage.username;", "loginPage.signIn;"] and renamed == []
    assert [e.name for e in pages[0].elements] == ["username", "signIn"] and len(pages) == 1


def test_another_name_for_the_same_thing_follows_the_first() -> None:
    first = page("LoginPage", "/login", {"user": USER}, fill("typeUser", "user", "name"))
    second = page("SignInPage", "/login/", {"field": USER}, fill("enter", "field", "value"))
    code = "async ({ page, signInPage }) => { await signInPage.enter('a'); signInPage.field; }"
    codes, pages, renamed = merge_drafts([("", [first]), (code, [second])])
    assert codes[1] == (
        "async ({ page, loginPage }) => { await loginPage.typeUser('a'); loginPage.user; }"
    )
    assert pages == [first]
    assert "SignInPage->LoginPage" in renamed


def test_the_same_name_for_another_thing_gets_a_number() -> None:
    first = page("CartPage", "/cart", {"button": LOGIN}, click("go", "button"))
    other = {"role": "button", "name": "Remove"}
    second = page("CartPage", "/cart", {"button": other, "go": USER}, click("remove", "button"))
    codes, pages, _ = merge_drafts(
        [("", [first]), ("cartPage.button; cartPage.go; cartPage.remove();", [second])]
    )
    assert codes[1] == "cartPage.button2; cartPage.go2; cartPage.remove();"
    assert [a.name for a in pages[0].actions] == ["go", "remove"]
    assert pages[0].actions[1].steps[0].element == "button2"


def test_names_that_swap_are_not_renamed_twice() -> None:
    first = page("CartPage", "/cart", {"a": USER, "b": LOGIN})
    second = page("CartPage", "/cart", {"a": LOGIN, "b": USER})
    codes, pages, _ = merge_drafts([("", [first]), ("cartPage.a; cartPage.b;", [second])])
    assert codes[1] == "cartPage.b; cartPage.a;" and pages == [first]


def shown(path: str, *lines: str, end: str = "\n```") -> str:
    listed = "\n".join(f"- {line}" for line in lines)
    return (
        f"### Page\n- Page URL: http://127.0.0.1:8000{path}\n### Snapshot\n```yaml\n{listed}{end}"
    )


LOOSE = LOGIN | {"exact": False}
LOGIN_SHOWN = shown("/login", 'textbox "Username" [ref=e1]', 'button "Login" [ref=e2]')


@pytest.mark.parametrize(("old", "new"), [(LOOSE, LOGIN), (LOGIN, LOOSE)])
def test_exact_or_not_is_the_same_element_when_every_snapshot_says_so(
    old: dict[str, Any], new: dict[str, Any]
) -> None:
    """SHOP-15 (2026-12-27): checkoutLink2, and login2 for the action that used the copies."""
    first = page("LoginPage", "/login", {"loginButton": old}, click("login", "loginButton"))
    second = page("LoginPage", "/login", {"loginButton": new}, click("login", "loginButton"))
    code = "loginPage.login(); loginPage.loginButton;"
    codes, pages, renamed = merge_drafts([("", [first]), (code, [second])], [LOGIN_SHOWN])
    assert codes[1] == code and renamed == []
    assert pages == [first]  # the suite's own spelling stays


@pytest.mark.parametrize(
    "snapshots",
    [
        [],  # nothing to tell from
        [shown("/other", 'button "Login"')],  # another page
        [shown("/login", 'link "Login"')],  # never seen as a button
        [LOGIN_SHOWN, shown("/login", 'button "Login 1"')],  # as "Cart" became "Cart 1"
        [shown("/login", 'button "Login"', 'button "Login with a key"')],  # loose finds two
        [shown("/login", 'button "Login"', 'button "Login"')],  # and so does exact
        [shown("/login", 'button "Login"', end="\n… (cut)")],  # the rest is unknown
    ],
)
def test_exact_or_not_stays_two_elements_when_they_may_differ(snapshots: list[str]) -> None:
    first = page("LoginPage", "/login", {"loginButton": LOOSE})
    second = page("LoginPage", "/login", {"loginButton": LOGIN})
    codes, pages, _ = merge_drafts([("", [first]), ("loginPage.loginButton;", [second])], snapshots)
    assert codes[1] == "loginPage.loginButton2;"
    assert [e.name for e in pages[0].elements] == ["loginButton", "loginButton2"]


def test_the_same_class_for_another_page_gets_a_number() -> None:
    first = page("DetailsPage", "/orders", {"a": USER})
    second = page("DetailsPage", "/products", {"a": USER})
    codes, pages, _ = merge_drafts([("", [first]), ("detailsPage.a; x.detailsPage;", [second])])
    assert [p.name for p in pages] == ["DetailsPage", "Details2Page"]
    assert codes[1] == "details2Page.a; x.detailsPage;"


def test_two_pages_of_one_test_stay_two_fixtures() -> None:
    a, b = page("APage", "/x", {"a": USER}), page("BPage", "/x", {"b": LOGIN})
    codes, pages, _ = merge_drafts([("", [a]), ("({ aPage, bPage })", [a, b])])
    assert codes[1] == "({ aPage, bPage })" and len(pages) == 2


def test_a_page_object_never_outgrows_its_limit() -> None:
    first = page("BigPage", "/x", {f"a{i}": {"text": f"A{i}"} for i in range(20)})
    second = page("BigPage", "/x", {f"b{i}": {"text": f"B{i}"} for i in range(20)})
    codes, pages, _ = merge_drafts([("bigPage.a1;", [first]), ("bigPage.b1;", [second])])
    assert [len(p.elements) for p in pages] == [20, 20]
    assert codes == ["bigPage.a1;", "big2Page.b1;"]
