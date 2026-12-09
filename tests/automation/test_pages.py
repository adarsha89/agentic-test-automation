"""Page objects as data -> TypeScript (pure). The printed-form cases are Playwright 1.65.2's
own error lines, recorded 2026-12-08: Step 9 matches failures to elements with them."""

from typing import Any

import pytest
from pydantic import ValidationError

from agentic_qa.automation.pages import (
    page_problems,
    pages_json,
    render_fixtures,
    render_locator,
    render_page,
    ts_string,
)
from agentic_qa.state import Locator, LocatorSpec, PageModel
from tests.data.generated_specs import LOGIN_PAGE_DATA, PAGE_MODELS, PRODUCTS_PAGE_DATA
from tests.fakes import LOGIN_PAGE, PRODUCTS_PAGE


def _spec(**target: Any) -> LocatorSpec:
    return LocatorSpec(target=Locator(**target))


# ---- render_locator(spec, "") == Playwright's printed form ----------------------------------

PRINTED: list[tuple[LocatorSpec, str]] = [
    (
        _spec(role="button", name="Login"),
        "getByRole('button', { name: 'Login', exact: true })",
    ),
    (
        _spec(role="button", name="Go", exact=False),
        "getByRole('button', { name: 'Go' })",
    ),
    (_spec(role="article"), "getByRole('article')"),
    (_spec(label="Username"), "getByLabel('Username', { exact: true })"),
    (_spec(text="It's 1"), "getByText('It\\'s 1', { exact: true })"),
    (_spec(text='a\\b "q"'), "getByText('a\\\\b \"q\"', { exact: true })"),
    (_spec(placeholder="Search"), "getByPlaceholder('Search', { exact: true })"),
    (_spec(alt_text="Mug"), "getByAltText('Mug', { exact: true })"),
    (_spec(title="Close"), "getByTitle('Close', { exact: true })"),
    (_spec(test_id="cart-badge"), "getByTestId('cart-badge')"),
    (
        LocatorSpec(
            within=Locator(role="article"),
            within_has=Locator(role="heading", name="Coffee Mug"),
            target=Locator(role="button", name="Add to basket"),
        ),
        "getByRole('article').filter({ has: getByRole('heading', { name: 'Coffee Mug', "
        "exact: true }) }).getByRole('button', { name: 'Add to basket', exact: true })",
    ),
    (
        LocatorSpec(
            within=Locator(role="article"),
            within_has_text="Mug",
            target=Locator(role="button", name="Add"),
            has_text="Add",
        ),
        "getByRole('article').filter({ hasText: 'Mug' }).getByRole('button', { name: 'Add', "
        "exact: true }).filter({ hasText: 'Add' })",
    ),
]  # fmt: skip


@pytest.mark.parametrize(("spec", "printed"), PRINTED)
def test_receiverless_rendering_is_playwrights_printed_form(
    spec: LocatorSpec, printed: str
) -> None:
    assert render_locator(spec, "") == printed


def test_the_receiver_goes_on_every_top_level_call() -> None:
    spec = PRINTED[10][0]
    assert render_locator(spec) == (
        "page.getByRole('article').filter({ has: page.getByRole('heading', "
        "{ name: 'Coffee Mug', exact: true }) }).getByRole('button', "
        "{ name: 'Add to basket', exact: true })"
    )


def test_ts_string_refuses_control_characters() -> None:
    with pytest.raises(ValueError, match="control character"):
        ts_string("a\nb")


# ---- render_page / render_fixtures -----------------------------------------------------------


def test_render_page_one_element_per_line_and_no_assertions() -> None:
    code = render_page(PAGE_MODELS[0])
    assert code.startswith("// Generated from pages.json")
    assert "import type { Locator, Page } from '@playwright/test';" in code
    assert "    this.signIn = page.getByRole('button', { name: 'Login', exact: true });\n" in code
    assert "    this.error = page.getByRole('alert');\n" in code
    assert "    await this.page.goto('/login');\n" in code
    assert (
        "  async login(username: string, password: string): Promise<void> {\n"
        "    await this.username.fill(username);\n"
        "    await this.password.fill(password);\n"
        "    await this.signIn.click();\n"
        "  }\n"
    ) in code
    assert "expect" not in code


def test_render_fixtures_one_fixture_per_page() -> None:
    code = render_fixtures(PAGE_MODELS, "../../e2e/fixtures")
    assert "import { test as base } from '../../e2e/fixtures';" in code
    assert "import { LoginPage } from './pages/login.page';" in code
    assert "base.extend<{ loginPage: LoginPage; productsPage: ProductsPage }>" in code
    assert "    await use(new ProductsPage(page));\n" in code
    assert code.endswith("export { expect } from '../../e2e/fixtures';\n")


def test_no_pages_is_the_plain_re_export() -> None:
    assert render_fixtures([], "../x") == "export { expect, test } from '../x';\n"


def test_pages_json_round_trips() -> None:
    import json

    data = json.loads(pages_json(PAGE_MODELS))
    assert [PageModel.model_validate(p) for p in data] == PAGE_MODELS


def test_file_and_fixture_names_come_from_the_class_name() -> None:
    model = PageModel.model_validate({**LOGIN_PAGE_DATA, "name": "ProductDetailsPage"})
    assert (model.path, model.fixture) == ("pages/product-details.page.ts", "productDetailsPage")


# ---- grounding (code checks the model's data against what it saw) --------------------------


def test_grounded_pages_have_no_problems() -> None:
    assert page_problems(PAGE_MODELS, [LOGIN_PAGE, PRODUCTS_PAGE]) == []


def test_a_string_no_snapshot_shows_is_a_problem() -> None:
    problems = page_problems(PAGE_MODELS, [LOGIN_PAGE])
    assert problems == [
        "ProductsPage.heading: 'Products' is not on any page you saw; copy names exactly "
        "from the snapshots",
        "ProductsPage.addCoffeeMug: 'Add Coffee Mug to cart' is not on any page you saw; "
        "copy names exactly from the snapshots",
        "ProductsPage.addCoffeeMug: 'Coffee Mug' is not on any page you saw; copy names "
        "exactly from the snapshots",
    ]


def test_test_ids_are_not_grounded_against_snapshots() -> None:
    data = {
        **PRODUCTS_PAGE_DATA,
        "elements": [
            {
                "name": "cartBadge",
                "meaning": "cart counter",
                "locator": {"target": {"test_id": "cart-badge"}},
            }
        ],
    }
    assert page_problems([PageModel.model_validate(data)], [LOGIN_PAGE]) == []


def test_duplicate_pages_are_a_problem() -> None:
    assert page_problems([PAGE_MODELS[0], PAGE_MODELS[0]], [LOGIN_PAGE]) == [
        "page objects listed twice: LoginPage"
    ]


# ---- PageModel validation ---------------------------------------------------------------------


def _login(**changes: Any) -> dict[str, Any]:
    return {**LOGIN_PAGE_DATA, **changes}


def _action(*steps: dict[str, Any], params: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    return [{"name": "act", "params": list(params), "steps": list(steps)}]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_login(name="Login"), "pattern"),
        (_login(url_path="http://x/login"), "pattern"),
        (_login(elements=[*LOGIN_PAGE_DATA["elements"], LOGIN_PAGE_DATA["elements"][0]]), "twice"),
        (_login(actions=[{**LOGIN_PAGE_DATA["actions"][0], "name": "heading"}]), "twice"),
        (_login(actions=_action({"element": "nope", "op": "click"})), "unknown element"),
        (_login(actions=_action({"element": "username", "op": "fill"})), "needs an arg"),
        (
            _login(
                actions=_action({"element": "signIn", "op": "click", "arg": "x"}, params=("x",))
            ),
            "takes no arg",
        ),
        (
            _login(actions=_action({"element": "username", "op": "fill", "arg": "x"})),
            "not a parameter",
        ),
        (_login(actions=_action({"element": "signIn", "op": "click"}, params=("x",))), "unused"),
        (
            _login(elements=[{**LOGIN_PAGE_DATA["elements"][0], "name": "page"}], actions=[]),
            "reserved",
        ),
    ],
)  # fmt: skip
def test_page_model_rejects(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        PageModel.model_validate(data)


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ({}, "exactly one of"),
        ({"label": "x", "text": "y"}, "exactly one of"),
        ({"name": "x"}, "exactly one of"),
        ({"label": "x", "name": "y"}, "name goes with role only"),
        ({"css": "#x"}, "Extra inputs"),  # D52: no css/xpath
        ({"text": "a\nb"}, "pattern"),  # no control characters
        ({"role": "not-a-role"}, "role"),
    ],
)
def test_locator_rejects(target: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Locator.model_validate(target)


def test_strategy_and_value_are_derived() -> None:
    assert (Locator(role="button", name="Go").strategy, Locator(role="button").value) == (
        "role",
        None,
    )
    assert (Locator(test_id="x").strategy, Locator(test_id="x").value) == ("test_id", "x")


def test_filters_need_a_container() -> None:
    with pytest.raises(ValidationError, match="need a within container"):
        LocatorSpec.model_validate({"target": {"text": "x"}, "within_has_text": "y"})
