"""Page objects as data -> TypeScript (pure). The printed-form cases are Playwright 1.65.2's
own error lines, recorded 2026-12-08: Step 9 matches failures to elements with them."""

from typing import Any

import pytest
from pydantic import ValidationError

from agentic_qa.automation.pages import (
    page_problems,
    pages_json,
    prune_unused,
    render_fixtures,
    render_locator,
    render_page,
    snapshot_elements,
    snapshot_path,
    suggest,
    ts_string,
)
from agentic_qa.state import (
    HostedPageModel,
    Locator,
    LocatorSpec,
    OllamaPageModel,
    PageModel,
)
from tests.data.generated_specs import (
    LOGIN_PAGE_DATA,
    PAGE_MODELS,
    PRODUCTS_PAGE_DATA,
    hosted_draft,
)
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
    no_page = "; you saw no snapshot of /inventory, so use only elements from the pages you saw"
    assert problems == [
        "ProductsPage.heading: 'Products' is not on any page you saw; copy names exactly "
        f"from the snapshots{no_page}",
        "ProductsPage.addCoffeeMug: 'Add Coffee Mug to cart' is not on any page you saw; "
        f"copy names exactly from the snapshots{no_page}",
        "ProductsPage.addCoffeeMug: 'Coffee Mug' is not on any page you saw; copy names "
        f"exactly from the snapshots{no_page}",
    ]


def _login_with(**targets: dict[str, Any]) -> PageModel:
    """LOGIN_PAGE_DATA with some elements' targets replaced: username=..., signIn=..."""
    elements = [
        {**e, "locator": {"target": targets[e["name"]]}} if e["name"] in targets else e
        for e in LOGIN_PAGE_DATA["elements"]
    ]
    return PageModel.model_validate({**LOGIN_PAGE_DATA, "elements": elements})


def test_a_guessed_name_gets_what_the_page_shows_instead() -> None:
    # SHOP-17 (2026-12-10, Claude): "Sign in" for the button the page calls "Login"
    page = _login_with(signIn={"role": "button", "name": "Sign in"})
    assert page_problems([page], [LOGIN_PAGE]) == [
        "LoginPage.signIn: 'Sign in' is not on any page you saw; copy names exactly from the "
        'snapshots; on /login the page shows: button "Login"'
    ]


def test_a_near_miss_gets_the_closest_names_of_the_same_kind() -> None:
    page = _login_with(username={"label": "User name"})
    [problem] = page_problems([page], [LOGIN_PAGE])
    assert problem.endswith('on /login the page shows: textbox "Username"')


def test_suggestions_come_from_every_snapshot_of_the_page_newest_first() -> None:
    renamed = LOGIN_PAGE.replace('button "Login"', 'button "Log in"')
    page = _login_with(signIn={"role": "button", "name": "Sign in"})
    [problem] = page_problems([page], [renamed, LOGIN_PAGE])  # newest first
    assert problem.endswith('on /login the page shows: button "Log in", button "Login"')


# SHOP-17 (2026-12-10): exploration clicked "Add Baseball Cap to cart", so the newest
# /inventory snapshot shows "Remove ..." and only the older one shows the button to click.
AFTER_ADD = PRODUCTS_PAGE.replace(
    'button "Add Baseball Cap to cart"', 'button "Remove Baseball Cap from cart"'
)
ADD_CAP = PageModel.model_validate(
    {
        "name": "InventoryPage",
        "url_path": "/inventory",
        "elements": [
            {
                "name": "addBaseballCapToCart",
                "locator": {"target": {"role": "button", "name": "Add Baseball Cap to cart"}},
            }
        ],
    }
)


def test_a_name_from_an_earlier_state_of_the_page_passes_the_check() -> None:
    assert 'button "Add Baseball Cap to cart"' not in AFTER_ADD
    assert page_problems([ADD_CAP], [AFTER_ADD, PRODUCTS_PAGE]) == []  # newest first


def test_a_name_no_state_of_the_page_shows_still_fails_with_the_newest_state_first() -> None:
    typo = ADD_CAP.model_copy(
        update={
            "elements": (
                ADD_CAP.elements[0].model_copy(
                    update={
                        "locator": LocatorSpec(
                            target=Locator(role="button", name="Add Baseball Cap to Cart")
                        )
                    }
                ),
            )
        }
    )
    [problem] = page_problems([typo], [AFTER_ADD, PRODUCTS_PAGE])
    assert 'the page shows: button "Remove Baseball Cap from cart"' in problem  # newest state
    assert 'button "Add Baseball Cap to cart"' in problem  # the earlier state is offered too


def test_snapshot_elements_and_path() -> None:
    assert snapshot_path(LOGIN_PAGE) == "/login"
    assert snapshot_path("- Page URL: /cart/\n") == "/cart"
    assert snapshot_path("no url") is None
    assert snapshot_elements(LOGIN_PAGE) == [
        ("heading", "Login"),
        ("textbox", "Username"),
        ("textbox", "Password"),
        ("button", "Login"),
        ("text", "Username"),
        ("text", "Password"),
    ]


def test_a_name_with_a_colon_is_read() -> None:
    """Playwright quotes the whole line then. SHOP-15 SC-5 (2026-12-27): the heading was on no
    page, so a right test was refused."""
    page = """\
- 'heading "Checkout: your information" [level=1] [ref=e1]'
- 'link "Today''s offer: mugs" [ref=e2] [cursor=pointer]':
  - /url: /offers
- button "It's here" [ref=e3]
"""
    assert snapshot_elements(page) == [
        ("heading", "Checkout: your information"),
        ("link", "Today's offer: mugs"),
        ("button", "It's here"),
    ]


def test_suggest_falls_back_to_close_names_of_any_kind() -> None:
    assert suggest("Usernme", None, LOGIN_PAGE) == ['textbox "Username"', 'text "Username"']
    assert suggest("Checkout", frozenset({"link"}), LOGIN_PAGE) == []  # nothing alike


# ---- pruning: only what the specs use -----------------------------------------------------


def test_prune_keeps_what_the_specs_and_used_actions_need() -> None:
    sc1 = "await loginPage.login('u', p);\nawait expect(productsPage.heading).toBeVisible();"
    kept, dropped = prune_unused(PAGE_MODELS, [sc1])
    login, products = kept
    assert [e.name for e in login.elements] == ["username", "password", "signIn"]
    assert [a.name for a in login.actions] == ["login"]
    assert [e.name for e in products.elements] == ["heading"]
    assert dropped == ["LoginPage.heading", "LoginPage.error", "ProductsPage.addCoffeeMug"]


def test_prune_drops_an_unused_action_and_its_elements() -> None:
    kept, dropped = prune_unused(PAGE_MODELS[:1], ["await expect(loginPage.error).toBeVisible();"])
    assert [e.name for e in kept[0].elements] == ["error"] and kept[0].actions == ()
    assert dropped == [
        "LoginPage.login",
        "LoginPage.heading",
        "LoginPage.username",
        "LoginPage.password",
        "LoginPage.signIn",
    ]


def test_prune_drops_a_page_no_spec_names() -> None:
    kept, dropped = prune_unused(PAGE_MODELS, ["await loginPage.login('u', p);"])
    assert [p.name for p in kept] == ["LoginPage"]
    assert "ProductsPage" in dropped


def test_prune_keeps_a_page_used_only_for_goto_whole() -> None:
    kept, dropped = prune_unused(PAGE_MODELS[:1], ["await loginPage.goto();"])
    assert kept == PAGE_MODELS[:1] and dropped == []


def test_an_unneeded_invented_element_no_longer_fails_the_check() -> None:
    page = _login_with(heading={"role": "heading", "name": "Welcome back"})  # never used
    code = ["await loginPage.login('u', p);"]
    assert page_problems([page], [LOGIN_PAGE]) != []
    kept, _ = prune_unused([page], code)
    assert page_problems(kept, [LOGIN_PAGE]) == []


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
        (_login(actions=[LOGIN_PAGE_DATA["actions"][0]] * 2), "twice"),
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


# SHOP-20, 2026-12-11: an action meant to pick a fixed option used an arg it never listed in
# params, on both attempts; the bare "is not a parameter" didn't say how to fix it
def _sort_action(op: str, arg: str | None, params: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    step = {"element": "username", "op": op, **({"arg": arg} if arg else {})}
    return [{"name": "sortByPriceLowToHigh", "params": list(params), "steps": [step]}]


def test_an_arg_that_is_no_parameter_says_how_to_fix_it() -> None:
    with pytest.raises(ValidationError) as exc:
        PageModel.model_validate(_login(actions=_sort_action("select_option", "sortOption")))
    assert (
        "LoginPage.sortByPriceLowToHigh: 'sortOption' is not a parameter. An arg must be one "
        "of the action's params, and the spec passes the value. To pick a fixed option "
        "instead, replace arg with option and the label exactly as the snapshot lists it. "
        "Add 'sortOption' to params, for example sortByPriceLowToHigh(sortOption), and "
        "call loginPage.sortByPriceLowToHigh('<option label>') in the spec, with the value the "
        "scenario needs"
    ) in str(exc.value)


def test_the_fix_keeps_the_params_the_action_has() -> None:
    data = _login(actions=_sort_action("fill", "query", params=("label",)))
    with pytest.raises(
        ValidationError,
        match=r"sortByPriceLowToHigh\(label, query\), and call "
        r"loginPage.sortByPriceLowToHigh\(label, '<text>'\)",
    ):
        PageModel.model_validate(data)


def test_a_missing_arg_says_how_to_fix_it() -> None:
    with pytest.raises(
        ValidationError,
        match=r"select_option needs an option, the label exactly as the snapshot lists it, or "
        r"an arg, the name of one of the action's params. Add 'value' to params",
    ):
        PageModel.model_validate(_login(actions=_sort_action("select_option", None)))
    with pytest.raises(ValidationError, match=r"fill needs an arg, the name of one of the"):
        PageModel.model_validate(_login(actions=_sort_action("fill", None)))


# ---- D96: select_option may pick a fixed option, checked against the page ----------------

_SORT_SELECT = {
    "name": "sortSelect",
    "meaning": "the sort dropdown",
    "locator": {"target": {"role": "combobox", "name": "Sort by"}},
}
_APPLY = {
    "name": "applySort",
    "meaning": "applies the sort",
    "locator": {"target": {"role": "button", "name": "Apply sort"}},
}


def _sorting_data(option: str, **step: Any) -> dict[str, Any]:
    return {
        **PRODUCTS_PAGE_DATA,
        "elements": [*PRODUCTS_PAGE_DATA["elements"], _SORT_SELECT, _APPLY],
        "actions": [
            {
                "name": "sortByPriceLowToHigh",
                "steps": [
                    {"element": "sortSelect", "op": "select_option", "option": option, **step},
                    {"element": "applySort", "op": "click"},
                ],
            }
        ],
    }


def _products_sorting(option: str, **step: Any) -> PageModel:
    return PageModel.model_validate(_sorting_data(option, **step))


def test_a_fixed_option_is_rendered_as_a_string() -> None:
    code = render_page(_products_sorting("Price (low to high)"))
    assert (
        "  async sortByPriceLowToHigh(): Promise<void> {\n"
        "    await this.sortSelect.selectOption('Price (low to high)');\n"
        "    await this.applySort.click();\n"
    ) in code
    quoted = render_page(_products_sorting("Kid's 'pick'"))
    assert "selectOption('Kid\\'s \\'pick\\'')" in quoted  # escaped like any name


def test_a_fixed_option_the_page_lists_has_no_problem() -> None:
    assert page_problems([_products_sorting("Price (low to high)")], [PRODUCTS_PAGE]) == []


def test_an_option_the_page_does_not_list_names_the_options_it_does() -> None:
    page = _products_sorting("Price: low to high")
    assert page_problems([page], [PRODUCTS_PAGE]) == [
        "ProductsPage.sortByPriceLowToHigh: option 'Price: low to high' is not on any page you "
        "saw; copy the label exactly from the snapshot; on /inventory the page lists: option "
        "'Name (A to Z)', option 'Name (Z to A)', option 'Price (low to high)', option "
        "'Price (high to low)'"
    ]
    problems = page_problems([page], [LOGIN_PAGE])  # no snapshot of /inventory at all
    assert problems[-1].endswith("; no snapshot of /inventory lists any option")


def test_an_option_and_an_arg_are_exclusive() -> None:
    with pytest.raises(ValidationError, match="select_option takes an arg or an option, not"):
        _products_sorting("Price (low to high)", arg="x")


def test_only_select_option_takes_an_option() -> None:
    step = {"element": "username", "op": "click", "option": "x"}
    with pytest.raises(ValidationError, match="click takes no option; only select_option"):
        PageModel.model_validate(_login(actions=[{"name": "act", "steps": [step]}]))


def test_the_hosted_answer_format_keeps_the_option() -> None:
    page = hosted_draft({"pages": [_sorting_data("Price (low to high)")], "scripts": []})
    hosted = HostedPageModel.model_validate(page["pages"][0])
    (action,) = hosted.to_page().actions
    assert action.steps[0].option == "Price (low to high)"


# SHOP-17, 2026-12-10: Claude named a CartPage action `goto` on both attempts
_GOTO_ACTION = {"name": "goto", "steps": [{"element": "signIn", "op": "click"}]}


@pytest.mark.parametrize("model", [PageModel, OllamaPageModel, HostedPageModel])
def test_a_reserved_name_says_why_and_what_to_use_instead(model: type[Any]) -> None:
    data = _login(actions=[_GOTO_ACTION])
    if model is HostedPageModel:
        data = hosted_draft({"pages": [data], "scripts": []})["pages"][0]
    with pytest.raises(ValidationError, match="reserved names: goto") as caught:
        model.model_validate(data)
    text = str(caught.value)
    assert "goto is the built-in goto() that opens the page's url_path" in text
    assert "proceedToCheckout" in text


# SHOP-17, 2026-12-09: qwen2.5 named the Finish button and the action that clicks it `finish`.
OVERVIEW_CLASH: dict[str, Any] = {
    "name": "CheckoutOverviewPage",
    "url_path": "/checkout/overview",
    "elements": [
        {"name": "total", "locator": {"target": {"test_id": "total"}}},
        {"name": "finish", "locator": {"target": {"role": "button", "name": "Finish"}}},
    ],
    "actions": [{"name": "finish", "steps": [{"element": "finish", "op": "click"}]}],
}


def test_an_element_named_like_an_action_is_renamed_after_its_role() -> None:
    page = OllamaPageModel.model_validate(OVERVIEW_CLASH)

    assert [e.name for e in page.elements] == ["total", "finishButton"]
    assert [a.name for a in page.actions] == ["finish"]  # specs call the action: name kept
    assert [s.element for s in page.actions[0].steps] == ["finishButton"]
    assert "this.finishButton.click()" in render_page(PageModel.model_validate(page.model_dump()))


@pytest.mark.parametrize(
    ("role", "name", "expected"),
    [
        ("link", "cancel", "cancelLink"),
        ("textbox", "postalCode", "postalCodeField"),
        ("heading", "heading", "headingElement"),  # not headingHeading
        (None, "finish", "finishElement"),  # no role: generic suffix
    ],
)
def test_the_rename_suffix_comes_from_the_role(role: str | None, name: str, expected: str) -> None:
    target = {"role": role, "name": "X"} if role else {"text": "X"}
    data = {
        **OVERVIEW_CLASH,
        "elements": [{"name": name, "locator": {"target": target}}],
        "actions": [{"name": name, "steps": [{"element": name, "op": "click"}]}],
    }
    assert OllamaPageModel.model_validate(data).elements[0].name == expected


def test_the_rename_never_takes_a_name_already_used() -> None:
    data = {
        **OVERVIEW_CLASH,
        "elements": [
            *OVERVIEW_CLASH["elements"],
            {"name": "finishButton", "locator": {"target": {"text": "Finish now"}}},
        ],
    }
    names = [e.name for e in OllamaPageModel.model_validate(data).elements]
    assert names == ["total", "finishElement", "finishButton"]


def test_a_clash_between_two_elements_is_not_repaired_and_the_error_says_why() -> None:
    finish = OVERVIEW_CLASH["elements"][1]
    data = {**OVERVIEW_CLASH, "elements": [finish, finish]}
    with pytest.raises(ValidationError, match="names used twice: finish") as caught:
        OllamaPageModel.model_validate(data)
    assert "an element and an action can't share a name" in str(caught.value)
    assert "finishButton" in str(caught.value)


def test_only_the_ollama_page_model_renames_and_hints() -> None:
    # ollama-fixes 1.19 is Ollama only: the plain model rejects the clash without a hint
    with pytest.raises(ValidationError, match="names used twice: finish") as caught:
        PageModel.model_validate(OVERVIEW_CLASH)
    assert "can't share a name" not in str(caught.value)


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
