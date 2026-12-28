"""The writer of a test case gets every page state that exploring it showed."""

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage

import agentic_qa.agents.automation as module
from agentic_qa.agents.automation import (
    EXPLORED_PAGE_TOOL,
    explored_page_tool,
    make_automation_node,
    page_states,
    repair_in_text,
    states_in_prompt,
    states_message,
)
from agentic_qa.automation.exploration import Exploration, save_exploration
from agentic_qa.automation.gate import PASSED, GateProblem, GateResult
from agentic_qa.config import Settings
from agentic_qa.state import DroppedTest, HostedLocator, WorkflowState
from tests.agents.test_automation import DRAFT, PLAN, STATE, WRITE, ScriptedGate, _text
from tests.agents.test_explore_and_enhance_scenarios import EXPLORE
from tests.data.generated_specs import (
    GOOD_SC1,
    LOGIN_PAGE_DATA,
    PRODUCTS_PAGE_DATA,
    hosted_draft,
)
from tests.fakes import (
    LOGIN_PAGE,
    PRODUCTS_PAGE,
    FakeBrowser,
    fake_model,
    script_call,
    structured_call,
    tool_turn,
)


def page(path: str, text: str, ref: str = "e1") -> str:
    return f'### Page\n- Page URL: http://127.0.0.1:8000{path}\n- alert [ref={ref}]: "{text}"'


FIRST, LAST = (
    page("/checkout", "First Name is required"),
    page("/checkout", "Last Name is required"),
)
CART = page("/cart", "1 product")


def test_each_state_once_in_order_without_live_refs() -> None:
    states = page_states([FIRST, page("/checkout", "First Name is required", "f7e2"), CART, LAST])
    assert [s.split("alert")[-1] for s in states] == [
        ': "First Name is required"',
        ': "1 product"',
        ': "Last Name is required"',
    ]
    # back to an earlier state: that is the newest one
    assert page_states([CART, FIRST, CART])[-1] == page_states([CART])[0]


def test_the_newest_of_each_page_first_then_what_fits() -> None:
    states = page_states([FIRST, CART, LAST])
    assert states_in_prompt(states) == {0, 1, 2}
    assert states_in_prompt(states, limit=0) == {1, 2}
    text = states_message(states, {1, 2})
    assert "Last Name is required" in text and "First Name is required" not in text
    assert "Page state 1: http://127.0.0.1:8000/checkout, not shown here." in text
    assert f"Read it with {EXPLORED_PAGE_TOOL}." in text


def test_a_page_that_comes_again_is_shown_as_its_changes() -> None:
    products = "\n".join(f'  - button "Add product {n} to cart"' for n in range(20))
    empty = f'- Page URL: /inventory\n  - link "Cart"\n{products}'
    one = empty.replace('"Cart"', '"Cart 1"').replace("Add product 3 to", "Remove product 3 from")
    text = states_message([empty, CART, one], {0, 1, 2})
    assert "Page state 3: /inventory, the same as page state 1 except" in text
    assert text.count("Add product 4 to cart") == 1
    for line in (
        '- - link "Cart"', '+ - link "Cart 1"',
        '- - button "Add product 3 to cart"', '+ - button "Remove product 3 from cart"',
    ):  # fmt: skip
        assert line in text.splitlines()
    # the whole one was left out: this is the first of its page, so it is whole
    assert "Add product 4 to cart" in states_message([empty, CART, one], {1, 2})


async def test_the_writer_gets_no_browser_after_exploring(sandbox_settings: Settings) -> None:
    model, browser = fake_model(script_call(DRAFT)), FakeBrowser()
    prompt = await write(model, sandbox_settings, tools=True, browser=browser)
    assert browser.opened == 0
    assert "There is no browser for this answer" in prompt and "browser is open" not in prompt


async def test_a_hosted_writer_after_a_local_explorer(sandbox_settings: Settings) -> None:
    """APP_WRITE_LLM_PROVIDER=anthropic: its own answer format, and what the blocks mean."""

    def locator(target: dict[str, Any]) -> dict[str, Any]:
        found = HostedLocator(
            strategy="role" if "role" in target else next(iter(target)),
            role=target.get("role"),
            value=target.get("name") if "role" in target else next(iter(target.values())),
        )
        return {"target": found.model_dump(exclude_none=True)}

    pages = [
        {**p, "elements": [
            {**e, "meaning": e.get("meaning") or "it", "locator": locator(e["locator"]["target"])}
            for e in p["elements"]
        ]}
        for p in DRAFT["pages"]
    ]  # fmt: skip
    model, browser = fake_model(script_call({**DRAFT, "pages": pages})), FakeBrowser()
    prompt = await write(model, sandbox_settings, tools=True, browser=browser, ollama=False)
    assert browser.opened == 0 and len(model.calls) == 1  # accepted the first time
    assert "write every step of it, in order, its login" in prompt


async def test_a_state_left_out_can_be_read() -> None:
    read = explored_page_tool(page_states([FIRST, CART]))
    assert "First Name is required" in await read.ainvoke({"number": 1})
    assert "use a number from 1 to 2" in await read.ainvoke({"number": 3})


SEEN = [
    LOGIN_PAGE.replace("### Snapshot", "- Note: FIRST ERROR\n### Snapshot"),
    LOGIN_PAGE,
    PRODUCTS_PAGE,
]


async def write(
    model: Any,
    settings: Settings,
    *,
    tools: bool,
    budget: int = 12,
    browser: FakeBrowser | None = None,
    ollama: bool = True,
) -> str:
    save_exploration(settings.sandbox_dir / "run-abc", {"SC-1": Exploration(snapshots=SEEN)}, "")
    settings = settings.model_copy(update={"max_write_tool_calls": budget})
    await make_automation_node(
        model, EXPLORE, WRITE, settings=settings, tools_factory=browser or FakeBrowser(),
        gate=ScriptedGate(PASSED), ollama=ollama, explored_before=True, write_tools=tools,
    )(STATE)  # fmt: skip
    return "\n".join(str(m.content) for m in model.calls[0])


@pytest.mark.parametrize("tools", [True, False])
async def test_the_prompt_has_the_earlier_states_too(
    sandbox_settings: Settings, tools: bool
) -> None:
    prompt = await write(fake_model(script_call(DRAFT)), sandbox_settings, tools=tools)
    assert "FIRST ERROR" in prompt and "Page state 3:" in prompt


async def test_too_much_for_the_prompt_is_read_with_the_tool(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module.states_in_prompt, "__defaults__", (0,))
    model = fake_model(tool_turn(EXPLORED_PAGE_TOOL, {"number": 1}, "c1"), script_call(DRAFT))
    # it is a stored copy: no browser call is needed for it, or used up by it
    prompt = await write(model, sandbox_settings, tools=True, budget=1)
    assert "FIRST ERROR" not in prompt and "Page state 1:" in prompt
    assert "FIRST ERROR" in str(model.calls[1][-1].content)


async def test_without_the_browser_nothing_is_left_out(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module.states_in_prompt, "__defaults__", (0,))
    prompt = await write(fake_model(script_call(DRAFT)), sandbox_settings, tools=False)
    assert "FIRST ERROR" in prompt


# ---- a page object that nobody wrote ----------------------------------------------------------


def _without_login() -> dict[str, Any]:
    """Run 8d7b2325 (SHOP-15, 2026-12-25): the spec logs in, and no page object is for /login."""
    script = {"scenario_id": "SC-1", "code": GOOD_SC1}
    return {**DRAFT, "pages": [PRODUCTS_PAGE_DATA], "scripts": [script]}


NO_LOGIN = GateResult(
    ok=False,
    stage="checks",
    errors="sc-1.spec.ts: there is no page object for 'loginPage'",
    problems=(GateProblem("sc-1.spec.ts", "there is no page object for 'loginPage'", 3),),
)
ONE = STATE.model_copy(update={"plan": PLAN.model_copy(update={"scenarios": PLAN.scenarios[:1]})})


def page_repair(*pages: dict[str, Any], code: str = GOOD_SC1) -> AIMessage:
    scripts = [{"scenario_id": "SC-1", "code": code}]
    return structured_call("ScriptRepair", {"scripts": scripts, "pages": list(pages)})


async def repaired(model: Any, settings: Settings, gate: ScriptedGate, ollama: bool = True) -> Any:
    save_exploration(settings.sandbox_dir / "run-abc", {"SC-1": Exploration(snapshots=SEEN)}, "")
    return await make_automation_node(
        model, EXPLORE, WRITE, settings=settings, tools_factory=FakeBrowser(), gate=gate,
        ollama=ollama, explored_before=True, write_tools=True,
    )(ONE)  # fmt: skip


@pytest.mark.parametrize("ollama", [True, False])
async def test_a_repair_can_add_the_page_object_that_is_missing(
    sandbox_settings: Settings, ollama: bool
) -> None:
    draft, login = _without_login(), LOGIN_PAGE_DATA
    if not ollama:
        both = hosted_draft({**draft, "pages": [LOGIN_PAGE_DATA, PRODUCTS_PAGE_DATA]})
        login, draft = both["pages"][0], {**both, "pages": both["pages"][1:]}
    model = fake_model(script_call(draft), page_repair(login))
    gate = ScriptedGate(NO_LOGIN, PASSED)

    update = await repaired(model, sandbox_settings, gate, ollama=ollama)

    ask = _text(model.calls[-1][-1])
    assert "send it in pages" in ask
    assert '/login: textbox "Username", textbox "Password", button "Login"' in ask
    # the same code as before: the page object is the change
    assert update["scripts"][0].code == GOOD_SC1
    assert {p.model.name for p in update["pages"]} == {"LoginPage", "ProductsPage"}
    assert update["events"][0].detail.endswith("repairs=1 gate=checks,repair,passed")


async def test_a_repair_that_can_not_be_used_is_asked_again_with_the_reason(
    sandbox_settings: Settings,
) -> None:
    signs_in = {"role": "button", "name": "Sign in"}  # not on the page: Login is
    elements = [
        {**e, "locator": {"target": signs_in}} if e["name"] == "signIn" else e
        for e in LOGIN_PAGE_DATA["elements"]
    ]
    empty = {**LOGIN_PAGE_DATA, "elements": []}
    model = fake_model(
        script_call(_without_login()),
        page_repair({**LOGIN_PAGE_DATA, "elements": elements}),
        page_repair(empty),
        page_repair(LOGIN_PAGE_DATA),
    )
    gate = ScriptedGate(NO_LOGIN, PASSED)  # what can't be used is never gated

    update = await repaired(model, sandbox_settings, gate)

    second, third = (_text(calls[-1]) for calls in model.calls[-2:])
    assert "Your last answer was not used: LoginPage.signIn: 'Sign in' is not on" in second
    assert "a page object needs at least 1 element" in third
    assert "repairs=3" in update["events"][0].detail


def test_a_good_page_object_survives_a_broken_action_next_to_it() -> None:
    """The live answer of gpt-oss:20b, 2026-12-25: in text, with a page nobody asked for."""
    opens = {"name": "open", "params": [], "steps": [{"element": "page", "op": "click"}]}
    pages = [LOGIN_PAGE_DATA, {**PRODUCTS_PAGE_DATA, "actions": [opens]}]
    answer = {"scripts": [{"scenario_id": "SC-1", "code": GOOD_SC1}], "pages": pages}
    parsed, problem = repair_in_text(AIMessage(f"Here:\n```json\n{json.dumps(answer)}\n```"))
    assert problem is None and parsed is not None
    login, products = parsed.page_models()
    assert [a.name for a in login.actions] == ["login"] and products.actions == ()


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("", "not one JSON object"),
        ('{"scripts": [', "not one JSON"),
        ('{"scripts": x}', "not valid"),
    ],
)
def test_a_repair_that_is_no_json_says_so(text: str, why: str) -> None:
    parsed, problem = repair_in_text(AIMessage(text))
    assert parsed is None and why in str(problem)


async def test_a_hosted_writer_writes_all_that_was_explored_in_one_answer(
    sandbox_settings: Settings,
) -> None:
    """Explored one by one, written together; a test case that was left out is not guessed."""
    save_exploration(
        sandbox_settings.sandbox_dir / "run-abc", {"SC-1": Exploration(snapshots=SEEN)}, ""
    )

    async def run(state: WorkflowState, *ids: str) -> tuple[Any, Any]:
        scripts = [s for s in DRAFT["scripts"] if s["scenario_id"] in ids]
        model = fake_model(script_call(hosted_draft({**DRAFT, "scripts": scripts})))
        node = make_automation_node(
            model, EXPLORE, WRITE, settings=sandbox_settings, tools_factory=FakeBrowser(),
            gate=ScriptedGate(PASSED), ollama=False, explored_before=True, write_tools=True,
        )  # fmt: skip
        return await node(state), model

    both, model = await run(STATE, "SC-1", "SC-2")
    assert [s.scenario_ids for s in both["scripts"]] == [("SC-1",), ("SC-2",)]
    assert len(model.calls) == 1

    out = DroppedTest(scenario_id="SC-2", title="t", reason="not proven", stage="explore")
    left, _ = await run(STATE.model_copy(update={"dropped_tests": (out,)}), "SC-1")
    assert [s.scenario_ids for s in left["scripts"]] == [("SC-1",)]
    assert left["dropped_tests"] == (out,)
