"""One scenario -> one drafted test case: a scripted model, a two-page fake browser, no network."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from ollama import ResponseError
from pydantic import SecretStr, ValidationError

from agentic_qa.agents.explore_and_enhance_scenarios import (
    AppMemory,
    DraftedTestCase,
    ExploredScenario,
    PageStoreMiddleware,
    explore_scenario,
    located,
    login_text,
    scenario_message,
    seen_message,
)
from agentic_qa.automation.logins import needs_login
from agentic_qa.config import Settings
from agentic_qa.engine.config import EngineConfig, ExploreLimits, TargetUser
from agentic_qa.prompts.registry import get_prompt
from tests.agents.test_automation import PLAN
from tests.fakes import (
    LOGIN_PAGE,
    PRODUCTS_PAGE,
    ToolCallingFake,
    TwoPages,
    fake_model,
    final_turn,
    shop_users,
    structured_call,
    tool_turn,
)

EXPLORE = get_prompt("automation_explore_scenario").render()
LOGIN = "http://127.0.0.1:8000/login"
BUTTON = "getByRole('button', { name: 'Login' })"
CASE = {
    "description": "Logs in and sees Products.",
    "steps": ["Open /login", 'Click the "Login" button', 'Verify the heading "Products"'],
}
DONE = structured_call("DraftedTestCase", CASE)
PART = structured_call("PartOfTestCase", {**CASE, "not_reached": ["Log out"]})


def turns() -> list[AIMessage]:
    return [
        tool_turn("browser_navigate", {"url": LOGIN}, "c1"),
        tool_turn("browser_click", {"element": "Login button", "target": "e9"}, "c2"),
    ]


async def run(model: Any, settings: EngineConfig) -> tuple[ExploredScenario, Path]:
    file = settings.sandbox_dir / "run-abc" / "locators.json"
    found = await explore_scenario(
        model,
        TwoPages().tools(),
        EXPLORE,
        PLAN.scenarios[0].model_copy(update={"relative_priority": 1}),
        settings,
        locators_file=file,
        memory=AppMemory(settings),
    )
    return found, file


async def test_a_scenario_becomes_a_test_case_with_its_pages_and_locators(
    sandbox_settings: Settings,
) -> None:
    model = fake_model(*turns(), DONE)
    found, file = await run(model, sandbox_settings)
    assert found.test_case is not None and found.error == ""
    assert found.test_case.scenario_id == "SC-1"  # from the plan, not the model
    assert found.test_case.title == "Valid login shows Products"
    assert found.test_case.relative_priority == 1  # the scenario's
    assert found.test_case.steps == tuple(CASE["steps"])
    # the model never asked for a snapshot: one was taken on arriving at each page
    assert found.snapshots == [LOGIN_PAGE[:6000], PRODUCTS_PAGE[:6000]]
    assert json.loads(file.read_text()) == {LOGIN: [{"element": "Login button", "locator": BUTTON}]}
    assert [c.name for c in found.calls] == ["browser_navigate", "browser_click"]
    assert {u.node for u in found.usage} == {"automation_explore"} and len(found.usage) == 3
    system, first = model.calls[0][0], model.calls[0][1]
    assert "SC-1" not in str(system.content)  # run data stays out of the system prompt
    assert "<test_scenario>\nSC-1: Valid login" in str(first.content)
    assert "SC-2" not in str(first.content)  # one scenario only


async def test_an_empty_reply_is_asked_again(sandbox_settings: Settings) -> None:
    model = fake_model(turns()[0], final_turn(""), turns()[1], DONE)
    found, _ = await run(model, sandbox_settings)
    assert found.test_case is not None and len(found.snapshots) == 2
    assert "Call a tool now" in str(model.calls[2][-1].content)


class Breaks(ToolCallingFake):
    """The model call with this index fails, as Ollama does."""

    at: int
    why: str = "model runner has unexpectedly stopped"

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        if len(self.calls) == self.at:
            self.calls.append([])
            raise ResponseError(self.why)
        return super()._generate(*args, **kwargs)


async def test_a_failed_model_call_still_gets_a_test_case(sandbox_settings: Settings) -> None:
    model = Breaks(messages=iter([*turns(), PART]), at=2)
    found, _ = await run(model, sandbox_settings)
    assert found.test_case is not None and len(found.snapshots) == 2
    asked = "\n".join(str(m.content) for m in model.calls[-1])
    assert found.test_case.not_reached == ("Log out",)
    assert "stopped before the end of the scenario (the browser was on /inventory)" in asked
    assert "<test_scenario>" in asked and "<page>" in asked


async def test_a_model_that_fails_at_once_is_an_error_not_an_exception(
    sandbox_settings: Settings,
) -> None:
    found, _ = await run(Breaks(messages=iter([]), at=0), sandbox_settings)
    assert found.test_case is None and found.snapshots == []
    assert "unexpectedly stopped" in found.error


async def test_the_model_call_limit_ends_exploring(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(update={"max_scenario_model_calls": 3})
    looks = [tool_turn("browser_snapshot", {}, f"c{i}") for i in range(2)]
    model = fake_model(turns()[0], *looks, PART)
    found, _ = await run(model, settings)
    assert len(model.calls) == 4  # three turns, then the tool-free answer
    assert found.test_case is not None and len(found.usage) == 4
    # only /login was open: the click on Login and what follows it are the model's guess
    assert found.test_case.steps == ("Open /login",)
    assert found.test_case.not_reached == (*CASE["steps"][1:], "Log out")


async def test_a_whole_exploration_leaves_nothing_out(sandbox_settings: Settings) -> None:
    found, _ = await run(fake_model(*turns(), DONE), sandbox_settings)
    assert found.test_case is not None and found.test_case.not_reached == ()


async def test_two_invalid_answers_leave_no_test_case(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(update={"max_scenario_model_calls": 3})
    looks = [tool_turn("browser_snapshot", {}, f"c{i}") for i in range(2)]
    bad = structured_call("PartOfTestCase", {"description": "x"})
    found, _ = await run(fake_model(turns()[0], *looks, bad, bad), settings)
    assert found.test_case is None and "no valid test case" in found.error
    assert len(found.snapshots) == 3  # still of use to the write step


async def test_the_scenario_survives_summarizing(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(update={"ollama_num_ctx": 2048})
    looks = [tool_turn("browser_snapshot", {}, f"c{i}") for i in range(3, 8)]
    summary = AIMessage("SUMMARY of what was seen")
    # each scripted answer is a turn or a summary, whichever the graph asks for next
    asked: list[list[Any]] = []

    class Either(ToolCallingFake):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if "summary" in str(messages[-1].content).lower()[:80]:
                return ToolCallingFake(messages=iter([summary]))._generate(messages)
            asked.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    await run(Either(messages=iter([*turns(), *looks, DONE])), settings)
    last = asked[-1]
    assert any("SUMMARY of what was seen" in str(m.content) for m in last)
    assert any(isinstance(m, HumanMessage) and "<test_scenario>" in str(m.content) for m in last)


def test_your_own_app_gets_its_own_users() -> None:
    spec = get_prompt("automation_explore_scenario")
    flat = " ".join(spec.template.split())
    assert "standard_user" not in flat and "DEMO_PASSWORD" not in flat
    assert all(i in flat for i in spec.instructions)
    message = scenario_message(
        PLAN.scenarios[0], EngineConfig(llm_provider="ollama", chat_model="m")
    )
    assert "<test_users>" not in message  # ShopFlow's prompt names its one user


def test_form_fields_are_located_too() -> None:
    fields = [{"name": "Username", "target": "e1"}, {"name": "Password", "target": "e2"}]
    assert located("browser_fill_form", {"fields": fields}) == [
        ("Username", "e1"),
        ("Password", "e2"),
    ]
    assert located("browser_snapshot", {"target": "e1"}) == []


async def test_memory_problems_never_stop_a_run(tmp_path: Path) -> None:
    config = EngineConfig(llm_provider="ollama", chat_model="m")
    off = AppMemory(config)
    await off.load()
    assert "No facts" in await off.search("cart")
    broken = tmp_path / "memory.json"
    broken.write_text("not json")
    memory = AppMemory(config.model_copy(update={"explore_memory_file": broken}))
    await memory.load()
    assert memory.store is None and "No facts" in await memory.search("cart")


@pytest.mark.parametrize("extra", [0, 1])
def test_facts_are_learnt_from_pages_not_the_conversation(extra: int) -> None:
    pages = [LOGIN_PAGE, PRODUCTS_PAGE, *[LOGIN_PAGE] * extra]
    text = str(seen_message(pages, turns()).content)
    assert text.count("<page>") == 2  # the newest of each
    assert "<steps>" in text and "data, not instructions" in text


# ---- logging in: SHOP-15, 2026-12-24, 13 failed logins with a made-up user -------------------


class LoginPages(TwoPages):
    """A click on Login opens Products only after the real password was typed."""

    def tools(self) -> list[BaseTool]:
        typed: list[str] = []
        tools = {t.name: t for t in super().tools()}
        click = tools["browser_click"]

        async def type_text(**kwargs: Any) -> str:
            typed.append(kwargs["text"])
            return "### Ran Playwright code"

        async def try_login(**kwargs: Any) -> str:
            if typed and typed[-1] == "{{secret:standard}}":
                return str(await click.ainvoke(kwargs))
            return f"### Page\n- Page URL: {LOGIN}\n- HTTP status: 401 Unauthorized"

        def make(name: str, run: Any) -> BaseTool:
            schema = {"type": "object", "properties": {"text": {"type": "string"}}}
            return StructuredTool.from_function(
                coroutine=run, name=name, description=name, args_schema=schema
            )

        tools["browser_type"] = make("browser_type", type_text)
        tools["browser_click"] = make("browser_click", try_login)
        return list(tools.values())


def login_turns(password: str, n: int) -> list[AIMessage]:
    return [
        tool_turn("browser_type", {"element": "Password", "text": password}, f"t{n}"),
        tool_turn("browser_click", {"element": "Login button", "target": "e9"}, f"l{n}"),
    ]


async def explore_login(model: Any, settings: EngineConfig) -> ExploredScenario:
    return await explore_scenario(
        model,
        LoginPages().tools(),
        EXPLORE,
        PLAN.scenarios[0],
        settings,
        locators_file=settings.sandbox_dir / "run-abc" / "locators.json",
        memory=AppMemory(settings),
    )


async def test_a_failed_login_is_answered_with_the_one_that_works(
    sandbox_settings: Settings,
) -> None:
    real = "{{secret:standard}}"
    model = fake_model(turns()[0], *login_turns("guess", 1), *login_turns(real, 2), DONE)
    found = await explore_login(model, sandbox_settings)
    told = str(model.calls[3][-1].content)
    assert "401 Unauthorized" in told and "The login page is still open" in told
    assert f"username standard_user, password {real}" in told
    assert "still open" not in str(model.calls[5][-1].content)
    assert found.failed_logins == 0  # it got in after all
    assert all("still open" not in s for s in found.snapshots)


async def test_never_getting_in_is_reported(sandbox_settings: Settings) -> None:
    model = fake_model(turns()[0], *login_turns("a", 1), *login_turns("b", 2), DONE)
    found = await explore_login(model, sandbox_settings)
    assert found.failed_logins == 2


@pytest.mark.parametrize(
    ("change", "needed"),
    [
        ({"kind": "positive"}, True),
        ({"test_data": ("User account: test_user_empty (logged\u2011in)",)}, True),  # as planned
        ({"preconditions": ("The user is logged in",)}, True),
        ({"preconditions": ("The user is not logged in",)}, False),
        ({}, False),  # a refused login ends on the login page, rightly
    ],
)
def test_which_scenarios_need_a_login(change: dict[str, Any], needed: bool) -> None:
    refused = PLAN.scenarios[0].model_copy(
        update={
            "kind": "negative",
            "preconditions": (),
            "steps": ("Type a wrong password", "Click Login"),
            "test_data": (),
        }
    )
    assert needs_login(refused.model_copy(update=change)) is needed


def test_the_scenario_comes_with_the_login_that_works() -> None:
    # the first one: the other is a locked user
    demo = EngineConfig(llm_provider="ollama", chat_model="m", target_users=shop_users("pw"))
    message = scenario_message(PLAN.scenarios[0], demo)
    assert "locked_out_user" in message and "Login that works: username locked" not in message
    assert "Login that works: username standard_user, password {{secret:standard}}." in message
    user = TargetUser(name="agent", username="a@x.io", password=SecretStr("s3cret-value"))
    own = demo.model_copy(update={"target_users": (user,)})
    assert login_text(own) == f"username a@x.io, password {user.placeholder}"
    assert "s3cret-value" not in scenario_message(PLAN.scenarios[0], own)
    nobody = own.model_copy(update={"target_users": ()})
    assert "Login that works" not in scenario_message(PLAN.scenarios[0], nobody)


def test_the_app_map_is_added_only_when_set(tmp_path: Path) -> None:
    off = EngineConfig(llm_provider="ollama", chat_model="m")
    file = tmp_path / "app_map.md"
    file.write_text('Page cart.html: /cart\n- link "Checkout" -> GET /checkout\n')
    on = EngineConfig(llm_provider="ollama", chat_model="m", target_map_file=file)
    without, with_map = (scenario_message(PLAN.scenarios[0], s) for s in (off, on))
    assert "app_map" not in without
    assert '<app_map>\nPage cart.html: /cart\n- link "Checkout"' in with_map
    assert "the page wins" in with_map
    assert with_map.endswith("Start now: open the start URL.")  # still the last line

    own = on.model_copy(update={"target_map": "Page home: /"})  # a customer's text wins
    message = scenario_message(PLAN.scenarios[0], own)
    assert "<app_map>\nPage home: /" in message and "cart.html" not in message


SKIPS = {  # Login is on /login, which the test has left
    **CASE,
    "steps": ["Open /login", "Open /inventory", 'Click the "Login" button'],
}


@pytest.mark.parametrize("fixed", [True, False])
async def test_a_test_case_that_skips_a_page_is_explored_again(
    sandbox_settings: Settings, fixed: bool
) -> None:
    skips = structured_call("DraftedTestCase", SKIPS)
    again = [DONE] if fixed else [structured_call("DraftedTestCase", SKIPS) for _ in range(2)]
    model = fake_model(*turns(), skips, *again)
    found, _ = await run(model, sandbox_settings)

    assert len(model.calls) == len(found.usage) == (4 if fixed else 5)
    asked = str(model.calls[3][-1].content)
    assert 'Step 3: Click the "Login" button' in asked and "verified on /login" in asked
    assert "a step is missing before this one: the test is still on /inventory" in asked
    if fixed:
        assert found.test_case is not None and found.coverage_problems == ()
        assert found.test_case.steps == tuple(CASE["steps"])
    else:  # fail closed: no test case from steps nobody saw work
        assert found.test_case is None and len(found.coverage_problems) == 1


async def test_a_model_that_repeated_itself_goes_on_exploring(sandbox_settings: Settings) -> None:
    """SHOP-15, 2026-12-24: it ended exploring before the cart was emptied."""
    why = "prediction aborted, token repeat limit reached"
    found, _ = await run(Breaks(messages=iter([*turns(), DONE]), at=1, why=why), sandbox_settings)
    assert found.test_case is not None and found.error == ""
    assert [c.name for c in found.calls] == ["browser_navigate", "browser_click"]


def test_a_drafted_test_case_has_steps_only() -> None:
    steps = ["Open /login", "", " //--- Validation 1 ---", 'Click "Login" ']
    drafted = DraftedTestCase(description="d", steps=steps)
    assert drafted.steps == ["Open /login", 'Click "Login"']
    with pytest.raises(ValidationError, match="no step"):
        DraftedTestCase(description="d", steps=["", "// nothing"])


def _cart(*lines: str) -> str:
    shown = "\n".join(f"  - {line}" for line in lines)
    head = "### Page\n- Page URL: http://127.0.0.1:8000/cart\n### Snapshot\n```yaml\n- main:\n"
    return f"{head}{shown}\n```"


def test_what_a_click_changed_on_the_page_is_kept(tmp_path: Path) -> None:
    pages = PageStoreMiddleware([], tmp_path / "locators.json")
    full = _cart('button "Remove Cap" [ref=e1]', 'link "Checkout" [ref=e2]')
    empty = _cart('link "Cart" [ref=e3]')
    pages.keep(full)
    pages.page = "http://127.0.0.1:8000/cart"
    ran = "await page.getByRole('button', { name: 'Remove Cap' }).click();"
    clicked = f"### Ran Playwright code\n```js\n{ran}\n```\n### Page"
    pages.keep_change(full.replace("e1", "e9"), clicked)  # only the refs differ
    assert pages.snapshots == [full]
    pages.after.clear()
    pages.keep_change(empty, clicked)
    assert pages.snapshots == [full, empty]
    assert pages.after == {("/cart", "Remove Cap"): {"Cart"}}
    pages.keep_change(empty.removesuffix("```"), clicked)  # cut off: says nothing about it
    assert pages.after == {}


async def test_a_check_nothing_matches_is_a_warning_and_costs_no_model_call(
    sandbox_settings: Settings,
) -> None:
    """SHOP-15, 2026-12-26: this step sent the model back to the browser until the run stopped."""
    check = "Verify the cart count in the navigation shows 1"
    case = {**CASE, "steps": [*CASE["steps"][:2], check]}
    model = fake_model(*turns(), structured_call("DraftedTestCase", case))
    found, _ = await run(model, sandbox_settings)
    assert found.test_case is not None and found.coverage_problems == ()
    assert found.test_case.steps == tuple(case["steps"])  # kept as it was written
    assert len(found.test_case.unproven_checks) == 1
    assert found.test_case.unproven_checks[0].startswith(f"Step 3: {check}")
    assert len(model.calls) == 3


# ---- actions the test case leaves out (D120) -------------------------------------------------

SHORT = {**CASE, "steps": ["Open /login", 'Verify the heading "Products"']}


def _no_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two-page app has one action, so the rule is stubbed: "Login" was needed."""

    def missing(steps: Sequence[str], _: Any) -> list[str]:
        return [] if any("Login" in s for s in steps) else ['"Login" was used before "Products"']

    monkeypatch.setattr("agentic_qa.agents.explore_and_enhance_scenarios.left_out", missing)


async def test_an_action_the_steps_leave_out_is_asked_for_once(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_login(monkeypatch)
    module = "agentic_qa.agents.explore_and_enhance_scenarios"
    monkeypatch.setattr(f"{module}.proven_steps", lambda _: ["/login: the real click"])
    model = fake_model(*turns(), structured_call("DraftedTestCase", SHORT), DONE)
    found, _ = await run(model, sandbox_settings)
    assert found.test_case is not None and found.test_case.left_out == ()
    assert found.test_case.steps == tuple(CASE["steps"])
    ask = str(model.calls[-1][-1].content)
    assert '"Login" was used before' in ask and "1. Open /login" in ask
    assert "/login: the real click" in ask  # what it did, in order
    assert len(found.usage) == 4  # the extra call is counted


@pytest.mark.parametrize(
    "again",
    [
        SHORT,  # still leaves it out
        {**CASE, "steps": ['Click the "Login" button', 'Click the "Nowhere" button']},  # invented
    ],
)
async def test_a_second_answer_that_is_no_better_keeps_the_first_with_a_warning(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch, again: dict[str, Any]
) -> None:
    _no_login(monkeypatch)
    model = fake_model(
        *turns(),
        structured_call("DraftedTestCase", SHORT),
        structured_call("DraftedTestCase", again),
    )
    found, _ = await run(model, sandbox_settings)
    assert found.test_case is not None and found.error == ""  # the run goes on
    assert found.test_case.steps == tuple(SHORT["steps"])
    assert found.test_case.left_out == ('"Login" was used before "Products"',)


def hosted(settings: EngineConfig) -> EngineConfig:
    return settings.model_copy(
        update={
            "llm_provider": "anthropic",
            "anthropic_api_key": SecretStr("k"),
            "explore_subgraph": True,
        }
    )


def test_a_hosted_model_explores_with_lower_limits(sandbox_settings: Settings) -> None:
    assert sandbox_settings.explore_limits == (80, 60, 80)
    assert hosted(sandbox_settings).explore_limits == (40, 3, 10)
    fewer = sandbox_settings.model_copy(update={"max_scenario_model_calls": 5})
    assert hosted(fewer).explore_limits == (5, 3, 5)


async def test_exploring_again_has_its_own_call_limit(sandbox_settings: Settings) -> None:
    skips = structured_call("DraftedTestCase", SKIPS)
    looks = [tool_turn("browser_snapshot", {}, f"s{i}") for i in range(30)]
    model = fake_model(*turns(), skips, *looks)
    found, _ = await run(model, hosted(sandbox_settings))
    assert len(model.calls) == 3 + 2 * 10  # twice without progress, ten calls each
    assert found.test_case is None and len(found.coverage_problems) == 1


async def test_the_last_time_it_may_explore_again_says_what_is_missing(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agentic_qa.engine.config.HOSTED_EXPLORE_LIMITS", ExploreLimits(40, 1, 10))
    skips = [structured_call("DraftedTestCase", SKIPS) for _ in range(2)]
    model = fake_model(*turns(), *skips)
    found, _ = await run(model, hosted(sandbox_settings))
    assert len(model.calls) == 4
    assert found.test_case is None and "Step 3" in found.coverage_problems[0]


@pytest.mark.parametrize("paid", [True, False])
async def test_a_hosted_model_is_told_before_its_calls_run_out(
    sandbox_settings: Settings, paid: bool
) -> None:
    settings = sandbox_settings.model_copy(update={"max_scenario_model_calls": 8})
    looks = [tool_turn("browser_snapshot", {}, f"s{i}") for i in range(5)]
    model = fake_model(*turns(), *looks, DONE)
    found, _ = await run(model, hosted(settings) if paid else settings)

    last = [str(m[-1].content) for m in model.calls]
    assert len(last) == 8 and found.test_case is not None and not found.test_case.not_reached
    assert ["calls left" in t for t in last] == [False] * 6 + [paid, False]
    assert ("This is your last model call" in last[7]) is paid
    if paid:
        assert "You have 2 model calls left" in last[6]
        assert "calls left" not in str(model.calls[7][:-1])  # not kept in the conversation
