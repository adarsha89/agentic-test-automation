"""Automation Agent with a scripted model, fake browser tools and a scripted gate.

No browser, no Node, no network: the gate itself is tested in tests/automation/test_gate.py.
"""

import json
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from ollama import ResponseError
from pydantic import HttpUrl, ValidationError

from agentic_qa.agents.automation import (
    MAX_SCHEMA_ERRORS,
    AutomationAgentError,
    Explored,
    collect,
    first_tool_call_only,
    latest_per_page,
    make_automation_node,
    schema_error_text,
    to_scripts,
    write_message,
)
from agentic_qa.automation.gate import PASSED, GateResult
from agentic_qa.config import Settings
from agentic_qa.graph import AsyncNode
from agentic_qa.knowledge import plan_query
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    NOT_A_ROLE,
    AutomationDraft,
    GeneratedScript,
    Locator,
    OllamaLocator,
    OllamaPageModel,
    PageModel,
    Scenario,
    ScriptDraft,
    TestPlan,
    ToolCall,
    WorkflowState,
)
from tests.data.generated_specs import (
    GOOD_SC1,
    GOOD_SC2,
    LOGIN_PAGE_DATA,
    PRODUCTS_PAGE_DATA,
    hosted_draft,
)
from tests.fakes import (
    LOGIN_PAGE,
    PRODUCTS_PAGE,
    FakeBrowser,
    ToolCallingFake,
    fake_model,
    final_turn,
    script_call,
    tool_turn,
)
from tests.knowledge.fakes import FakeRetriever, chunk

EXPLORE = get_prompt("automation_explore").render()
WRITE = get_prompt("automation_write").render()

PLAN = TestPlan(
    story_id="KAN-1",
    scenarios=(
        Scenario(
            id="SC-1",
            title="Valid login shows Products",
            kind="positive",
            criterion_ids=("AC-1",),
            steps=("log in with valid credentials",),
            expected=("the Products page is shown",),
        ),
        Scenario(
            id="SC-2",
            title="Wrong password shows an error",
            kind="negative",
            criterion_ids=("AC-2",),
            steps=("log in with a wrong password",),
            expected=("an error message is shown",),
        ),
    ),
)
STATE = WorkflowState(run_id="run-abc", story_id="KAN-1", story="x", plan=PLAN)
# The fake browser shows only the login page, so the draft's pages are grounded in it.
DRAFT = {
    "pages": [LOGIN_PAGE_DATA],
    "scripts": [
        {"scenario_id": "SC-1", "code": GOOD_SC1},
        {"scenario_id": "SC-2", "code": GOOD_SC2},
    ],
}


def _explore_turns() -> list[Any]:
    return [
        tool_turn("browser_navigate", {"url": "http://127.0.0.1:8000/login"}, "c1"),
        tool_turn("browser_snapshot", {}, "c2"),
        final_turn(),
    ]


class ScriptedGate:
    def __init__(self, *results: GateResult) -> None:
        self.results = iter(results)
        self.seen: list[tuple[Path, list[str]]] = []

    def __call__(
        self, folder: Path, scripts: Sequence[GeneratedScript], settings: Settings
    ) -> GateResult:
        self.seen.append((folder, sorted(p.name for p in folder.glob("*.spec.ts"))))
        return next(self.results)


def _node(
    model: ToolCallingFake,
    settings: Settings,
    gate: ScriptedGate,
    browser: FakeBrowser,
    *,
    ollama: bool = True,
) -> AsyncNode:
    """ollama=True by default: most tests here cover the Ollama answer format and its
    workarounds (DRAFT is in that format). Hosted-model tests pass ollama=False."""
    return make_automation_node(
        model, EXPLORE, WRITE, settings=settings, tools_factory=browser, gate=gate, ollama=ollama
    )


def _text(message: BaseMessage) -> str:
    assert isinstance(message.content, str)
    return message.content


async def test_explores_then_writes_gated_scripts(sandbox_settings: Settings) -> None:
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    gate, browser = ScriptedGate(PASSED), FakeBrowser()

    update = await _node(model, sandbox_settings, gate, browser)(STATE)

    assert [s.path for s in update["scripts"]] == ["sc-1.spec.ts", "sc-2.spec.ts"]  # from code
    assert [s.scenario_ids for s in update["scripts"]] == [("SC-1",), ("SC-2",)]
    folder = sandbox_settings.sandbox_dir / "run-abc"
    assert gate.seen == [(folder, ["sc-1.spec.ts", "sc-2.spec.ts"])]  # gate saw the files
    assert (folder / "sc-1.spec.ts").read_text() == GOOD_SC1
    assert browser.opened == 1 and [c[0] for c in browser.calls] == [
        "browser_navigate",
        "browser_snapshot",
    ]
    assert [c.name for c in update["tool_calls"]] == ["browser_navigate", "browser_snapshot"]
    assert [u.node for u in update["usage"]] == ["automation_explore"] * 3 + ["automation_write"]
    assert update["events"][0].detail == (
        "attempt=1 scripts=2 page_objects=1 snapshots=1 tool_calls=2 "
        "pruned=LoginPage.heading gate=passed"  # no spec uses loginPage.heading
    )
    assert "heading" not in update["pages"][0].code
    assert [p.path for p in update["pages"]] == ["pages/login.page.ts"]  # path from code
    assert (folder / "pages" / "login.page.ts").read_text() == update["pages"][0].code
    assert "loginPage" in (folder / "fixtures.ts").read_text()
    saved = (folder / "snapshots" / "01.md").read_text()  # D45: the page it was written from
    assert 'textbox "Username"' in saved


async def test_messages_keep_run_data_out_of_the_system_prompts(
    sandbox_settings: Settings,
) -> None:
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)

    explore_call, write_call = model.calls[0], model.calls[-1]
    assert _text(explore_call[0]) == EXPLORE.text  # byte-identical: cacheable prefix
    assert _text(write_call[0]) == WRITE.text
    start = _text(explore_call[1])
    assert start.startswith("Start URL: http://127.0.0.1:8000/login\n")
    assert "<plan>" in start and "SC-2: Wrong password shows an error" in start
    write = _text(write_call[1])
    assert "<page>" in write and 'textbox "Username"' in write  # the real snapshot
    for call in model.calls:  # the model never sees the password
        assert all("s3cret-demo" not in str(m.content) for m in call)


async def test_gate_errors_go_back_once_then_pass(sandbox_settings: Settings) -> None:
    failed = GateResult(ok=False, stage="eslint", errors="sc-1.spec.ts: no raw locators")
    model = fake_model(*_explore_turns(), script_call(DRAFT), script_call(DRAFT))
    gate = ScriptedGate(failed, PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    retry = _text(model.calls[-1][-1])
    assert "did not pass the checks: (eslint) sc-1.spec.ts: no raw locators" in retry
    assert update["events"][0].detail.endswith("gate=eslint,passed")
    assert update["events"][0].detail.startswith("attempt=2")


async def test_two_failures_raise_and_discard_the_run(sandbox_settings: Settings) -> None:
    failed = GateResult(ok=False, stage="tsc", errors="type error")
    model = fake_model(*_explore_turns(), script_call(DRAFT), script_call(DRAFT))

    kept = sandbox_settings.sandbox_dir / "_failed" / "run-abc"
    with pytest.raises(
        AutomationAgentError,
        match=rf"after 2 attempts \(gate: tsc,tsc\): \(tsc\) type error "
        rf"\(sent and answered: {re.escape(str(kept.resolve()))}\)$",
    ):
        await _node(model, sandbox_settings, ScriptedGate(failed, failed), FakeBrowser())(STATE)
    assert not (sandbox_settings.sandbox_dir / "run-abc").exists()  # no failed code on disk
    assert len(model.calls) == 5  # 3 explore + 2 write, then stop
    # kept for diagnosis: what was sent, and each answer with its error (data, never run)
    assert sorted(p.name for p in kept.iterdir()) == [
        "attempt-1.json",
        "attempt-2.json",
        "write_prompt.md",
    ]
    first = json.loads((kept / "attempt-1.json").read_text())
    assert first["stage"] == "tsc" and first["error"] == "(tsc) type error"
    assert first["answer"]["scripts"][0]["scenario_id"] == "SC-1"
    assert "<plan>" in (kept / "write_prompt.md").read_text()
    assert not list(kept.glob("*.ts"))


async def test_draft_problems_are_retried_without_running_the_gate(
    sandbox_settings: Settings,
) -> None:
    only_one = {**DRAFT, "scripts": [{"scenario_id": "SC-1", "code": GOOD_SC1}]}
    model = fake_model(*_explore_turns(), script_call(only_one), script_call(DRAFT))
    gate = ScriptedGate(PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    assert "no script for: SC-2" in _text(model.calls[-1][-1])
    assert len(gate.seen) == 1  # only the good second answer reached the gate
    assert update["events"][0].detail.endswith("gate=draft,passed")


async def test_ungrounded_page_objects_are_retried_without_running_the_gate(
    sandbox_settings: Settings,
) -> None:
    invented = {**DRAFT, "pages": [LOGIN_PAGE_DATA, PRODUCTS_PAGE_DATA]}  # never saw Products
    model = fake_model(*_explore_turns(), script_call(invented), script_call(DRAFT))
    gate = ScriptedGate(PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    retry = _text(model.calls[-1][-1])
    assert "ProductsPage.heading: 'Products' is not on any page you saw" in retry
    assert "all page objects and all scripts" in retry
    assert len(gate.seen) == 1
    assert update["events"][0].detail.endswith("gate=draft,passed")


def _guessed_sign_in() -> dict[str, Any]:
    """DRAFT with the SHOP-17 guess: a button "Sign in" where the page shows "Login"."""
    elements = [
        {**e, "locator": {"target": {"role": "button", "name": "Sign in"}}}
        if e["name"] == "signIn"
        else e
        for e in LOGIN_PAGE_DATA["elements"]
    ]
    return {**DRAFT, "pages": [{**LOGIN_PAGE_DATA, "elements": elements}]}


@pytest.mark.parametrize("ollama", [True, False])
async def test_a_guessed_name_is_retried_with_what_the_page_shows_and_reported(
    sandbox_settings: Settings, ollama: bool
) -> None:
    answer = (lambda d: d) if ollama else hosted_draft
    model = fake_model(
        *_explore_turns(), script_call(answer(_guessed_sign_in())), script_call(answer(DRAFT))
    )
    gate = ScriptedGate(PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser(), ollama=ollama)(STATE)

    retry = _text(model.calls[-1][-1])
    assert "LoginPage.signIn: 'Sign in' is not on any page you saw" in retry
    assert 'on /login the page shows: button "Login"' in retry  # code checked, model chose
    assert len(gate.seen) == 1
    detail = update["events"][0].detail
    assert "substituted=LoginPage.signIn:'Sign in'->'Login'" in detail  # a person sees it
    assert detail.endswith("gate=draft,passed")


async def test_an_invented_element_no_spec_uses_does_not_fail_the_run(
    sandbox_settings: Settings,
) -> None:
    elements = [
        {**e, "locator": {"target": {"role": "heading", "name": "Welcome back"}}}
        if e["name"] == "heading"
        else e
        for e in LOGIN_PAGE_DATA["elements"]
    ]
    invented = {**DRAFT, "pages": [{**LOGIN_PAGE_DATA, "elements": elements}]}
    model = fake_model(*_explore_turns(), script_call(invented))

    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)

    assert "pruned=LoginPage.heading gate=passed" in update["events"][0].detail
    assert "Welcome back" not in update["pages"][0].code


class StatefulBrowser(FakeBrowser):
    """browser_snapshot answers each snapshot in turn: one page, several states."""

    def __init__(self, *snapshots: str) -> None:
        super().__init__()
        self.snapshots = iter(snapshots)

    @asynccontextmanager
    async def __call__(self, *_: object, ollama: bool = False) -> AsyncIterator[list[BaseTool]]:
        self.opened += 1

        async def snapshot(**kwargs: Any) -> str:
            self.calls.append(("browser_snapshot", kwargs))
            return next(self.snapshots)

        schema = {"type": "object", "properties": {}}
        yield [
            StructuredTool.from_function(
                coroutine=snapshot, name="browser_snapshot", description="s", args_schema=schema
            )
        ]


async def test_a_name_from_an_earlier_state_of_a_page_is_accepted(
    sandbox_settings: Settings,
) -> None:
    # SHOP-17 (2026-12-10): the newest /inventory snapshot is after the click ("Remove ...");
    # the button the spec clicks is only in the older one. It must pass on the first answer.
    after_add = PRODUCTS_PAGE.replace(
        'button "Add Baseball Cap to cart"', 'button "Remove Baseball Cap from cart"'
    )
    page = {
        "name": "InventoryPage",
        "url_path": "/inventory",
        "elements": [
            {
                "name": "addBaseballCapToCart",
                "locator": {"target": {"role": "button", "name": "Add Baseball Cap to cart"}},
            }
        ],
    }
    code = "await inventoryPage.addBaseballCapToCart.click();"
    draft = {
        "pages": [page],
        "scripts": [{"scenario_id": i, "code": code} for i in ("SC-1", "SC-2")],
    }
    turns = [tool_turn("browser_snapshot", {}, "c1"), tool_turn("browser_snapshot", {}, "c2")]
    model = fake_model(*turns, final_turn(), script_call(draft))
    browser = StatefulBrowser(PRODUCTS_PAGE, after_add)

    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), browser)(STATE)

    assert update["events"][0].detail.startswith("attempt=1 ")
    assert "snapshots=1 " in update["events"][0].detail  # the prompt: newest state only
    assert "Remove Baseball Cap from cart" in _text(model.calls[-1][1])


async def test_a_draft_without_pages_is_a_schema_error(sandbox_settings: Settings) -> None:
    v1_style = {"scripts": DRAFT["scripts"]}  # what automation_write v1 returned
    model = fake_model(*_explore_turns(), script_call(v1_style), script_call(DRAFT))
    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)
    assert update["events"][0].detail.endswith("gate=schema,passed")


async def test_a_schema_error_is_retried(sandbox_settings: Settings) -> None:
    model = fake_model(*_explore_turns(), script_call({**DRAFT, "scripts": []}), script_call(DRAFT))
    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)
    assert "did not pass the checks" in _text(model.calls[-1][-1])
    assert update["events"][0].detail.endswith("gate=schema,passed")


async def test_no_snapshot_means_no_write_call(sandbox_settings: Settings) -> None:
    model = fake_model(final_turn("nothing to see"))
    with pytest.raises(AutomationAgentError, match="no page snapshot"):
        await _node(model, sandbox_settings, ScriptedGate(), FakeBrowser())(STATE)
    assert len(model.calls) == 1


async def test_no_plan_fails_before_the_browser_opens(sandbox_settings: Settings) -> None:
    model, browser = fake_model(), FakeBrowser()
    with pytest.raises(AutomationAgentError, match="without a test plan"):
        await _node(model, sandbox_settings, ScriptedGate(), browser)(
            STATE.model_copy(update={"plan": None})
        )
    assert browser.opened == 0 and model.calls == []


class _AbortingModel(ToolCallingFake):
    """Ollama aborting the exploration call (seen 2026-12-09: token repeat limit)."""

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(list(messages))
        raise ResponseError("prediction aborted, token repeat limit reached", -1)


async def test_a_failed_model_call_before_any_snapshot_is_an_agent_error(
    sandbox_settings: Settings,
) -> None:
    model, browser, gate = _AbortingModel(messages=iter([])), FakeBrowser(), ScriptedGate()
    with pytest.raises(AutomationAgentError, match="before any page snapshot.*token repeat"):
        await _node(model, sandbox_settings, gate, browser)(STATE)
    assert browser.opened == 1 and gate.seen == []  # browser closed normally; no gate run


class _AbortsOnCall(ToolCallingFake):
    """Answers from the script, except model call number `abort_on` (1-based) aborts."""

    abort_on: int = 0

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        if len(self.calls) + 1 == self.abort_on:
            self.calls.append(list(messages))
            raise ResponseError("prediction aborted, token repeat limit reached", -1)
        return super()._generate(messages, *args, **kwargs)


async def test_a_failed_model_call_after_snapshots_keeps_them_and_writes(
    sandbox_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    # 2026-12-10: every page explored, then the closing "explored: ..." answer looped
    turns = [
        tool_turn("browser_navigate", {"url": "x"}, "c1"),
        tool_turn("browser_snapshot", {}, "c2"),
    ]
    model = _AbortsOnCall(messages=iter([*turns, script_call(DRAFT)]), abort_on=3)
    gate = ScriptedGate(PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    assert len(model.calls) == 4  # 2 explore turns, the aborted 3rd, then the write call
    assert len(update["tool_calls"]) == 2 and len(gate.seen) == 1
    assert "snapshots=1" in update["events"][0].detail
    assert update["events"][0].detail.endswith(" explore=model_error")
    assert "writing the tests from the 1 snapshots taken so far" in caplog.text


async def test_model_call_limit_ends_exploration(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(update={"max_explore_model_calls": 3})
    turns = [tool_turn("browser_snapshot", {}, f"c{i}") for i in range(3)]
    model = fake_model(*turns, script_call(DRAFT))  # a 4th explore turn would be the draft

    update = await _node(model, settings, ScriptedGate(PASSED), FakeBrowser())(STATE)

    assert len(model.calls) == 4  # 3 explore (limit) + 1 write
    assert len(update["tool_calls"]) == 3


# ---- pure helpers ----------------------------------------------------------------------


_PAGES = (PageModel.model_validate(LOGIN_PAGE_DATA),)


def test_to_scripts_names_files_from_ids_in_plan_order() -> None:
    draft = AutomationDraft(
        pages=_PAGES,
        scripts=(
            ScriptDraft(scenario_id="SC-2", code="b"),
            ScriptDraft(scenario_id="SC-1", code="a"),
        ),
    )
    scripts, problems = to_scripts(PLAN, draft)
    assert problems == []
    assert [(s.path, s.code) for s in scripts] == [("sc-1.spec.ts", "a"), ("sc-2.spec.ts", "b")]


def test_to_scripts_problems() -> None:
    draft = AutomationDraft(
        pages=_PAGES,
        scripts=(
            ScriptDraft(scenario_id="SC-1", code="a"),
            ScriptDraft(scenario_id="SC-1", code="a2"),
            ScriptDraft(scenario_id="SC-7", code="x"),
        ),
    )
    _, problems = to_scripts(PLAN, draft)
    assert problems == [
        "unknown scenario ids: SC-7",
        "no script for: SC-2",
        "more than one script for: SC-1",
    ]


def test_collect_keeps_only_successful_snapshots() -> None:
    messages: list[BaseMessage] = [
        tool_turn("browser_snapshot", {}, "a"),
        ToolMessage(LOGIN_PAGE, tool_call_id="a", name="browser_snapshot"),
        tool_turn("browser_snapshot", {}, "b"),
        ToolMessage("### Error\nboom", tool_call_id="b", name="browser_snapshot", status="error"),
        tool_turn("browser_click", {"target": "e10"}, "c"),
        ToolMessage(
            [{"type": "text", "text": "blocked: x"}], tool_call_id="c", name="browser_click"
        ),
    ]
    pages, calls = collect(messages)
    assert pages == [LOGIN_PAGE]
    assert [(c.name, c.args) for c in calls] == [
        ("browser_snapshot", "{}"),
        ("browser_snapshot", "{}"),
        ("browser_click", '{"target": "e10"}'),
    ]
    assert calls[2].result_excerpt == "blocked: x"


async def test_the_steps_exploration_did_reach_the_writer(sandbox_settings: Settings) -> None:
    async def explorer(_: TestPlan) -> Explored:
        url = "http://127.0.0.1:8000/login"
        ran = f"### Ran Playwright code\n```js\nawait page.goto('{url}');\n```"
        failed = "### Ran Playwright code\n```js\nawait page.getByText('x').click();\n```"
        pages, calls = collect(
            [
                tool_turn("browser_navigate", {"url": url}, "a"),
                ToolMessage(
                    f"{ran}\n### Page\n- Page URL: {url}",
                    tool_call_id="a",
                    name="browser_navigate",
                ),
                tool_turn("browser_click", {"target": "e1"}, "b"),
                ToolMessage(failed, tool_call_id="b", name="browser_click", status="error"),
                tool_turn("browser_snapshot", {}, "c"),
                ToolMessage(LOGIN_PAGE, tool_call_id="c", name="browser_snapshot"),
            ]
        )
        return pages, calls, [], None

    model = fake_model(script_call(DRAFT))
    node = make_automation_node(
        model,
        EXPLORE,
        WRITE,
        settings=sandbox_settings,
        tools_factory=FakeBrowser(),
        gate=ScriptedGate(PASSED),
        ollama=True,
        explorer=explorer,
    )
    update = await node(STATE)
    assert "<steps>\n/login: goto('/login')\n</steps>" in _text(model.calls[0][1])
    assert " steps=1 " in update["events"][0].detail


async def test_the_write_message_shows_paths_not_the_origin(sandbox_settings: Settings) -> None:
    # tests/data/snapshots were recorded from a ShopFlow on port 8765
    settings = sandbox_settings.model_copy(
        update={"target_base_url": HttpUrl("http://127.0.0.1:8765")}
    )
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    await _node(model, settings, ScriptedGate(PASSED), FakeBrowser())(STATE)
    write = _text(model.calls[-1][1])
    assert "http://127.0.0.1:8765" not in write
    assert "Page URL: /login" in write


def test_checks_go_into_the_write_message_only_when_there_are_any() -> None:
    assert "<checks>" not in write_message(PLAN, [LOGIN_PAGE])
    fact = '/: "Sort by" (combobox) has value "name_desc"'
    message = write_message(PLAN, [LOGIN_PAGE], "<knowledge>k</knowledge>", [fact], ["step"])
    assert "<steps>\nstep\n</steps>\n\n<checks>" in message
    assert f"<checks>\n{fact}\n</checks>\n\n<knowledge>" in message


async def test_a_verify_call_reaches_the_writer(sandbox_settings: Settings) -> None:
    async def explorer(_: TestPlan) -> Explored:
        args = {"type": "combobox", "element": "Size", "target": "e3", "value": "Medium"}
        answer = '### Error\nExpected value "Medium", but got "m"'
        call = ToolCall(name="browser_verify_value", args=json.dumps(args), result_excerpt=answer)
        return [LOGIN_PAGE], [call], [], None

    model = fake_model(script_call(DRAFT))
    node = make_automation_node(
        model,
        EXPLORE,
        WRITE,
        settings=sandbox_settings,
        tools_factory=FakeBrowser(),
        gate=ScriptedGate(PASSED),
        ollama=True,
        explorer=explorer,
    )
    update = await node(STATE)
    assert '"Size" (combobox) has value "m", not "Medium"' in _text(model.calls[0][1])
    assert " checks=1 " in update["events"][0].detail


# ---- schema errors name the rejected value (KAN-27: the role list hid it) ----------------


def _generic_heading_draft() -> dict[str, Any]:
    elements = [dict(e) for e in LOGIN_PAGE_DATA["elements"]]
    # no name: nothing to repair it into, so the role check rejects it
    elements[0] = {**elements[0], "locator": {"target": {"role": "generic"}}}
    return {**DRAFT, "pages": [{**LOGIN_PAGE_DATA, "elements": elements}]}


@pytest.mark.parametrize("role", sorted(NOT_A_ROLE))
def test_a_snapshot_line_with_a_name_becomes_a_text_locator(role: str) -> None:
    # KAN-27: the model wrote generic "Sort by" as a role on both attempts, despite prompt v3
    locator = OllamaLocator.model_validate({"role": role, "name": "Sort by", "exact": False})
    assert (locator.strategy, locator.value, locator.exact) == ("text", "Sort by", False)
    assert locator.role is None and locator.name is None


def test_a_real_role_or_a_second_strategy_is_not_repaired() -> None:
    assert OllamaLocator.model_validate({"role": "combobox", "name": "Sort by"}).strategy == "role"
    with pytest.raises(ValidationError, match="role"):  # left as is: still not a role
        OllamaLocator.model_validate({"role": "generic", "name": "Sort by", "label": "Sort"})


def test_an_action_without_steps_is_dropped() -> None:
    # KAN-27: the model wrote an action with "steps": [] on both attempts
    empty = {"name": "sortBy", "params": [], "steps": []}
    data = {**LOGIN_PAGE_DATA, "actions": [*LOGIN_PAGE_DATA["actions"], empty]}
    page = OllamaPageModel.model_validate(data)
    assert [a.name for a in page.actions] == [a["name"] for a in LOGIN_PAGE_DATA["actions"]]


def test_an_action_with_steps_missing_is_still_rejected() -> None:
    data = {**LOGIN_PAGE_DATA, "actions": [{"name": "sortBy"}]}
    with pytest.raises(ValidationError, match="steps"):
        OllamaPageModel.model_validate(data)


def test_only_the_ollama_schema_repairs() -> None:
    # ollama-fixes 1.13 / 1.15 apply to Ollama answers only; the plain models never repair
    with pytest.raises(ValidationError, match="role"):
        Locator.model_validate({"role": "generic", "name": "Sort by"})
    empty = {"name": "sortBy", "params": [], "steps": []}
    with pytest.raises(ValidationError, match="steps"):
        PageModel.model_validate({**LOGIN_PAGE_DATA, "actions": [empty]})


def test_schema_error_text_names_the_value_and_hints() -> None:
    with pytest.raises(ValidationError) as caught:
        AutomationDraft.model_validate(_generic_heading_draft())
    text = schema_error_text(caught.value)
    assert text.startswith("pages.0.elements.0.locator.target.role: 'generic' is not allowed")
    assert "is not a role: use text" in text
    assert "alertdialog" not in text  # not the list of 59 roles
    assert text.count("pages.0.elements.0.locator.target.role") == 1  # `| None` half dropped


def test_schema_error_text_without_a_hint_for_other_values() -> None:
    draft = _generic_heading_draft()
    draft["pages"][0]["elements"][0]["locator"]["target"]["role"] = "banana"
    with pytest.raises(ValidationError) as caught:
        AutomationDraft.model_validate(draft)
    text = schema_error_text(caught.value)
    assert "'banana' is not allowed" in text and "is not a role" not in text


def test_schema_error_text_finds_a_wrapped_error_and_caps_the_list() -> None:
    with pytest.raises(ValidationError) as caught:
        AutomationDraft.model_validate({"pages": [{}] * 4, "scripts": [{}] * 4})
    wrapped = RuntimeError("parse failed")
    wrapped.__cause__ = caught.value
    text = schema_error_text(wrapped)
    assert text.count("; ") == MAX_SCHEMA_ERRORS  # 5 lines + "... and N more"
    assert text.endswith("more")
    assert schema_error_text(ValueError("plain")) == "plain"


async def test_a_role_that_is_not_one_is_named_in_retry_and_error(
    sandbox_settings: Settings,
) -> None:
    bad = _generic_heading_draft()
    model = fake_model(*_explore_turns(), script_call(bad), script_call(bad))
    with pytest.raises(AutomationAgentError) as caught:
        await _node(model, sandbox_settings, ScriptedGate(), FakeBrowser())(STATE)
    retry = _text(model.calls[-1][-1])
    assert "'generic' is not allowed" in retry and "is not a role" in retry
    assert "'generic' is not allowed" in str(caught.value)  # the CLI user sees it too


# ---- RAG: background per scenario, in the write message only (plug and play) ------------


async def test_knowledge_per_scenario_goes_into_the_write_message(
    sandbox_settings: Settings,
) -> None:
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    fake = FakeRetriever(default=[chunk("TC-AUTH-001", "Expected: /inventory.html is shown")])
    node = make_automation_node(
        model,
        EXPLORE,
        WRITE,
        settings=sandbox_settings,
        tools_factory=FakeBrowser(),
        gate=ScriptedGate(PASSED),
        retriever=fake,
        ollama=True,
    )

    update = await node(STATE)

    assert [q for q, _ in fake.seen] == plan_query(PLAN)  # one query per scenario
    assert fake.seen[0][0].startswith("Valid login")
    assert all(k == sandbox_settings.knowledge_top_k for _, k in fake.seen)
    write = _text(model.calls[-1][1])
    assert write.rindex("</page>") < write.index("<knowledge>")
    assert write.count("[TC-AUTH-001]") == 1  # same chunk for both scenarios: merged
    explore_human = _text(model.calls[0][1])
    assert "<knowledge>" not in explore_human  # exploration stays lean
    assert update["events"][0].detail.endswith("gate=passed knowledge=TC-AUTH-001")


async def test_without_a_retriever_the_write_message_has_no_knowledge(
    sandbox_settings: Settings,
) -> None:
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)
    assert "<knowledge>" not in _text(model.calls[-1][1])
    assert "knowledge=" not in update["events"][0].detail


# ---- one tool call per explore turn (SHOP-17: qwen2.5 sent 16 in one turn, 2026-12-09) --------


def _calls(*names: str) -> list[dict[str, Any]]:
    return [
        {"name": n, "args": {}, "id": f"c{i}", "type": "tool_call"} for i, n in enumerate(names)
    ]


def test_only_the_first_tool_call_of_a_turn_is_kept() -> None:
    turn = AIMessage(
        "", id="m1", tool_calls=_calls("browser_navigate", "browser_find", "browser_click")
    )
    trimmed = first_tool_call_only(turn)
    assert trimmed is not None
    assert [c["name"] for c in trimmed.tool_calls] == ["browser_navigate"]
    assert trimmed.id == "m1"  # same id: add_messages replaces the message in the state


def test_a_turn_with_one_or_no_tool_call_is_left_alone() -> None:
    assert first_tool_call_only(AIMessage("", tool_calls=_calls("browser_snapshot"))) is None
    assert first_tool_call_only(AIMessage("explored: login")) is None


def test_dropped_calls_leave_no_tool_use_block_behind() -> None:
    # Anthropic puts each call in the content too; a tool_use without a result is an API error
    content: list[str | dict[str, Any]] = [
        {"type": "text", "text": "Opening the login page."},
        {"type": "tool_use", "id": "c0", "name": "browser_navigate", "input": {}},
        {"type": "tool_use", "id": "c1", "name": "browser_snapshot", "input": {}},
    ]
    turn = AIMessage(content, tool_calls=_calls("browser_navigate", "browser_snapshot"))
    trimmed = first_tool_call_only(turn)
    assert trimmed is not None
    assert [b["type"] for b in trimmed.content if isinstance(b, dict)] == ["text", "tool_use"]


async def test_a_batched_turn_runs_one_tool_and_the_model_sees_its_result(
    sandbox_settings: Settings,
) -> None:
    batched = AIMessage(
        "",
        tool_calls=[
            {
                "name": "browser_navigate",
                "args": {"url": "http://127.0.0.1:8000/login"},
                "id": "c1",
            },
            {"name": "browser_snapshot", "args": {}, "id": "c2"},
            {"name": "browser_snapshot", "args": {}, "id": "c3"},
        ],
        usage_metadata={"input_tokens": 700, "output_tokens": 90, "total_tokens": 790},
    )
    model = fake_model(
        batched, tool_turn("browser_snapshot", {}, "c4"), final_turn(), script_call(DRAFT)
    )
    browser = FakeBrowser()

    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), browser)(STATE)

    assert [c[0] for c in browser.calls] == ["browser_navigate", "browser_snapshot"]
    assert [c.name for c in update["tool_calls"]] == ["browser_navigate", "browser_snapshot"]
    second_turn_input = model.calls[1]
    assert [len(m.tool_calls) for m in second_turn_input if isinstance(m, AIMessage)] == [1]


def _snap(path: str, tag: str) -> str:
    return f"### Page\n- Page URL: http://127.0.0.1:8000{path}\n### Snapshot\n{tag}"


def test_the_newest_snapshot_of_each_page_in_first_visit_order() -> None:
    # SHOP-17, 2026-12-10: Cart twice + the last-6 cut-off lost Login
    seen = [
        _snap("/login", "login"),
        _snap("/inventory", "products-1"),
        _snap("/cart", "cart-1"),
        _snap("/checkout", "info"),
        _snap("/checkout/overview", "overview"),
        _snap("/checkout/complete", "complete"),
        _snap("/inventory/", "products-2"),  # a trailing slash is the same page
        _snap("/cart?x=1", "cart-2"),
    ]
    kept = latest_per_page(seen, limit=8)
    assert [s.rsplit("\n", 1)[1] for s in kept] == [
        "login",
        "products-2",
        "cart-2",
        "info",
        "overview",
        "complete",
    ]


def test_with_too_many_pages_the_most_recently_visited_stay() -> None:
    seen = [_snap(f"/p{i}", f"p{i}") for i in range(5)] + [_snap("/p0", "p0-again")]
    kept = latest_per_page(seen, limit=3)
    assert [s.rsplit("\n", 1)[1] for s in kept] == ["p0-again", "p3", "p4"]


def test_a_snapshot_without_a_url_is_kept_as_its_own_page() -> None:
    assert latest_per_page(["### Snapshot\na", "### Snapshot\nb"]) == [
        "### Snapshot\na",
        "### Snapshot\nb",
    ]


def test_schema_errors_name_the_page_and_explain_an_empty_one() -> None:
    answer = {
        **DRAFT,
        "pages": [*DRAFT["pages"], {"name": "LoginPage", "url_path": "/login", "elements": []}],
    }
    with pytest.raises(ValidationError) as caught:
        AutomationDraft.model_validate(answer)
    index = len(DRAFT["pages"])
    text = schema_error_text(caught.value, answer)
    assert f"pages.{index} (LoginPage).elements: a page object needs at least 1 element" in text
    assert "pages.0" not in text


# ---- hosted models (ollama=False): original answer format, no Ollama-only workarounds


async def test_a_hosted_model_answers_in_the_hosted_format(sandbox_settings: Settings) -> None:
    model = fake_model(*_explore_turns(), script_call(hosted_draft(DRAFT)))
    gate = ScriptedGate(PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser(), ollama=False)(STATE)

    ollama_model = fake_model(*_explore_turns(), script_call(DRAFT))
    same = await _node(ollama_model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)
    assert [p.code for p in update["pages"]] == [p.code for p in same["pages"]]


async def test_a_hosted_model_failing_twice_keeps_nothing(sandbox_settings: Settings) -> None:
    # the Ollama answer format is a schema error for a hosted model; no _failed record (1.25)
    model = fake_model(*_explore_turns(), script_call(DRAFT), script_call(DRAFT))

    with pytest.raises(AutomationAgentError, match=r"gate: schema,schema\)") as caught:
        await _node(model, sandbox_settings, ScriptedGate(), FakeBrowser(), ollama=False)(STATE)
    assert "sent and answered" not in str(caught.value)
    assert not (sandbox_settings.sandbox_dir / "_failed").exists()


async def test_a_hosted_model_call_failing_mid_exploration_ends_the_run(
    sandbox_settings: Settings,
) -> None:
    # keeping the snapshots taken so far is Ollama only (1.23)
    turns = [tool_turn("browser_snapshot", {}, "c1")]
    model = _AbortsOnCall(messages=iter([*turns, script_call(hosted_draft(DRAFT))]), abort_on=2)

    with pytest.raises(AutomationAgentError, match=r"^exploration stopped: the model call"):
        await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser(), ollama=False)(
            STATE
        )
