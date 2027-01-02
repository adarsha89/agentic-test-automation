"""The exploration subgraph in the main graph: workers, their results, and what the write step
gets from them. A scripted model and a fake browser: no network."""

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.types import Command
from pydantic import SecretStr

from agentic_qa.agents.automation import AutomationAgentError, make_automation_node
from agentic_qa.agents.explore_and_enhance_scenarios import ExploredScenario
from agentic_qa.agents.orchestrator_worker import build_explore_graph, make_explore_scenarios_node
from agentic_qa.agents.stubs import stub_nodes
from agentic_qa.automation.exploration import load_snapshots
from agentic_qa.automation.gate import PASSED
from agentic_qa.automation.locators import add_locator, locator_data
from agentic_qa.config import Settings
from agentic_qa.engine.compose import render_prompt
from agentic_qa.engine.config import EngineConfig, TargetUser
from agentic_qa.graph import build_graph, make_checkpointer
from agentic_qa.prompts.registry import prompt_name
from agentic_qa.state import AutomationTestCase, Scenario, WorkflowState
from tests.agents.test_automation import DRAFT, PLAN, STATE, WRITE, ScriptedGate
from tests.agents.test_explore_and_enhance_scenarios import (
    BUTTON,
    DONE,
    EXPLORE,
    LOGIN,
    LoginPages,
    login_turns,
    turns,
)
from tests.fakes import ToolCallingFake, TwoPages, fake_model, final_turn, script_call


def explored(scenario: Scenario, *, ok: bool = True) -> ExploredScenario:
    case = AutomationTestCase(
        scenario_id=scenario.id,
        title=scenario.title,
        relative_priority=1,
        description="d",
        steps=("Open /login",),
    )
    return ExploredScenario(
        test_case=case if ok else None,
        error="" if ok else "the model stopped",
        snapshots=[scenario.id],
        calls=[],
        usage=[],
    )


START: dict[str, Any] = {
    "plan": PLAN,
    "scenarios": [],
    "completed": [],
    "results": [],
    "report": "",
}


async def test_results_are_in_the_plans_order_whoever_finishes_first() -> None:
    async def explore(scenario: Scenario) -> ExploredScenario:
        await asyncio.sleep(0.02 if scenario.id == "SC-1" else 0)
        return explored(scenario, ok=scenario.id != "SC-2")

    final = await build_explore_graph(explore).ainvoke(START)  # type: ignore[call-overload]
    assert [r.scenario.id for r in final["results"]] == ["SC-1", "SC-2"]
    assert "Relative priority: 1\n\nd\n\n### Steps\n\n1. Open /login" in final["report"]
    assert "Not drafted: the model stopped" in final["report"]


@pytest.mark.parametrize("workers", [1, 2])
async def test_only_so_many_browsers_at_once(sandbox_settings: Settings, workers: int) -> None:
    second = TargetUser(name="b", username="b", password=SecretStr("s3cret-demo"), parallel=True)
    users = (*sandbox_settings.target_users, second)  # each browser needs a user of its own
    settings = sandbox_settings.model_copy(
        update={"explore_workers": workers, "target_users": users}
    )
    open_now, most = 0, 0

    class Counting(TwoPages):
        async def on_open(self) -> None:
            nonlocal open_now, most
            open_now += 1
            most = max(most, open_now)
            await asyncio.sleep(0.02)

        async def on_close(self) -> None:
            nonlocal open_now
            open_now -= 1

    node = make_explore_scenarios_node(
        ByScenario(messages=iter([])), EXPLORE, settings=settings, tools_factory=Counting()
    )
    update = await node(STATE)
    assert most == workers and open_now == 0
    assert [c.scenario_id for c in update["test_cases"]] == ["SC-1", "SC-2"]


class ByScenario(ToolCallingFake):
    """Answers by how far the conversation is, so workers may interleave."""

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        done = sum(1 for m in messages if m.type == "tool")
        answer = [*turns(), DONE][done]
        return ToolCallingFake(messages=iter([answer]))._generate(messages, *args, **kwargs)


async def test_the_node_leaves_test_cases_locators_and_pages(sandbox_settings: Settings) -> None:
    folder = sandbox_settings.sandbox_dir / "run-abc"
    add_locator(folder / "locators.json", LOGIN, "old", "old()")  # of an earlier exploration
    model = fake_model(*turns(), DONE, *turns(), DONE)
    node = make_explore_scenarios_node(
        model, EXPLORE, settings=sandbox_settings, tools_factory=TwoPages()
    )
    update = await node(STATE)
    assert len(load_snapshots(folder)) == 4
    assert "old()" not in (folder / "locators.json").read_text()
    assert "## SC-2: Wrong password" in (folder / "test_cases.md").read_text()
    assert update["events"][0].detail == (
        "scenarios=2 test_cases=2 snapshots=4 locators=1 tool_calls=4 unconfirmed_checks=2"
    )


def _explores(monkeypatch: pytest.MonkeyPatch, *fails: str) -> None:
    async def fake(_m: Any, _t: Any, _p: Any, scenario: Scenario, *_: Any, **__: Any) -> Any:
        found = explored(scenario)
        if scenario.id in fails:  # drafted, but not every step was seen in the app
            found = replace(found, coverage_problems=("Step 2: Type the username",))
        return found

    monkeypatch.setattr("agentic_qa.agents.orchestrator_worker.explore_scenario", fake)


async def test_one_explored_test_case_is_enough(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _explores(monkeypatch, "SC-1")
    node = make_explore_scenarios_node(
        fake_model(), EXPLORE, settings=sandbox_settings, tools_factory=TwoPages()
    )
    update = await node(STATE)
    assert [c.scenario_id for c in update["test_cases"]] == ["SC-2"]
    (missing,) = update["dropped_tests"]
    assert (missing.scenario_id, missing.stage) == ("SC-1", "explore")
    assert missing.reason == "Step 2: Type the username"
    assert "test_cases=1 " in update["events"][0].detail
    assert " dropped=SC-1" in update["events"][0].detail


@pytest.mark.parametrize(
    ("fails", "least"), [(("SC-1", "SC-2"), 1), (("SC-1",), 2), (("SC-1",), 9)]
)
async def test_too_few_explored_test_cases_end_the_run(
    sandbox_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    fails: tuple[str, ...],
    least: int,
) -> None:
    _explores(monkeypatch, *fails)
    settings = sandbox_settings.model_copy(update={"min_explored_test_cases": least})
    node = make_explore_scenarios_node(
        fake_model(), EXPLORE, settings=settings, tools_factory=TwoPages()
    )
    with pytest.raises(AutomationAgentError, match="could not prove .*SC-1: Step 2"):
        await node(STATE)


async def test_a_plan_smaller_than_the_minimum_needs_all_of_its_own(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _explores(monkeypatch)
    settings = sandbox_settings.model_copy(update={"min_explored_test_cases": 9})
    node = make_explore_scenarios_node(
        fake_model(), EXPLORE, settings=settings, tools_factory=TwoPages()
    )
    update = await node(STATE)
    assert len(update["test_cases"]) == 2 and update["dropped_tests"] == ()


async def test_no_page_at_all_ends_the_run(sandbox_settings: Settings) -> None:
    node = make_explore_scenarios_node(
        fake_model(*[final_turn("")] * 8),
        EXPLORE,
        settings=sandbox_settings,
        tools_factory=TwoPages(),
    )
    with pytest.raises(AutomationAgentError, match="no page snapshot .*SC-1: "):
        await node(STATE)


async def test_what_is_not_the_models_fault_is_raised_as_it_was(sandbox_settings: Settings) -> None:
    class Cancelled(ToolCallingFake):  # the server's token meter stops a run like this
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            raise PermissionError("budget used up")

    node = make_explore_scenarios_node(
        Cancelled(messages=iter([])), EXPLORE, settings=sandbox_settings, tools_factory=TwoPages()
    )
    with pytest.raises(PermissionError, match="budget used up"):
        await node(STATE)


async def test_a_run_that_never_logs_in_stops_at_the_first_scenario(
    sandbox_settings: Settings,
) -> None:
    from agentic_qa_server.worker.runs import _plain

    model, browser = fake_model(turns()[0], *login_turns("a", 1), DONE), LoginPages()
    node = make_explore_scenarios_node(
        model, EXPLORE, settings=sandbox_settings, tools_factory=browser
    )
    with pytest.raises(AutomationAgentError, match="could not log in .*SC-1: 1 failed") as raised:
        await node(STATE)
    assert browser.opened == 1 and raised.value.usage  # SC-2 is not explored
    assert "saw only the login page. No tests were written" in _plain(raised.value)


# ---- in the main graph -------------------------------------------------------------------------


class Turns(BaseCallbackHandler):
    def __init__(self) -> None:
        self.models = 0

    def on_chat_model_start(self, *_: Any, **__: Any) -> None:
        self.models += 1


async def test_the_main_graph_explores_once_then_writes_from_it(sandbox_settings: Settings) -> None:
    model = fake_model(*turns(), DONE, *turns(), DONE, script_call(DRAFT), script_call(DRAFT))
    browser = TwoPages()
    nodes = replace(
        stub_nodes(statuses=["passed"]),
        test_design=lambda state: {"plan": PLAN},
        explore_scenarios=make_explore_scenarios_node(
            model, EXPLORE, settings=sandbox_settings, tools_factory=browser
        ),
        automation=make_automation_node(
            model,
            EXPLORE,
            WRITE,
            settings=sandbox_settings,
            tools_factory=browser,
            gate=ScriptedGate(PASSED, PASSED),
            ollama=True,
            explored_before=True,
        ),
    )
    saver, counted = make_checkpointer(), Turns()
    graph = build_graph(nodes, checkpointer=saver, max_heal_rounds=1, max_clarification_rounds=1)
    config: Any = {"configurable": {"thread_id": "run-abc"}, "callbacks": [counted]}
    start = WorkflowState(run_id="run-abc", story_id="KAN-1", story="s")
    out = await graph.ainvoke(start, config, version="v2")

    assert out.interrupts[0].value["kind"] == "approve_scripts"
    assert [e.node for e in out.value.events] == ["requirement", "explore_scenarios", "automation"]
    assert counted.models == 7  # the run's callbacks (token budget, tracing) see the workers
    assert set(saver.storage["run-abc"]) == {""}  # the subgraph writes no checkpoints
    assert browser.opened == 2  # one per scenario, none for writing
    sent = str(model.calls[-1][-1].content)
    assert (
        "<test_cases>\nSC-1: Valid login shows Products\nLogs in and sees Products.\n1. Open /login"
        in sent
    )
    data = '{"target": {"role": "button", "name": "Login"}}'
    # the page is a path: specs must use relative URLs
    assert f"<locators>\n/login: Login button: {BUTTON} -> {data}\n</locators>" in sent
    assert "<steps>" not in sent
    assert "test_cases=2 locators=1" in out.value.events[-1].detail
    # where exploring has always kept them (D45): failure analysis and healing read these
    folder = sandbox_settings.sandbox_dir / "run-abc"
    assert [p.name for p in sorted((folder / "snapshots").iterdir())] == ["01.md", "02.md"]

    # sent back with a comment: written again from the same exploration
    comment = {"approved": False, "reviewer": "qa", "change_requested": True, "comment": "shorter"}
    out = await graph.ainvoke(Command(resume=comment), config, version="v2")
    assert browser.opened == 2 and counted.models == 8
    again = str(model.calls[-1][-1].content)
    assert "<locators>" in again and "<review_comments>\n1. shorter" in again


async def test_writing_without_the_explored_pages_says_so(sandbox_settings: Settings) -> None:
    node = make_automation_node(
        fake_model(),
        EXPLORE,
        WRITE,
        settings=sandbox_settings,
        tools_factory=TwoPages(),
        gate=ScriptedGate(),
        ollama=True,
        explored_before=True,
    )
    with pytest.raises(AutomationAgentError, match="no page snapshot"):
        await node(STATE)


@pytest.mark.parametrize(
    ("values", "used"),
    [
        ({"llm_provider": "ollama", "explore_subgraph": True}, True),
        ({"llm_provider": "ollama"}, False),
        (
            {
                "llm_provider": "anthropic",
                "anthropic_api_key": SecretStr("k"),
                "explore_subgraph": True,
            },
            True,
        ),
    ],
)
def test_any_run_that_asks_for_it(values: Mapping[str, Any], used: bool) -> None:
    config = EngineConfig(chat_model="m", **values)
    assert config.uses_explore_subgraph is used
    prompt = render_prompt("automation_explore", {}, ollama=True, config=config)
    assert prompt.version_id.startswith("automation_explore_scenario@") is used
    name = prompt_name("automation_explore", ollama=True, explore_subgraph=used)
    assert (name == "automation_explore_scenario") is used


# ---- locators.json -> page object data -------------------------------------------------------


@pytest.mark.parametrize(
    ("locator", "data"),
    [
        (BUTTON, '{"target": {"role": "button", "name": "Login"}}'),
        ("getByTestId('cart-link')", '{"target": {"test_id": "cart-link"}}'),
        ("getByText('It\\'s here', { exact: true })", '{"target": {"text": "It\'s here"}}'),
        (
            "getByRole('article').filter({ hasText: 'Mug' }).getByRole('button')",
            '{"target": {"role": "button"}, "within": {"role": "article"}, '
            '"within_has_text": "Mug"}',
        ),
        ("getByRole('button', { name: 'Add' }).nth(2)", None),
        ("getByText(/total/)", None),
        ("locator('#x')", None),
        ("getByText('a'); page.close()", None),
    ],
)
def test_a_locator_as_the_writer_must_answer_it(locator: str, data: str | None) -> None:
    assert locator_data(locator) == data


async def test_claude_explores_two_at_once_without_the_summary(
    sandbox_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude refuses the summary's system message in the middle of a conversation."""

    def no_summary(*_: Any) -> Any:
        raise AssertionError("the summarizer is for a small context only")

    monkeypatch.setattr(
        "agentic_qa.agents.explore_and_enhance_scenarios.make_summarizer", no_summary
    )
    settings = sandbox_settings.model_copy(
        update={
            "llm_provider": "anthropic",
            "anthropic_api_key": SecretStr("k"),
            "explore_subgraph": True,
            "explore_workers": 2,
        }
    )
    node = make_explore_scenarios_node(
        ByScenario(messages=iter([])), EXPLORE, settings=settings, tools_factory=TwoPages()
    )
    update = await node(STATE)
    assert [c.scenario_id for c in update["test_cases"]] == ["SC-1", "SC-2"]
