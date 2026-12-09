"""Automation Agent with a scripted model, fake browser tools and a scripted gate.

No browser, no Node, no network: the gate itself is tested in tests/automation/test_gate.py.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage, ToolMessage
from ollama import ResponseError
from pydantic import HttpUrl

from agentic_qa.agents.automation import (
    AutomationAgentError,
    collect,
    make_automation_node,
    to_scripts,
)
from agentic_qa.automation.gate import PASSED, GateResult
from agentic_qa.config import Settings
from agentic_qa.graph import AsyncNode
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    AutomationDraft,
    GeneratedScript,
    PageModel,
    Scenario,
    ScriptDraft,
    TestPlan,
    WorkflowState,
)
from tests.data.generated_specs import GOOD_SC1, GOOD_SC2, LOGIN_PAGE_DATA, PRODUCTS_PAGE_DATA
from tests.fakes import (
    LOGIN_PAGE,
    FakeBrowser,
    ToolCallingFake,
    fake_model,
    final_turn,
    script_call,
    tool_turn,
)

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
    model: ToolCallingFake, settings: Settings, gate: ScriptedGate, browser: FakeBrowser
) -> AsyncNode:
    return make_automation_node(
        model, EXPLORE, WRITE, settings=settings, tools_factory=browser, gate=gate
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
        "attempt=1 scripts=2 page_objects=1 snapshots=1 tool_calls=2 gate=passed"
    )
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

    with pytest.raises(
        AutomationAgentError, match=r"after 2 attempts \(gate: tsc,tsc\): \(tsc\) type error$"
    ):
        await _node(model, sandbox_settings, ScriptedGate(failed, failed), FakeBrowser())(STATE)
    assert not (sandbox_settings.sandbox_dir / "run-abc").exists()  # no failed code on disk
    assert len(model.calls) == 5  # 3 explore + 2 write, then stop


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


async def test_a_failed_model_call_in_exploration_is_an_agent_error(
    sandbox_settings: Settings,
) -> None:
    model, browser, gate = _AbortingModel(messages=iter([])), FakeBrowser(), ScriptedGate()
    with pytest.raises(AutomationAgentError, match="token repeat limit"):
        await _node(model, sandbox_settings, gate, browser)(STATE)
    assert browser.opened == 1 and gate.seen == []  # browser closed normally; no gate run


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
