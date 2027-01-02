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
    BUDGET_SPENT,
    GATE_HINTS,
    MAX_SCHEMA_ERRORS,
    NO_ANSWER,
    AutomationAgentError,
    Explored,
    answer_in_text,
    collect,
    first_tool_call_only,
    gate_error_text,
    latest_per_page,
    make_automation_node,
    refusal_text,
    refuse_typed_passwords,
    schema_error_text,
    to_pages,
    to_scripts,
    with_codes,
    with_pages,
    write_message,
)
from agentic_qa.automation.gate import PASSED, GateProblem, GateResult
from agentic_qa.config import Settings
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import AsyncNode
from agentic_qa.knowledge import plan_query
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    NOT_A_ROLE,
    AutomationDraft,
    GeneratedScript,
    Locator,
    OllamaAutomationDraft,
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
    structured_call,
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
        self, folder: Path, scripts: Sequence[GeneratedScript], settings: EngineConfig
    ) -> GateResult:
        self.seen.append((folder, sorted(p.name for p in folder.glob("*.spec.ts"))))
        return next(self.results)


def _node(
    model: ToolCallingFake,
    settings: EngineConfig,
    gate: ScriptedGate,
    browser: FakeBrowser,
    *,
    ollama: bool = True,
    write_tools: bool = False,
) -> AsyncNode:
    """ollama=True by default: most tests here cover the Ollama answer format and its
    workarounds (DRAFT is in that format). Hosted-model tests pass ollama=False.
    write_tools=False by default: the tool-free write call; the browser tests pass True."""
    return make_automation_node(
        model,
        EXPLORE,
        WRITE,
        settings=settings,
        tools_factory=browser,
        gate=gate,
        ollama=ollama,
        write_tools=write_tools,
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


# The gate output of SHOP-11 (2026-12-17): Claude sent the same code on both attempts.
WEB_FIRST = "playwright/prefer-web-first-assertions"
SHOP_11 = GateResult(
    ok=False,
    stage="eslint",
    errors="sc-2.spec.ts\n  3:24  error  Replace allTextContents() with toHaveText()  ...",
    problems=(
        GateProblem("sc-2.spec.ts", "Replace allTextContents() with toHaveText()", 3, WEB_FIRST),
        GateProblem("sc-4.spec.ts", "Replace allTextContents() with toHaveText()", 2, WEB_FIRST),
    ),
)
SHOP_11_FILES = {
    "sc-2.spec.ts": "import { test } from '../fixtures';\ntest('SC-2', async () => {\n"
    "  const names = await productsPage.productHeadings.allTextContents();\n});",
    "sc-4.spec.ts": "test('SC-4', async () => {\n"
    "  const names = await products.productHeadings.allTextContents();\n});",
}


def test_gate_error_text_quotes_the_failing_lines_and_says_how_to_fix_them() -> None:
    text = gate_error_text(SHOP_11, SHOP_11_FILES)
    assert text.startswith("(eslint) sc-2.spec.ts")  # the raw text stays first
    assert (
        "sc-2.spec.ts:3: const names = await productsPage.productHeadings.allTextContents();"
        in text
    )
    assert "sc-4.spec.ts:2: const names = await products.productHeadings.allTextContents();" in text
    assert text.count(f"- {WEB_FIRST}:") == 1  # one hint per rule
    assert "await expect(locator).toHaveText([...])" in text


def test_gate_error_text_gives_the_docs_of_a_rule_without_a_hint() -> None:
    url = "https://example.test/rules/other"
    other = GateProblem("sc-2.spec.ts", "Something", 3, "some/other-rule", url)
    nodocs = GateProblem("sc-2.spec.ts", "Else", 3, "no/docs")
    text = gate_error_text(GateResult(False, "eslint", "x", (other, nodocs)), SHOP_11_FILES)
    assert "sc-2.spec.ts:3: const names" in text  # still quoted
    assert f"- some/other-rule: see {url}" in text
    assert "no/docs" not in text.split("How to fix")[1]


def test_gate_error_text_quotes_tsc_lines_and_leaves_unplaced_errors_as_they_are() -> None:
    tsc = GateResult(
        ok=False,
        stage="tsc",
        errors="sc-2.spec.ts(3,5): error TS2304: x",
        problems=(GateProblem("sc-2.spec.ts", "x", 3, "TS2304"),),
    )
    assert "sc-2.spec.ts:3: const names" in gate_error_text(tsc, SHOP_11_FILES)
    plain = GateResult(ok=False, stage="tsc", errors="type error")
    assert gate_error_text(plain, SHOP_11_FILES) == "(tsc) type error"
    gone = GateResult(False, "eslint", "e", (GateProblem("gone.spec.ts", "x", 1, ""),))
    assert gate_error_text(gone, SHOP_11_FILES) == "(eslint) e"


def test_gate_error_text_keeps_quotes_and_hints_when_the_raw_text_is_long() -> None:
    long = GateResult(False, "eslint", SHOP_11.errors + "x" * 5000, SHOP_11.problems)
    text = gate_error_text(long, SHOP_11_FILES, 600)
    assert len(text) <= 600
    assert text.rstrip().endswith("never with a fixed list.")  # the hint survived the cut
    assert "sc-4.spec.ts:2:" in text


def test_the_unused_variable_of_shop_11_has_a_hint() -> None:
    # attempt 2 of SHOP-11 (trace 5b7f250c…): the assertion went, the variable stayed
    rule = "@typescript-eslint/no-unused-vars"
    unused = GateProblem("sc-2.spec.ts", "'names' is assigned a value but never used.", 3, rule)
    text = gate_error_text(GateResult(False, "eslint", "e", (unused,)), SHOP_11_FILES)
    assert f"- {rule}: {GATE_HINTS[rule]}" in text


def test_failing_specs_are_known_only_when_every_problem_is_in_a_spec() -> None:
    assert SHOP_11.failing_specs() == frozenset({"sc-2.spec.ts", "sc-4.spec.ts"})
    page = GateProblem("pages/products.page.ts", "x", 1)
    assert GateResult(False, "eslint", "e", (*SHOP_11.problems, page)).failing_specs() is None
    assert GateResult(False, "eslint", "e", (GateProblem("", "crash"),)).failing_specs() is None
    assert GateResult(False, "tsc", "type error").failing_specs() is None  # nothing placed
    assert PASSED.failing_specs() is None


def test_a_gate_result_survives_the_isolated_runner() -> None:
    result = GateResult(False, "eslint", "e", SHOP_11.problems, (("sc-2.spec.ts", "code"),))
    assert GateResult.from_json(json.loads(json.dumps(result.to_json()))) == result
    with pytest.raises(ValueError, match="unknown gate stage"):
        GateResult.from_json({**result.to_json(), "stage": "rm -rf"})


async def test_the_retry_quotes_the_eslint_line_and_the_hint(sandbox_settings: Settings) -> None:
    # a problem outside the specs (a page object): no repair, a whole new draft
    scripts, _ = to_scripts(PLAN, AutomationDraft.model_validate(DRAFT))
    first = scripts[0]
    failed = GateResult(
        ok=False,
        stage="eslint",
        errors="e",
        problems=(
            GateProblem(first.path, "Replace allTextContents()", 1, WEB_FIRST),
            GateProblem("pages/login.page.ts", "x", 1, "no-restricted-syntax"),
        ),
    )
    model = fake_model(*_explore_turns(), script_call(DRAFT), script_call(DRAFT))

    await _node(model, sandbox_settings, ScriptedGate(failed, PASSED), FakeBrowser())(STATE)

    retry = _text(model.calls[-1][-1])
    assert "Answer again with all page objects and all scripts" in retry
    assert f"{first.path}:1: {first.code.splitlines()[0].strip()}" in retry
    assert GATE_HINTS[WEB_FIRST] in retry


# ---- repair rounds: only the failing specs go back (SHOP-11, 2026-12-17) ------------------

UNUSED = "@typescript-eslint/no-unused-vars"
SC2_UNUSED = GOOD_SC2.replace(
    "  await loginPage.goto();\n",
    "  await loginPage.goto();\n  const names = await loginPage.username.allTextContents();\n",
)


# the line ESLint names: where the unused const is in SC2_UNUSED
NAMES_LINE = next(i for i, t in enumerate(SC2_UNUSED.splitlines(), 1) if "const names" in t)


def _unused(line: int = NAMES_LINE) -> GateResult:
    return GateResult(
        ok=False,
        stage="eslint",
        errors="sc-2.spec.ts\n  4:9  error  'names' is assigned a value but never used",
        problems=(GateProblem("sc-2.spec.ts", "'names' is never used.", line, UNUSED),),
    )


def repair_call(*scripts: tuple[str, str]) -> AIMessage:
    return structured_call(
        "ScriptRepair", {"scripts": [{"scenario_id": i, "code": c} for i, c in scripts]}
    )


def _shop11_draft() -> dict[str, Any]:
    return {**DRAFT, "scripts": [DRAFT["scripts"][0], {"scenario_id": "SC-2", "code": SC2_UNUSED}]}


async def test_a_failing_spec_is_repaired_alone(sandbox_settings: Settings) -> None:
    assert "const names" in SC2_UNUSED
    model = fake_model(
        *_explore_turns(), script_call(_shop11_draft()), repair_call(("SC-2", GOOD_SC2))
    )
    gate = ScriptedGate(_unused(), PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    ask = _text(model.calls[-1][-1])
    assert ask.startswith("These specs did not pass the checks: SC-2.")
    assert "const names = await loginPage.username.allTextContents();" in ask  # its own code
    assert f"sc-2.spec.ts:{NAMES_LINE}: const names" in ask and GATE_HINTS[UNUSED] in ask
    assert "<page_object>" in ask and "export class LoginPage" in ask
    assert "SC-1: valid login" not in ask  # the spec that passed is not sent again
    assert _text(model.calls[-1][1]).startswith("Story id: KAN-1")  # same cached prefix
    assert [s.code for s in update["scripts"]] == [GOOD_SC1, GOOD_SC2]
    folder = sandbox_settings.sandbox_dir / "run-abc"
    assert (folder / "sc-2.spec.ts").read_text() == GOOD_SC2
    assert update["events"][0].detail.startswith("attempt=1 ")
    assert update["events"][0].detail.endswith("repairs=1 gate=eslint,repair,passed")
    assert len(model.calls) == 5  # 3 explore + 1 draft + 1 repair


async def test_a_made_up_password_is_repaired_before_the_review(
    sandbox_settings: Settings,
) -> None:
    """SHOP-15, 2026-12-24: 'secret_sauce' passed the gate, the login then failed."""
    made_up = GOOD_SC1.replace("credentials.standard.password)", "'secret_sauce')")
    assert made_up != GOOD_SC1
    draft = {**DRAFT, "scripts": [{"scenario_id": "SC-1", "code": made_up}, DRAFT["scripts"][1]]}
    model = fake_model(*_explore_turns(), script_call(draft), repair_call(("SC-1", GOOD_SC1)))
    gate = ScriptedGate(PASSED, PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    ask = _text(model.calls[-1][-1])
    # SC-2 checks a refused login: its wrong password stays
    assert ask.startswith("These specs did not pass the checks: SC-1.")
    assert "add credentials to the test's fixtures" in ask
    assert [s.code for s in update["scripts"]] == [GOOD_SC1, GOOD_SC2]
    assert update["events"][0].detail.endswith("repairs=1 gate=checks,repair,passed")


def test_a_made_up_password_joins_the_problems_of_the_gate(sandbox_settings: Settings) -> None:
    made_up = GOOD_SC1.replace("credentials.standard.password)", "'secret_sauce')")
    draft = OllamaAutomationDraft.model_validate(DRAFT).to_draft()
    scripts = to_scripts(PLAN, with_codes(draft, {"SC-1": made_up}))[0]
    pages = to_pages(draft, [LOGIN_PAGE])[0]
    both = refuse_typed_passwords(_unused(), scripts, pages, PLAN, sandbox_settings)
    assert both.failing_specs() == frozenset({"sc-1.spec.ts", "sc-2.spec.ts"})
    assert both.stage == "eslint"
    # your own app without test users has no fixture to use instead
    own = sandbox_settings.model_copy(update={"target_users": ()})
    assert refuse_typed_passwords(PASSED, scripts, pages, PLAN, own) is PASSED


def _pages(*data: dict[str, Any]) -> list[PageModel]:
    return [PageModel.model_validate(d) for d in data]


def test_a_repair_adds_to_a_page_object_and_removes_nothing() -> None:
    draft = OllamaAutomationDraft.model_validate(DRAFT).to_draft()
    extra = {"name": "orders", "locator": {"target": {"role": "link", "name": "Orders"}}}
    (sent,) = _pages({"name": "LoginPage", "url_path": "/login", "elements": [extra]})
    login = with_pages(draft, [sent], {"SC-1"}).pages[0]
    assert [e.name for e in login.elements] == [
        *(e["name"] for e in LOGIN_PAGE_DATA["elements"]),
        "orders",
    ]
    assert login.actions == draft.pages[0].actions
    assert with_pages(draft, [], {"SC-1"}) is draft


def test_a_repair_does_not_change_what_a_passed_test_uses() -> None:
    draft = OllamaAutomationDraft.model_validate(DRAFT).to_draft()
    other = {"name": "signIn", "locator": {"target": {"text": "Login"}}}
    (sent,) = _pages({"name": "LoginPage", "url_path": "/login", "elements": [other]})
    with pytest.raises(ValueError, match="LoginPage.signIn is used by a test that passed"):
        with_pages(draft, [sent], {"SC-1"})  # SC-2 passed with it
    changed = with_pages(draft, [sent], {"SC-1", "SC-2"}).pages[0]
    assert next(e for e in changed.elements if e.name == "signIn").locator.target.text == "Login"


async def test_a_repair_answer_for_other_scenarios_is_ignored(sandbox_settings: Settings) -> None:
    model = fake_model(
        *_explore_turns(),
        script_call(_shop11_draft()),
        repair_call(("SC-1", "broken")),  # not asked for: SC-1 stays as it passed
        repair_call(("SC-2", GOOD_SC2)),
    )
    gate = ScriptedGate(_unused(), PASSED)

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    assert [s.code for s in update["scripts"]] == [GOOD_SC1, GOOD_SC2]
    assert update["events"][0].detail.endswith("repairs=2 gate=eslint,repair,eslint,repair,passed")


async def test_a_spec_still_failing_is_dropped_when_enough_passed(
    sandbox_settings: Settings,
) -> None:
    settings = sandbox_settings.model_copy(
        update={"max_repair_rounds": 1, "min_gated_fraction": 0.5}
    )
    model = fake_model(
        *_explore_turns(), script_call(_shop11_draft()), repair_call(("SC-2", SC2_UNUSED))
    )
    gate = ScriptedGate(_unused(), PASSED)  # the same code is not gated again

    update = await _node(model, settings, gate, FakeBrowser())(STATE)

    assert [s.scenario_ids for s in update["scripts"]] == [("SC-1",)]
    assert gate.seen[-1][1] == ["sc-1.spec.ts"]  # the gate passed without it
    detail = update["events"][0].detail
    assert detail.endswith("repairs=1 dropped=SC-2 gate=eslint,repair,eslint,passed")
    (missing,) = update["dropped_tests"]  # the reviewer is told
    assert missing.scenario_id == "SC-2" and missing.title and missing.reason


class Temperatures(ToolCallingFake):
    """Notes the temperature of every call."""

    temperature: float | None = None
    used: list[float | None] = []

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        self.used.append(self.temperature)
        return super()._generate(*args, **kwargs)


SAME = ("SC-2", SC2_UNUSED)


@pytest.mark.parametrize(("ollama", "warm"), [(True, 0.4), (False, None)])
async def test_the_same_code_again_is_asked_for_once_more_and_warmer(
    sandbox_settings: Settings, ollama: bool, warm: float | None
) -> None:
    draft = _shop11_draft() if ollama else hosted_draft(_shop11_draft())
    turns = [*_explore_turns(), script_call(draft), repair_call(SAME)]
    model = Temperatures(messages=iter([*turns, repair_call(("SC-2", GOOD_SC2))]), used=[])
    gate = ScriptedGate(_unused(), PASSED)
    update = await _node(model, sandbox_settings, gate, FakeBrowser(), ollama=ollama)(STATE)

    assert [s.code for s in update["scripts"]] == [GOOD_SC1, GOOD_SC2]
    assert model.used == [None] * 5 + [warm]  # explore, draft and the first repair: as set
    assert "did not change the failing code" not in _text(model.calls[-2][-1])
    assert "did not change the failing code" in _text(model.calls[-1][-1])


async def test_twice_the_same_code_goes_on_to_a_warmer_attempt(sandbox_settings: Settings) -> None:
    turns = [*_explore_turns(), script_call(_shop11_draft()), repair_call(SAME), repair_call(SAME)]
    model = Temperatures(messages=iter([*turns, script_call(DRAFT)]), used=[])
    gate = ScriptedGate(_unused(), PASSED)  # max_repair_rounds is 3: the third is not used
    settings = sandbox_settings.model_copy(update={"min_gated_fraction": 0.75})  # 1 of 2: too few
    update = await _node(model, settings, gate, FakeBrowser())(STATE)

    assert update["events"][0].detail.startswith("attempt=2 ")
    assert model.used[-3:] == [None, 0.4, 0.4]


async def test_too_few_passing_specs_fail_the_run(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(
        update={"max_repair_rounds": 0, "max_write_attempts": 1, "min_gated_fraction": 0.75}
    )
    model = fake_model(*_explore_turns(), script_call(_shop11_draft()))

    with pytest.raises(AutomationAgentError, match=r"after 1 attempts \(gate: eslint\)"):
        await _node(model, settings, ScriptedGate(_unused()), FakeBrowser())(STATE)
    assert not (sandbox_settings.sandbox_dir / "run-abc").exists()


async def test_eslint_fixes_are_kept_in_the_scripts(sandbox_settings: Settings) -> None:
    fixed = GOOD_SC1.replace("valid login", "valid login (fixed)")
    gate = ScriptedGate(GateResult(ok=True, stage="passed", fixed=(("sc-1.spec.ts", fixed),)))
    model = fake_model(*_explore_turns(), script_call(DRAFT))

    update = await _node(model, sandbox_settings, gate, FakeBrowser())(STATE)

    assert update["scripts"][0].code == fixed  # the state holds what was gated
    assert " autofixed=sc-1.spec.ts " in update["events"][0].detail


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


async def test_every_refused_attempt_is_logged(
    sandbox_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    bad = script_call({**DRAFT, "scripts": []})
    model = fake_model(*_explore_turns(), bad, bad)
    with pytest.raises(AutomationAgentError, match="after 2 attempts"):
        await _node(model, sandbox_settings, ScriptedGate(), FakeBrowser())(STATE)
    assert "write attempt 1/2 refused: stage=schema" in caplog.text
    assert "write attempt 2/2 refused: stage=schema" in caplog.text


def test_the_log_says_when_an_answer_was_cut_off() -> None:
    raw = AIMessage(
        content="{",
        response_metadata={"done_reason": "length"},
        usage_metadata={"input_tokens": 10, "output_tokens": 6000, "total_tokens": 6010},
    )
    assert refusal_text("schema", raw, "not valid JSON") == (
        "stage=schema stop=length output_tokens=6000 error=not valid JSON"
    )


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


def test_schema_error_text_says_what_to_do_instead_of_a_goto_step() -> None:
    draft = _generic_heading_draft()
    step = {"element": "username", "op": "goto", "arg": "/checkout"}
    draft["pages"][0]["actions"] = [{"name": "open", "params": [], "steps": [step]}]
    with pytest.raises(ValidationError) as caught:
        AutomationDraft.model_validate(draft)
    text = schema_error_text(caught.value)
    assert "'goto' is not allowed as a step" in text and "checkoutPage.goto()" in text


@pytest.mark.parametrize(
    ("op", "hint"), [("navigate", "checkoutPage.goto()"), ("getText", "toHaveText")]
)
def test_schema_error_text_hints_for_invented_steps(op: str, hint: str) -> None:
    draft = _generic_heading_draft()
    step = {"element": "username", "op": op}
    draft["pages"][0]["actions"] = [{"name": "act", "params": [], "steps": [step]}]
    with pytest.raises(ValidationError) as caught:
        AutomationDraft.model_validate(draft)
    assert hint in schema_error_text(caught.value)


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


async def test_a_hosted_model_failing_twice_keeps_what_was_sent(
    sandbox_settings: Settings,
) -> None:
    # the Ollama answer format is a schema error for a hosted model; kept for diagnosis too
    # since SHOP-11 (1.25 was Ollama only)
    model = fake_model(*_explore_turns(), script_call(DRAFT), script_call(DRAFT))

    with pytest.raises(AutomationAgentError, match=r"gate: schema,schema\)") as caught:
        await _node(model, sandbox_settings, ScriptedGate(), FakeBrowser(), ollama=False)(STATE)
    assert "sent and answered" in str(caught.value)
    kept = sandbox_settings.sandbox_dir / "_failed" / "run-abc"
    assert sorted(p.name for p in kept.iterdir())[-1] == "write_prompt.md"
    assert not list(kept.glob("*.ts"))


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


def test_every_script_gets_the_story_tag_and_the_writer_is_told_it() -> None:
    scripts, problems = to_scripts(PLAN, AutomationDraft.model_validate(DRAFT))
    assert problems == [] and {s.tag for s in scripts} == {"@KAN-1"}
    assert write_message(PLAN, ["page"]).startswith("Story id: KAN-1\nStory tag: @KAN-1\n")


# ---- "Review the tests" sent the tests back with a comment (2026-12-17) --------------------


async def test_a_change_request_sends_the_reviewed_tests_and_the_comments(
    sandbox_settings: Settings,
) -> None:
    from agentic_qa.state import GeneratedScript

    reviewed = GeneratedScript(
        path="sc-1.spec.ts", scenario_ids=("SC-1",), code="// the reviewed test", tag="@KAN-1"
    )
    state = STATE.model_copy(
        update={
            "scripts": (reviewed,),
            "script_change_requests": ("use the menu", "also check the price"),
        }
    )
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(state)

    write = _text(model.calls[-1][1])
    assert "<previous_tests>\n// sc-1.spec.ts\n// the reviewed test" in write
    assert "1. use the menu\n2. also check the price" in write
    assert update["events"][0].detail.endswith("revision=2 gate=passed")


async def test_without_a_change_request_the_message_has_no_previous_tests(
    sandbox_settings: Settings,
) -> None:
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)
    assert "<previous_tests>" not in _text(model.calls[-1][1])


# ---- the page contradicts the plan (SHOP-20, 2026-12-17) ----------------------------------


async def test_reported_mismatches_reach_the_review_once_and_only_for_kept_tests(
    sandbox_settings: Settings,
) -> None:
    said = {"scenario_id": "SC-1", "expected": "$5.99", "observed": "$9.99"}
    answer = {
        **DRAFT,
        "mismatches": [
            said,
            {**said, "expected": " $5.99 "},  # the same one again
            {**said, "scenario_id": "SC-9"},  # no such test
        ],
    }
    model = fake_model(*_explore_turns(), script_call(answer))
    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)

    assert [m.model_dump() for m in update["expectation_mismatches"]] == [said]
    assert " mismatches=SC-1 gate=passed" in update["events"][0].detail


async def test_no_mismatch_clears_those_of_an_earlier_draft(sandbox_settings: Settings) -> None:
    from agentic_qa.state import ExpectationMismatch

    old = ExpectationMismatch(scenario_id="SC-1", expected="$5.99", observed="$9.99")
    state = STATE.model_copy(update={"expectation_mismatches": (old,)})
    model = fake_model(*_explore_turns(), script_call(DRAFT))
    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(state)
    assert update["expectation_mismatches"] == ()


# ---- the writer checks its locators in the browser (2026-12-19) ----------------------------


def _write_turns(*answer: AIMessage, snapshots: int = 1) -> list[AIMessage]:
    """The write step's turns: browser_snapshot calls, then the answer."""
    return [tool_turn("browser_snapshot", {}, f"w{i}") for i in range(snapshots)] + list(answer)


async def test_the_writer_checks_the_page_in_the_same_browser(sandbox_settings: Settings) -> None:
    model = fake_model(*_explore_turns(), *_write_turns(script_call(DRAFT)))
    gate, browser = ScriptedGate(PASSED), FakeBrowser()

    update = await _node(model, sandbox_settings, gate, browser, write_tools=True)(STATE)

    assert browser.opened == 1  # one browser: exploring and writing
    assert [c[0] for c in browser.calls] == ["browser_navigate", "browser_snapshot"] * 1 + [
        "browser_snapshot"
    ]
    # the write step's browser call is traced; the answer is not a browser call
    assert [c.name for c in update["tool_calls"]] == [
        "browser_navigate",
        "browser_snapshot",
        "browser_snapshot",
    ]
    assert [u.node for u in update["usage"]] == ["automation_explore"] * 3 + [
        "automation_write"
    ] * 2
    first_write = model.calls[3]
    assert "Start URL: http://127.0.0.1:8000/login" in _text(first_write[-1])
    assert isinstance(model.calls[4][-1], ToolMessage)  # it saw the snapshot, then answered
    assert [s.path for s in update["scripts"]] == ["sc-1.spec.ts", "sc-2.spec.ts"]


async def test_without_write_tools_the_writer_gets_no_browser(sandbox_settings: Settings) -> None:
    model = fake_model(*_explore_turns(), script_call(DRAFT))

    update = await _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser())(STATE)

    assert "Start URL" not in _text(model.calls[-1][-1])
    assert [c.name for c in update["tool_calls"]] == ["browser_navigate", "browser_snapshot"]


async def test_browser_calls_past_the_budget_are_not_run(sandbox_settings: Settings) -> None:
    settings = sandbox_settings.model_copy(update={"max_write_tool_calls": 1})
    model = fake_model(*_explore_turns(), *_write_turns(script_call(DRAFT), snapshots=2))
    browser = FakeBrowser()

    await _node(model, settings, ScriptedGate(PASSED), browser, write_tools=True)(STATE)

    assert [c[0] for c in browser.calls].count("browser_snapshot") == 2  # explore 1 + write 1
    refused = model.calls[-1][-1]
    assert isinstance(refused, ToolMessage) and refused.content == BUDGET_SPENT


async def test_a_writer_out_of_turns_fails_the_attempt_and_retries(
    sandbox_settings: Settings,
) -> None:
    settings = sandbox_settings.model_copy(update={"max_write_model_calls": 2})
    model = fake_model(
        *_explore_turns(),
        *_write_turns(snapshots=2),  # attempt 1: two turns, no answer
        *_write_turns(script_call(DRAFT), snapshots=0),  # attempt 2 answers at once
    )

    update = await _node(model, settings, ScriptedGate(PASSED), FakeBrowser(), write_tools=True)(
        STATE
    )

    assert "gate=schema,passed" in update["events"][0].detail
    retry = _text(model.calls[-1][-1])
    assert retry.startswith("Your scripts did not pass the checks: " + NO_ANSWER)


async def test_the_last_turn_is_kept_for_the_answer(sandbox_settings: Settings) -> None:
    """Browser calls were left, turns were not: the writer was never told (SHOP-20, 2027-01-02)."""
    settings = sandbox_settings.model_copy(
        update={"max_write_model_calls": 3, "max_write_tool_calls": 12}
    )
    model = fake_model(*_explore_turns(), *_write_turns(script_call(DRAFT), snapshots=2))
    browser = FakeBrowser()

    update = await _node(model, settings, ScriptedGate(PASSED), browser, write_tools=True)(STATE)

    assert "gate=passed" in update["events"][0].detail
    assert [c[0] for c in browser.calls].count("browser_snapshot") == 2  # explore 1 + write 1
    told = model.calls[-1][-1]
    assert isinstance(told, ToolMessage) and told.content == BUDGET_SPENT


async def test_an_invalid_draft_with_the_browser_is_a_schema_error_retried(
    sandbox_settings: Settings,
) -> None:
    bad = script_call({"pages": [], "scripts": DRAFT["scripts"]})
    model = fake_model(*_explore_turns(), bad, script_call(DRAFT))

    update = await _node(
        model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser(), write_tools=True
    )(STATE)

    assert "gate=schema,passed" in update["events"][0].detail


async def test_an_error_with_the_browser_open_is_raised_as_it_is(
    sandbox_settings: Settings,
) -> None:
    # not wrapped in an ExceptionGroup by the browser's block: the CLI maps this to exit 5
    model = fake_model(*_explore_turns(), *_write_turns(snapshots=0), final_turn("done"))
    settings = sandbox_settings.model_copy(update={"max_write_attempts": 1})

    with pytest.raises(AutomationAgentError, match="no gated scripts"):
        await _node(model, settings, ScriptedGate(), FakeBrowser(), write_tools=True)(STATE)


async def test_a_name_seen_only_by_the_writer_counts_as_grounded(
    sandbox_settings: Settings,
) -> None:
    # exploring saw only the products page; the writer opened the login page itself
    class ProductsFirst(FakeBrowser):
        def __init__(self) -> None:
            super().__init__()
            self.snapshots = iter([PRODUCTS_PAGE, LOGIN_PAGE])

        def _tool(self, name: str, answer: str) -> BaseTool:
            if name != "browser_snapshot":
                return super()._tool(name, answer)

            async def run(**kwargs: Any) -> str:
                self.calls.append((name, kwargs))
                return next(self.snapshots)

            schema = {"type": "object", "properties": {}}
            return StructuredTool.from_function(
                coroutine=run, name=name, description=name, args_schema=schema
            )

    model = fake_model(*_explore_turns(), *_write_turns(script_call(DRAFT)))

    update = await _node(
        model, sandbox_settings, ScriptedGate(PASSED), ProductsFirst(), write_tools=True
    )(STATE)

    assert [p.path for p in update["pages"]] == ["pages/login.page.ts"]


@pytest.mark.parametrize("ollama", [True, False])
async def test_an_answer_sent_as_text_counts_for_ollama_only(
    sandbox_settings: Settings, ollama: bool
) -> None:
    # gpt-oss:20b, 2026-12-23: a complete, valid draft in a ```json block, on both attempts
    text = final_turn(f"Here it is:\n```json\n{json.dumps(DRAFT)}\n```")
    settings = sandbox_settings.model_copy(update={"max_write_attempts": 1})
    model = fake_model(*_explore_turns(), text)
    node = _node(
        model, settings, ScriptedGate(PASSED), FakeBrowser(), ollama=ollama, write_tools=True
    )
    if ollama:
        assert [s.path for s in (await node(STATE))["scripts"]] == ["sc-1.spec.ts", "sc-2.spec.ts"]
    else:
        with pytest.raises(AutomationAgentError, match="without an AutomationDraft answer"):
            await node(STATE)


async def test_an_invalid_answer_in_text_says_what_is_wrong(sandbox_settings: Settings) -> None:
    bad = final_turn('{"pages": [], "scripts": "none"}')
    model = fake_model(*_explore_turns(), bad, final_turn(json.dumps(DRAFT)))
    node = _node(model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser(), write_tools=True)
    await node(STATE)
    assert "scripts" in str(model.calls[-1][-1].content)


def _login_draft(name: str = '"Login"', step: str = "", params: str = "") -> str:
    """An answer in text with one page, whose button's name and click step are given as is."""
    page = (
        '{"name": "LoginPage", "url_path": "/login", "elements": [{"name": "loginButton", '
        '"locator": {"target": {"role": "button", "name": ' + name + '}}}], "actions": [{"name": '
        '"submit", "params": [' + params + '], "steps": [{"element": "loginButton", "op": '
        '"click"' + step + "}]}]}"
    )
    code = json.dumps("await page.getByRole('button', { name: /Log in/i }).click();")
    script = f'{{"scenario_id": "SC-1", "code": {code}}}'
    return f'```json\n{{"pages": [{page}], "scripts": [{script}]}}\n```'


@pytest.mark.parametrize("name", ["/Login/i", "/^Login$/"])
def test_a_plain_expression_as_a_name_is_read_as_text(name: str) -> None:
    draft, error = answer_in_text(AIMessage(_login_draft(name)))
    assert error is None and draft is not None
    target = draft.pages[0].elements[0].locator.target
    assert isinstance(target, OllamaLocator)
    assert target.name == "Login"
    assert "name: /Log in/i }" in draft.scripts[0].code  # code keeps its expressions


def test_any_other_expression_is_an_error_that_shows_the_place() -> None:
    draft, error = answer_in_text(AIMessage(_login_draft("/Log(in|on)/i")))
    assert draft is None
    assert "/Log(in|on)/i" in str(error) and "never a regular expression" in str(error)


def test_typescript_instead_of_json_is_named_as_such() -> None:
    code = "```ts\nimport { BasePage } from './base.page';\nexport class LoginPage {}\n```"
    draft, error = answer_in_text(AIMessage(code))
    assert draft is None and "not one JSON object" in str(error)


@pytest.mark.parametrize("step", [', "arg": "user"', ""])
def test_a_click_passes_no_value_on(step: str) -> None:
    draft, error = answer_in_text(AIMessage(_login_draft(step=step, params='"user"')))
    assert error is None and draft is not None
    action = draft.to_draft().pages[0].actions[0]
    assert (action.params, action.steps[0].arg) == ((), None)


async def test_after_an_unreadable_answer_the_next_call_has_no_tools_and_shows_it(
    sandbox_settings: Settings,
) -> None:
    bad = _login_draft("/Log(in|on)/i")
    model = fake_model(*_explore_turns(), final_turn(bad), final_turn(json.dumps(DRAFT)))
    node = _node(
        model, sandbox_settings, ScriptedGate(PASSED), FakeBrowser(), write_tools=True, ollama=True
    )
    update = await node(STATE)

    assert "gate=schema,passed" in update["events"][0].detail
    retry = _text(model.calls[-1][-1])
    assert "<previous_answer>" in retry and "/Log(in|on)/i" in retry
    assert "never a regular expression" in retry
