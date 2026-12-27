"""One writer per test case, one gated suite out. Scripted writers and gate: no network."""

from pathlib import Path
from typing import Any

import pytest

import agentic_qa.agents.write_orchestrator_worker as module
from agentic_qa.agents.automation import (
    AutomationAgentError,
    change_plan_limits,
    dropped_tests,
)
from agentic_qa.agents.write_orchestrator_worker import (
    make_write_scenarios_node,
    plan_for,
    worker_run_id,
)
from agentic_qa.automation.exploration import Exploration, load_snapshots, save_exploration
from agentic_qa.automation.gate import PASSED, GateProblem, GateResult
from agentic_qa.automation.locators import add_locator, locator_lines
from agentic_qa.automation.pages import to_generated
from agentic_qa.config import Settings
from agentic_qa.state import (
    AutomationTestCase,
    ChangeItem,
    ChangePlan,
    DroppedTest,
    GeneratedScript,
    ModelUsage,
    NodeEvent,
    PageModel,
    ToolCall,
    WorkflowState,
)
from tests.agents.test_automation import STATE, ScriptedGate
from tests.fakes import LOGIN_PAGE, PRODUCTS_PAGE

USAGE = ModelUsage(node="automation_write", prompt_version="v", input_tokens=1, output_tokens=1)
CALL = ToolCall(name="browser_snapshot", args="{}", result_excerpt="")
# the two writers call the same button by different names
BUTTONS = {"SC-1": "signIn", "SC-2": "loginButton"}


class Writers:
    """The write step of one scenario: records what each worker was given."""

    def __init__(self, settings: Settings, fails: tuple[str, ...] = ()) -> None:
        self.settings, self.fails = settings, fails
        self.seen: dict[str, WorkflowState] = {}
        self.order: list[str] = []
        self.pages: dict[str, list[str]] = {}
        self.locators: dict[str, list[str]] = {}
        self.exact: dict[str, bool] = {}  # scenario -> how it writes the button's locator

    async def __call__(self, state: WorkflowState) -> dict[str, Any]:
        assert state.plan is not None
        (scenario,) = state.plan.scenarios
        folder = self.settings.sandbox_dir / state.run_id
        self.seen[scenario.id] = state
        self.pages[scenario.id] = load_snapshots(folder)
        self.locators[scenario.id] = locator_lines(folder / "locators.json")
        self.order.append(scenario.id)
        if scenario.id in self.fails:
            raise AutomationAgentError("no gated scripts: bad answer", usage=[USAGE])
        button = BUTTONS[scenario.id]
        exact = self.exact.get(scenario.id, True)
        target = {"role": "button", "name": "Login", "exact": exact}
        page = PageModel.model_validate(
            {
                "name": "LoginPage",
                "url_path": "/login",
                "elements": [{"name": button, "locator": {"target": target}}],
            }
        )
        script = GeneratedScript(
            path=f"{scenario.id.lower()}.spec.ts",
            scenario_ids=(scenario.id,),
            code=f"async ({{ page, loginPage }}) => {{ loginPage.{button}; }}",
        )
        return {
            "scripts": (script,),
            "pages": tuple(to_generated([page])),
            "expectation_mismatches": (),
            "tool_calls": [CALL],
            "usage": [USAGE],
            "events": [NodeEvent(node="automation", detail="attempt=1")],
        }


@pytest.fixture
def folder(sandbox_settings: Settings) -> Path:
    """The run folder as the exploration subgraph leaves it."""
    folder = sandbox_settings.sandbox_dir / "run-abc"
    shown = {
        "SC-1": Exploration(snapshots=[LOGIN_PAGE], calls=[CALL]),
        "SC-2": Exploration(snapshots=[LOGIN_PAGE, PRODUCTS_PAGE]),
    }
    save_exploration(folder, shown, "report")
    add_locator(folder / "locators.json", "http://127.0.0.1:8000/login", "", "getByText('a')")
    add_locator(folder / "locators.json", "http://127.0.0.1:8000/inventory", "", "getByText('b')")
    return folder


CASES = tuple(
    AutomationTestCase(scenario_id=i, title=i, description="d", steps=("s",))
    for i in ("SC-1", "SC-2")
)
START = STATE.model_copy(update={"test_cases": CASES})


async def test_each_worker_gets_its_own_test_case_pages_and_locators(
    sandbox_settings: Settings, folder: Path
) -> None:
    writers = Writers(sandbox_settings)
    node = make_write_scenarios_node(
        writers, settings=sandbox_settings, gate=ScriptedGate(PASSED, PASSED)
    )
    await node(START)
    assert [c.scenario_id for c in writers.seen["SC-1"].test_cases] == ["SC-1"]
    assert writers.seen["SC-1"].tool_calls == [CALL] and writers.seen["SC-2"].tool_calls == []
    assert [len(writers.pages[i]) for i in ("SC-1", "SC-2")] == [1, 2]
    assert [len(writers.locators[i]) for i in ("SC-1", "SC-2")] == [1, 2]
    # the workers' folders are gone, the run's exploration is kept for a change request
    assert [p.name for p in sandbox_settings.sandbox_dir.iterdir()] == ["run-abc"]
    assert len(load_snapshots(folder)) == 3


async def test_the_suite_is_merged_and_gated_as_a_whole(
    sandbox_settings: Settings, folder: Path
) -> None:
    gate = ScriptedGate(PASSED, PASSED)
    node = make_write_scenarios_node(
        Writers(sandbox_settings), settings=sandbox_settings, gate=gate
    )
    update = await node(START)
    current = folder / "current"  # each test is gated with the ones before it
    assert gate.seen == [
        (current, ["sc-1.spec.ts"]),
        (current, ["sc-1.spec.ts", "sc-2.spec.ts"]),
    ]
    assert [p.path for p in update["pages"]] == ["pages/login.page.ts"]
    assert "loginPage.signIn" in update["scripts"][1].code
    for place in (folder, folder / "final"):  # the later steps read the run folder itself
        assert (place / "sc-2.spec.ts").read_text() == update["scripts"][1].code
        assert (place / "pages/login.page.ts").is_file()
    assert list(current.iterdir()) == []
    assert len(update["usage"]) == 2 and len(update["tool_calls"]) == 2
    assert update["events"][0].detail == (
        "workers=2 scripts=2 page_objects=1 tool_calls=2 "
        "write_attempts=2 suite_retries=0 "
        "attempts=SC-1.write1-drafted@writer,SC-1.suite1-accepted@passed,"
        "SC-2.write1-drafted@writer,SC-2.suite1-accepted@passed "
        "renamed=LoginPage.loginButton->LoginPage.signIn gate=passed"
    )
    # failure analysis and healing read these (D45)
    assert [p.name for p in sorted((folder / "snapshots").iterdir())] == ["01.md", "02.md"]


async def test_the_snapshots_tell_that_exact_or_not_is_one_button(
    sandbox_settings: Settings, folder: Path
) -> None:
    writers = Writers(sandbox_settings)
    writers.exact["SC-2"] = False
    gate = ScriptedGate(PASSED, PASSED)
    update = await make_write_scenarios_node(writers, settings=sandbox_settings, gate=gate)(START)
    assert "loginPage.signIn" in update["scripts"][1].code
    assert [e.name for e in update["pages"][0].model.elements] == ["signIn"]


BAD = GateResult(
    ok=False,
    stage="tsc",
    errors="sc-2 is broken",
    problems=(GateProblem(file="pages/login.page.ts", message="x"),),
)


async def test_a_test_that_does_not_fit_goes_back_to_its_worker(
    sandbox_settings: Settings, folder: Path
) -> None:
    writers = Writers(sandbox_settings)
    gate = ScriptedGate(PASSED, BAD, PASSED)
    update = await make_write_scenarios_node(writers, settings=sandbox_settings, gate=gate)(START)

    assert writers.order == ["SC-1", "SC-2", "SC-2"]  # SC-1 is not written again
    again = writers.seen["SC-2"]
    assert [s.code for s in again.scripts] == [
        "async ({ page, loginPage }) => { loginPage.loginButton; }"  # its own test, as written
    ]
    (request,) = again.script_change_requests
    assert "sc-2 is broken" in request
    assert "LoginPage.loginButton->LoginPage.signIn" in request  # how the suite calls it
    assert [s.path for s in update["scripts"]] == ["sc-1.spec.ts", "sc-2.spec.ts"]
    assert "rewritten=SC-2" in update["events"][0].detail
    assert "revision" not in update["events"][0].detail  # no person asked for it
    assert len(update["usage"]) == 3


async def test_after_three_attempts_the_test_is_dropped_and_the_suite_stays(
    sandbox_settings: Settings, folder: Path
) -> None:
    settings = sandbox_settings.model_copy(update={"min_gated_fraction": 0.5})
    writers = Writers(sandbox_settings)
    gate = ScriptedGate(PASSED, BAD, BAD, BAD)
    update = await make_write_scenarios_node(writers, settings=settings, gate=gate)(START)

    assert writers.order == ["SC-1", "SC-2", "SC-2", "SC-2"]
    assert [s.path for s in update["scripts"]] == ["sc-1.spec.ts"]
    assert "dropped=SC-2" in update["events"][0].detail
    assert [p.name for p in (folder / "final").glob("*.spec.ts")] == ["sc-1.spec.ts"]
    assert list((folder / "current").iterdir()) == []


async def test_the_next_test_is_added_after_one_was_dropped(
    sandbox_settings: Settings, folder: Path
) -> None:
    settings = sandbox_settings.model_copy(update={"min_gated_fraction": 0.5})
    gate = ScriptedGate(BAD, BAD, BAD, PASSED)
    writers = Writers(sandbox_settings)
    update = await make_write_scenarios_node(writers, settings=settings, gate=gate)(START)
    assert writers.order == ["SC-1", "SC-1", "SC-1", "SC-2"]
    assert gate.seen[-1][1] == ["sc-2.spec.ts"]
    assert [s.path for s in update["scripts"]] == ["sc-2.spec.ts"]


@pytest.mark.parametrize("step", ["merge_drafts", "prune_unused", "write_scripts"])
async def test_a_crash_while_adding_goes_back_to_the_worker_too(
    sandbox_settings: Settings, folder: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    real, crashes = getattr(module, step), [ValueError(f"{step} crashed")]

    def once(*args: Any) -> Any:
        if crashes:
            raise crashes.pop()
        return real(*args)

    monkeypatch.setattr(module, step, once)
    writers = Writers(sandbox_settings)
    gate = ScriptedGate(PASSED, PASSED)
    update = await make_write_scenarios_node(writers, settings=sandbox_settings, gate=gate)(START)
    assert writers.order == ["SC-1", "SC-1", "SC-2"]
    assert len(update["scripts"]) == 2


async def test_what_eslint_fixed_is_what_is_kept(sandbox_settings: Settings, folder: Path) -> None:
    fixed = GateResult(ok=True, stage="passed", fixed=(("sc-1.spec.ts", "loginPage.signIn;//"),))
    gate = ScriptedGate(fixed, PASSED)
    node = make_write_scenarios_node(
        Writers(sandbox_settings), settings=sandbox_settings, gate=gate
    )
    update = await node(START)
    assert update["scripts"][0].code == "loginPage.signIn;//"
    assert (folder / "final/sc-1.spec.ts").read_text() == "loginPage.signIn;//"


async def test_folders_of_an_earlier_start_are_emptied(
    sandbox_settings: Settings, folder: Path
) -> None:
    for name in ("final", "current"):
        (folder / name).mkdir()
        (folder / name / "sc-9.spec.ts").write_text("old")
    gate = ScriptedGate(PASSED, PASSED)
    node = make_write_scenarios_node(
        Writers(sandbox_settings), settings=sandbox_settings, gate=gate
    )
    await node(START)
    assert not (folder / "final/sc-9.spec.ts").exists()
    assert not (folder / "current/sc-9.spec.ts").exists()


async def test_a_failed_test_is_dropped_when_enough_are_left(
    sandbox_settings: Settings, folder: Path
) -> None:
    assert sandbox_settings.min_gated_fraction == 0.5  # the default: 1 of 2 is enough
    writers = Writers(sandbox_settings, fails=("SC-1",))
    node = make_write_scenarios_node(writers, settings=sandbox_settings, gate=ScriptedGate(PASSED))
    update = await node(START)
    assert [s.path for s in update["scripts"]] == ["sc-2.spec.ts"]
    assert "dropped=SC-1" in update["events"][0].detail
    (missing,) = update["dropped_tests"]  # the reviewer is told
    assert missing.scenario_id == "SC-1" and missing.title and missing.reason
    assert len(update["usage"]) == 2  # what the failed one cost still counts


async def test_what_was_not_explored_is_not_written(
    sandbox_settings: Settings, folder: Path
) -> None:
    out = DroppedTest(scenario_id="SC-1", stage="explore", title="t", reason="not seen")
    old = DroppedTest(scenario_id="SC-2", title="t", reason="of the writing before this one")
    state = START.model_copy(update={"test_cases": CASES[1:], "dropped_tests": (out, old)})
    writers = Writers(sandbox_settings)
    node = make_write_scenarios_node(writers, settings=sandbox_settings, gate=ScriptedGate(PASSED))
    update = await node(state)
    assert writers.order == ["SC-2"]  # and one of one is all of them
    assert update["dropped_tests"] == (out,)  # still named after a rewrite


def test_why_a_test_is_missing_as_the_reviewer_reads_it() -> None:
    assert START.plan is not None
    error = (
        "no gated script for SC-2 after 5 answers (gate: pages,checks): (checks) assert the\n"
        "  expected result (sent and answered: /app/sandbox/work/x/_failed/x-sc-2)"
    )
    (missing,) = dropped_tests(START.plan, {"SC-2": error})
    assert missing.reason == "after 5 tries: (checks) assert the expected result"
    (long,) = dropped_tests(START.plan, {"SC-1": "x " * 900})
    assert len(long.reason) == 300
    assert dropped_tests(START.plan, {}) == ()


async def test_too_few_tests_end_the_run(sandbox_settings: Settings, folder: Path) -> None:
    settings = sandbox_settings.model_copy(update={"min_gated_fraction": 0.75})
    writers = Writers(sandbox_settings, fails=("SC-1",))
    node = make_write_scenarios_node(writers, settings=settings, gate=ScriptedGate(PASSED))
    with pytest.raises(AutomationAgentError, match="no gated scripts .*1 of 2 .*SC-1: ") as raised:
        await node(START)
    assert len(raised.value.usage) == 2
    assert list(sandbox_settings.sandbox_dir.iterdir()) == []


async def test_a_change_request_reaches_each_writer_with_its_own_test(
    sandbox_settings: Settings, folder: Path
) -> None:
    writers = Writers(sandbox_settings)
    node = make_write_scenarios_node(
        writers, settings=sandbox_settings, gate=ScriptedGate(*[PASSED] * 4)
    )
    first = await node(START)
    again = START.model_copy(
        update={
            "scripts": first["scripts"],
            "pages": first["pages"],
            "script_change_requests": ("shorter",),
        }
    )
    update = await node(again)
    seen = writers.seen["SC-2"]
    assert [s.path for s in seen.scripts] == ["sc-2.spec.ts"] and len(seen.pages) == 1
    assert "revision=1" in update["events"][0].detail


async def test_what_is_not_the_models_fault_is_raised_as_it_was(
    sandbox_settings: Settings, folder: Path
) -> None:
    async def cancelled(state: WorkflowState) -> dict[str, Any]:
        raise PermissionError("budget used up")

    node = make_write_scenarios_node(cancelled, settings=sandbox_settings, gate=ScriptedGate())
    with pytest.raises(PermissionError):
        await node(START)
    assert [p.name for p in sandbox_settings.sandbox_dir.iterdir()] == ["run-abc"]


def test_the_workers_folder_name_is_always_allowed() -> None:
    assert worker_run_id("run-abc", "SC-12") == "run-abc-sc-12"
    assert len(worker_run_id("a" * 64, "SC-1")) == 64


def test_a_writer_gets_its_own_part_of_the_change_plan() -> None:
    def item(kind: str, path: str, *ids: str) -> ChangeItem:
        return ChangeItem.model_validate(
            {
                "action": "create",
                "kind": kind,
                "path": path,
                "symbol": "x",
                "scenario_ids": ids,
                "details": f"details of {path}",
                "reason": f"for {ids}",
            }
        )

    plan = ChangePlan(
        story_id="KAN-1",
        repo_url="https://github.com/a/b",
        repo_commit="0" * 40,
        repo_kind="has_tests",
        items=(
            item("page_object", "pages/a.page.ts", "SC-1", "SC-2"),
            item("page_object", "pages/b.page.ts", "SC-2"),
            item("spec", "tests/both.spec.ts", "SC-1", "SC-2"),
            item("spec", "tests/one.spec.ts", "SC-1"),
        ),
        conventions="c",
    )
    own = plan_for(plan, "SC-1").items
    assert [i.path for i in own] == ["pages/a.page.ts", "tests/both.spec.ts", "tests/one.spec.ts"]
    assert {i.scenario_ids for i in own} == {("SC-1",)}
    # what a shared spec says about the other test is left out
    assert [bool(i.details) for i in own] == [True, False, True]
    assert "SC-2" not in own[1].reason
    assert "SC-1 only" in change_plan_limits(["SC-1"])
