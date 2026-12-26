"""The writing subgraph: explored test cases in, one gated Playwright suite out.

    START -> orchestrator -> worker -> synthesizer -> END
                              ^  ^________|
                              |  the next test case, or the same one again (3 attempts at most)

orchestrator: hands out the plan's scenarios, and makes the two folders of the suite. No model.
worker:       the write step of agents/automation.py for ONE scenario, in a folder of its own:
              its test case, its pages and locators, then draft, checks and repairs.
synthesizer:  adds the worker's test to the suite (automation/merge.py) and gates all of it:
              <run>/final    the tests that passed together so far
              <run>/current  a copy of it, where the new test is added and gated. Passed: it
                             replaces final. Always emptied at the end.
              A test that can't be added goes back to the worker, with the reason.

One test case at a time: each is added to the suite the ones before it left. At the end the
suite is written to <run> itself, where the later steps (execution, healing) read it.
Healing changes only that copy: final/ stays as it was written.

The counterpart of agents/orchestrator_worker.py, which explores. It is the main graph's
`automation` node when that subgraph is on (server runs on Ollama only,
EngineConfig.uses_explore_subgraph): a small model answers a small question better, and one
rejected answer no longer costs the other tests.
"""

import asyncio
import logging
import operator
import re
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from agentic_qa.agents.automation import (
    MAX_LAST_ERROR_CHARS,
    AutomationAgentError,
    Gate,
    dropped_tests,
    explored_plan,
    fixed_codes,
    gate_error_text,
    latest_per_page,
    not_explored,
    without_origin,
)
from agentic_qa.automation.exploration import copy_for_scenario, load_snapshots
from agentic_qa.automation.merge import merge_drafts
from agentic_qa.automation.pages import prune_unused, to_generated
from agentic_qa.automation.writer import discard, run_dir, write_scripts, write_snapshots
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import AsyncNode, Update
from agentic_qa.state import (
    ChangePlan,
    ExpectationMismatch,
    GeneratedPage,
    GeneratedScript,
    ModelUsage,
    NodeEvent,
    Scenario,
    TestPlan,
    ToolCall,
    WorkflowState,
)

log = logging.getLogger(__name__)

FINAL_DIR = "final"
CURRENT_DIR = "current"
MAX_SUITE_ATTEMPTS = 3  # worker -> synthesizer, per test case


class WrittenScenario(BaseModel):
    """What one worker brings back: a gated spec with its page objects, or why there is none."""

    script: GeneratedScript | None = None
    pages: list[GeneratedPage] = []
    mismatches: list[ExpectationMismatch] = []
    calls: list[ToolCall] = []
    usage: list[ModelUsage] = []
    error: str = ""


class Suite(BaseModel):
    """The tests that passed the gate together, and their shared page objects."""

    scripts: list[GeneratedScript] = []
    pages: list[GeneratedPage] = []
    renamed: list[str] = []


class SuiteAddResult(BaseModel):
    """Structured result of merging and gating one scenario into the cumulative suite."""

    suite: Suite | None = None
    stage: Literal["merge", "write", "gate", "unknown"] | None = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.suite is not None and self.stage is None


class WriteAttempt(BaseModel):
    """A compact audit entry; generated code stays in the accepted suite."""

    scenario_id: str
    attempt: int
    phase: Literal["write", "suite"]
    outcome: Literal["drafted", "failed", "accepted", "retry", "dropped"]
    stage: str = ""
    error: str = ""
    usage: list[ModelUsage] = []
    calls: list[ToolCall] = []


class WriteState(TypedDict):
    plan: TestPlan
    scenarios: list[Scenario]  # written by the orchestrator
    position: int  # of the scenario being written
    attempt: int  # at adding it to the suite, from 1
    written: WrittenScenario | None  # the worker's test; None: nothing to add
    problem: str  # why the synthesizer sent `written` back
    history: Annotated[list[WriteAttempt], operator.add]  # every write and suite-add outcome
    accepted: dict[str, WrittenScenario]  # final worker result for each accepted scenario
    suite: Suite
    dropped: dict[str, str]  # scenario id -> why it has no test


# (scenario, the test that was sent back, why) -> the test; None and "" on the first attempt
Write = Callable[[Scenario, WrittenScenario | None, str], Awaitable[WrittenScenario]]
Add = Callable[[Suite, WrittenScenario], Awaitable[SuiteAddResult]]


def next_scenario(state: WriteState) -> dict[str, Any]:
    return {"position": state["position"] + 1, "attempt": 1, "written": None, "problem": ""}


def after_worker(state: WriteState) -> Literal["synthesizer", "worker", "done"]:
    return "synthesizer" if state["written"] is not None else after_synthesizer(state)


def after_synthesizer(state: WriteState) -> Literal["worker", "done"]:
    return "worker" if state["position"] < len(state["scenarios"]) else "done"


def build_write_graph(
    prepare: Callable[[], None], write: Write, add: Add
) -> CompiledStateGraph[WriteState, None, WriteState, WriteState]:
    def orchestrator(state: WriteState) -> dict[str, Any]:
        prepare()
        return {"scenarios": list(state["plan"].scenarios)}

    async def worker(state: WriteState) -> dict[str, Any]:
        scenario = state["scenarios"][state["position"]]
        written = await write(scenario, state["written"], state["problem"])
        update: dict[str, Any] = {
            "history": [
                WriteAttempt(
                    scenario_id=scenario.id,
                    attempt=state["attempt"],
                    phase="write",
                    outcome="drafted" if written.script is not None else "failed",
                    stage="writer",
                    error=written.error,
                    usage=written.usage,
                    calls=written.calls,
                )
            ]
        }
        if written.script is not None:
            return update | {"written": written}
        # one failed test must not lose the others: its own attempts are used up
        log.warning("%s: no test: %s", scenario.id, written.error[:MAX_LAST_ERROR_CHARS])
        dropped = state["dropped"] | {scenario.id: written.error}
        return update | next_scenario(state) | {"dropped": dropped}

    async def synthesizer(state: WriteState) -> dict[str, Any]:
        scenario, written = state["scenarios"][state["position"]], state["written"]
        attempt = state["attempt"]
        try:
            if written is None:  # after_worker never sends it here
                result = SuiteAddResult(stage="unknown", error="the worker wrote no test")
            else:
                result = await add(state["suite"], written)
        except Exception as exc:  # defensive boundary around injected/third-party add handlers
            result = SuiteAddResult(stage="unknown", error=str(exc) or type(exc).__name__)
        if result.ok and written is not None and result.suite is not None:
            return next_scenario(state) | {
                "suite": result.suite,
                "accepted": state["accepted"] | {scenario.id: written},
                "history": [
                    WriteAttempt(
                        scenario_id=scenario.id,
                        attempt=attempt,
                        phase="suite",
                        outcome="accepted",
                        stage="passed",
                    )
                ],
            }
        problem = f"[{result.stage or 'unknown'}] {result.error or 'suite add failed'}"
        log.warning(
            "%s: attempt %d of %d does not fit the suite: %s",
            scenario.id,
            attempt,
            MAX_SUITE_ATTEMPTS,
            problem[:MAX_LAST_ERROR_CHARS],
        )
        if attempt < MAX_SUITE_ATTEMPTS:  # `written` stays: the worker sees what it wrote
            return {
                "attempt": attempt + 1,
                "problem": problem,
                "history": [
                    WriteAttempt(
                        scenario_id=scenario.id,
                        attempt=attempt,
                        phase="suite",
                        outcome="retry",
                        stage=result.stage or "unknown",
                        error=problem,
                    )
                ],
            }
        why = f"failed in the whole suite {attempt} times: {problem}"
        return next_scenario(state) | {
            "dropped": state["dropped"] | {scenario.id: why},
            "history": [
                WriteAttempt(
                    scenario_id=scenario.id,
                    attempt=attempt,
                    phase="suite",
                    outcome="dropped",
                    stage=result.stage or "unknown",
                    error=problem,
                )
            ],
        }

    graph = StateGraph(WriteState)
    graph.add_node("orchestrator", orchestrator)
    graph.add_node("worker", worker)
    graph.add_node("synthesizer", synthesizer)
    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "worker")  # a plan has at least one scenario
    graph.add_conditional_edges(
        "worker", after_worker, {"synthesizer": "synthesizer", "worker": "worker", "done": END}
    )
    graph.add_conditional_edges("synthesizer", after_synthesizer, {"worker": "worker", "done": END})
    return graph.compile(checkpointer=False)  # nothing here pauses for a person


def empty(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)


def replace_with(target: Path, source: Path) -> None:
    empty(target)
    skip = shutil.ignore_patterns("test-results")  # what an isolated gate job sent back
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=skip)


def worker_run_id(run_id: str, scenario_id: str) -> str:
    """The worker's own folder, next to the run's: <run id>-sc-1 (writer.run_dir's rules)."""
    end = f"-{scenario_id.lower()}"
    return f"{run_id[: 64 - len(end)]}{end}"


def plan_for(plan: ChangePlan, scenario_id: str) -> ChangePlan:
    """What the change plan says about one scenario. A spec's details describe every test in
    it: with them SC-1's writer wrote SC-2's test too, until its answer was cut off (SHOP-15,
    2026-12-24)."""
    items = []
    for item in plan.items:
        if item.scenario_ids and scenario_id not in item.scenario_ids:
            continue
        shared = len(item.scenario_ids) != 1
        only: dict[str, Any] = {"scenario_ids": (scenario_id,)} if item.scenario_ids else {}
        if shared and item.kind == "spec":
            only |= {"details": "", "reason": "This test belongs in this file."}
        items.append(item.model_copy(update=only))
    return plan.model_copy(update={"items": tuple(items)})


def state_for(state: WorkflowState, plan: TestPlan, scenario: Scenario) -> WorkflowState:
    """The workflow state as if the plan had this one scenario. When a reviewer sent the tests
    back, the worker sees its own test and the page objects that test uses."""
    scripts = tuple(s for s in state.scripts if scenario.id in s.scenario_ids)
    code = "\n".join(s.code for s in scripts)
    pages = tuple(p for p in state.pages if re.search(rf"\b{p.model.fixture}\b", code))
    return state.model_copy(
        update={
            "run_id": worker_run_id(state.run_id, scenario.id),
            "plan": plan.model_copy(update={"scenarios": (scenario,)}),
            "test_cases": tuple(c for c in state.test_cases if c.scenario_id == scenario.id),
            "scripts": scripts,
            "pages": pages,
            "change_plan": state.change_plan and plan_for(state.change_plan, scenario.id),
        }
    )


def sent_back(state: WorkflowState, before: WrittenScenario, problem: str) -> WorkflowState:
    """The worker's state for another attempt: the same way as a reviewer's change request."""
    request = (
        "This test passed its own checks, but failed when it was added to the suite of the "
        "tests before it. There, page objects of the same page are merged: an element or action "
        "that another test already has gets that test's name, and one that only shares a name "
        f"gets a number. Write the test and its page objects again without this problem:\n{problem}"
    )
    return state.model_copy(
        update={
            "scripts": (before.script,),
            "pages": tuple(before.pages),
            "script_change_requests": (*state.script_change_requests, request),
        }
    )


def make_write_scenarios_node(
    write_one: AsyncNode, *, settings: EngineConfig, gate: Gate
) -> AsyncNode:
    """The main graph's `automation` node around the subgraph. write_one: the node of
    make_automation_node(explored_before=True), which each worker runs for its scenario."""

    async def automation(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.plan
        if plan is None:
            raise AutomationAgentError("automation ran without a test plan")
        plan = explored_plan(state, plan)
        folder = run_dir(settings, state.run_id)
        snapshots = load_snapshots(folder)
        if not snapshots:
            raise AutomationAgentError(
                f"exploration of {settings.target_base_url} left no page snapshot"
            )

        final_dir, current_dir = folder / FINAL_DIR, folder / CURRENT_DIR

        def prepare() -> None:
            empty(final_dir)  # what an earlier start or an earlier revision left
            empty(current_dir)

        async def write(
            scenario: Scenario, before: WrittenScenario | None, problem: str
        ) -> WrittenScenario:
            own = state_for(state, plan, scenario)
            if before is not None:
                own = sent_back(own, before, problem)
            place = run_dir(settings, own.run_id)
            discard(place)  # what a stopped attempt left behind
            try:
                calls = copy_for_scenario(folder, place, scenario.id)
                update = await write_one(own.model_copy(update={"tool_calls": calls}))
            except AutomationAgentError as exc:  # its answers are kept in _failed/<worker id>
                return WrittenScenario(error=str(exc), usage=list(exc.usage))
            finally:
                discard(place)
            scripts = tuple(update.get("scripts", ()))
            if len(scripts) != 1 or scripts[0].scenario_ids != (scenario.id,):
                return WrittenScenario(
                    error=(
                        f"writer must return exactly one script for {scenario.id}; "
                        f"received {len(scripts)} scripts"
                    ),
                    usage=list(update.get("usage", ())),
                    calls=list(update.get("tool_calls", ())),
                )
            log.info("%s: %s", scenario.id, "; ".join(e.detail for e in update["events"]))
            return WrittenScenario(
                script=scripts[0],
                pages=list(update["pages"]),
                mismatches=list(update["expectation_mismatches"]),
                calls=list(update["tool_calls"]),
                usage=list(update["usage"]),
            )

        async def add(suite: Suite, written: WrittenScenario) -> SuiteAddResult:
            """The suite with one more test, gated as a whole in `current`, then kept in `final`."""
            script = written.script
            if script is None:
                return SuiteAddResult(stage="merge", error="the worker wrote no test")
            stage: Literal["merge", "write", "gate", "unknown"] = "merge"
            try:
                replace_with(current_dir, final_dir)
                # the suite first: its names stay, the new test follows them
                (_, code), models, renamed = merge_drafts(
                    [
                        ("", [p.model for p in suite.pages]),
                        (script.code, [p.model for p in written.pages]),
                    ]
                )
                scripts = [*suite.scripts, script.model_copy(update={"code": code})]
                pages = to_generated(prune_unused(models, [s.code for s in scripts])[0])
                stage = "write"
                write_scripts(current_dir, scripts, pages)
                # subprocesses block: run the gate in a thread, not on the event loop
                stage = "gate"
                result = await asyncio.to_thread(gate, current_dir, scripts, settings)
                if not result.ok:
                    files = {s.path: s.code for s in scripts} | {p.path: p.code for p in pages}
                    names = f"\nRenamed in the suite: {', '.join(renamed)}" if renamed else ""
                    return SuiteAddResult(
                        stage="gate", error=gate_error_text(result, files) + names
                    )
                fixed = fixed_codes(scripts, result.fixed)
                scripts = [
                    s.model_copy(update={"code": fixed.get(s.scenario_ids[0], s.code)})
                    for s in scripts
                ]
                replace_with(final_dir, current_dir)
            except Exception as exc:
                return SuiteAddResult(stage=stage, error=str(exc) or type(exc).__name__)
            finally:
                empty(current_dir)
            return SuiteAddResult(
                suite=Suite(scripts=scripts, pages=pages, renamed=[*suite.renamed, *renamed])
            )

        scenarios = plan.scenarios
        start = WriteState(
            plan=plan,
            scenarios=[],
            position=0,
            attempt=1,
            written=None,
            problem="",
            history=[],
            accepted={},
            suite=Suite(),
            dropped={},
        )
        final = await build_write_graph(prepare, write, add).ainvoke(
            start, {"recursion_limit": 2 * MAX_SUITE_ATTEMPTS * len(scenarios) + 5}
        )
        history: list[WriteAttempt] = final["history"]
        suite: Suite = final["suite"]
        dropped: dict[str, str] = final["dropped"]
        usage = [u for attempt in history for u in attempt.usage]
        share = len(suite.scripts) / len(scenarios)
        if not suite.scripts or share < settings.min_gated_fraction:
            discard(folder)
            why = "; ".join(f"{i}: {e}" for i, e in dropped.items())
            raise AutomationAgentError(
                f"no gated scripts for {plan.story_id}: {len(dropped)} of {len(scenarios)} "
                f"test cases could not be written ({why[:MAX_LAST_ERROR_CHARS]})",
                usage=usage,
            )
        # The later steps read the run folder itself. Written, not copied: the paths in
        # fixtures.ts and tsconfig.json depend on the folder.
        write_scripts(folder, suite.scripts, suite.pages)
        origin = settings.target_origin
        # D45: what the specs were written from
        write_snapshots(folder, [without_origin(p, origin) for p in latest_per_page(snapshots)])
        # of a test written more than once, the last one is in the suite
        accepted: dict[str, WrittenScenario] = final["accepted"]
        mismatches = [
            m for i, w in accepted.items() for m in w.mismatches if m.scenario_id == i
        ]
        calls = [c for attempt in history for c in attempt.calls]
        ids = [a.scenario_id for a in history if a.phase == "write"]
        rewritten = sorted({i for i in ids if ids.count(i) > 1})
        revision = len(state.script_change_requests)
        write_attempts = sum(a.phase == "write" for a in history)
        suite_retries = sum(a.outcome == "retry" for a in history)
        attempt_detail = ",".join(
            f"{a.scenario_id}.{a.phase}{a.attempt}-{a.outcome}"
            + (f"@{a.stage}" if a.stage else "")
            for a in history
        )
        detail = (
            f"workers={len(scenarios)} scripts={len(suite.scripts)} "
            f"page_objects={len(suite.pages)} tool_calls={len(calls)}"
            f" write_attempts={write_attempts} suite_retries={suite_retries}"
            + (f" attempts={attempt_detail}" if attempt_detail else "")
            + (f" renamed={','.join(suite.renamed)}" if suite.renamed else "")
            + (f" rewritten={','.join(rewritten)}" if rewritten else "")
            + (f" dropped={','.join(sorted(dropped))}" if dropped else "")
            + (f" revision={revision}" if revision else "")
            + (
                f" mismatches={','.join(sorted({m.scenario_id for m in mismatches}))}"
                if mismatches
                else ""
            )
            + " gate=passed"
        )
        return {
            "scripts": tuple(suite.scripts),
            "pages": tuple(suite.pages),
            "expectation_mismatches": tuple(mismatches),
            "dropped_tests": (*not_explored(state), *dropped_tests(plan, dropped)),
            "tool_calls": calls,
            "usage": usage,
            "events": [NodeEvent(node="automation", detail=detail)],
        }

    return automation
