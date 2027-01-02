"""The exploration subgraph: a test plan in, one drafted automation test case per scenario out.

    START -> orchestrator -> worker (one per scenario) -> synthesizer -> END

orchestrator: hands out the plan's scenarios. No model needed: the plan already holds them.
worker:       the graph of agents/explore_and_enhance_scenarios.py on one scenario, in a new
              browser and as a test user no other worker has (engine/user_locks.py).
              settings.explore_at_once of them run at the same time.
synthesizer:  puts the test cases back in the plan's order, and writes them out for people.

The agentic_qa version of app_exploration/orchestrator_worker.py. The main graph's
`explore_scenarios` node (graph.py) runs it before the automation node, which writes the code
(agents/write_orchestrator_worker.py) from the test cases (state) and <run>/locators.json.
Server runs on Ollama only (EngineConfig.uses_explore_subgraph).
"""

import logging
import operator
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Annotated, Any, TypedDict

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel

from agentic_qa.agents.automation import (
    AutomationAgentError,
    dropped_tests,
    scenario_lines,
)
from agentic_qa.agents.explore_and_enhance_scenarios import (
    AppMemory,
    ExploredScenario,
    explore_scenario,
)
from agentic_qa.automation.exploration import Exploration, save_exploration
from agentic_qa.automation.locators import LOCATORS_FILE, locator_lines, reset_locators
from agentic_qa.automation.logins import needs_login
from agentic_qa.automation.writer import run_dir
from agentic_qa.engine.config import EngineConfig
from agentic_qa.engine.user_locks import reserved_user
from agentic_qa.graph import AsyncNode, Update
from agentic_qa.state import AutomationTestCase, NodeEvent, Scenario, TestPlan, WorkflowState

log = logging.getLogger(__name__)

MAX_ERROR_CHARS = 300  # per scenario, in the report and the final exception

Explore = Callable[[Scenario], Awaitable[ExploredScenario]]
# the scenario's text and the worker's own settings, with its test user -> a new browser
WorkerTools = Callable[[str, EngineConfig], AbstractAsyncContextManager[list[BaseTool]]]


class WorkerResult(BaseModel):
    position: int  # of the scenario in the plan
    scenario: Scenario
    explored: ExploredScenario


class ExploreState(TypedDict):
    plan: TestPlan
    scenarios: list[Scenario]  # written by the orchestrator
    completed: Annotated[list[WorkerResult], operator.add]  # each worker adds its result
    results: list[WorkerResult]  # written by the synthesizer: in the plan's order
    report: str


class WorkerState(TypedDict):
    position: int
    scenario: Scenario


def orchestrator(state: ExploreState) -> dict[str, Any]:
    return {"scenarios": list(state["plan"].scenarios)}


def assign_workers(state: ExploreState) -> list[Send]:
    return [
        Send("worker", WorkerState(position=i, scenario=s))
        for i, s in enumerate(state["scenarios"])
    ]


def report_text(story_id: str, results: Sequence[WorkerResult]) -> str:
    parts = [f"# Automation test cases for {story_id}"]
    for r in results:
        case = r.explored.test_case
        if case is None:
            why = r.explored.error[:MAX_ERROR_CHARS]
            parts.append(f"## {r.scenario.id}: {r.scenario.title}\n\nNot drafted: {why}")
        else:
            rank = case.relative_priority
            shown = f"Relative priority: {rank}\n\n" if rank else ""
            parts.append(
                f"## {r.scenario.id}: {case.title}\n\n{shown}{case.description}\n\n"
                f"### Steps\n\n{case.numbered_steps()}"
                + "".join(f"\n\nWarning: {p}" for p in case.step_problems)
                + "".join(f"\n\nNot reached: {p}" for p in case.not_reached)
                + "".join(f"\n\nNot confirmed: {p}" for p in case.unproven_checks)
                + "".join(f"\n\nLeft out: {p}" for p in case.left_out)
            )
    return "\n\n".join(parts) + "\n"


def synthesizer(state: ExploreState) -> dict[str, Any]:
    # Workers finish in any order: the position brings back the order of the plan
    results = sorted(state["completed"], key=lambda r: r.position)
    return {"results": results, "report": report_text(state["plan"].story_id, results)}


def build_explore_graph(
    explore: Explore,
) -> CompiledStateGraph[ExploreState, None, ExploreState, ExploreState]:
    async def worker(state: WorkerState) -> dict[str, Any]:
        scenario = state["scenario"]
        explored = await explore(scenario)
        if explored.test_case is None:  # one failed scenario must not lose the others
            log.warning("%s: no test case: %s", scenario.id, explored.error[:MAX_ERROR_CHARS])
        result = WorkerResult(position=state["position"], scenario=scenario, explored=explored)
        return {"completed": [result]}

    graph = StateGraph(ExploreState)
    graph.add_node("orchestrator", orchestrator)
    graph.add_node("worker", worker)
    graph.add_node("synthesizer", synthesizer)
    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", assign_workers, ["worker"])
    graph.add_edge("worker", "synthesizer")
    graph.add_edge("synthesizer", END)
    # Nothing here pauses for a person: page snapshots stay out of the run's checkpoints
    return graph.compile(checkpointer=False)


def make_explore_scenarios_node(
    model: BaseChatModel,
    prompt: RenderedPrompt,
    *,
    settings: EngineConfig,
    tools_factory: WorkerTools,
) -> AsyncNode:
    """The main graph's node around the subgraph: WorkflowState in, test cases out. The two
    graphs have different states, so the node translates between them."""

    async def explore_scenarios(state: WorkflowState) -> Update:  # MUST be named `state`
        plan = state.plan
        if plan is None:
            raise AutomationAgentError("exploring the scenarios needs a test plan")
        folder = run_dir(settings, state.run_id)
        locators_file = folder / LOCATORS_FILE
        reset_locators(locators_file)
        memory = AppMemory(settings)  # one for all workers: none overwrites another's facts
        await memory.load()

        no_login: list[AutomationAgentError] = []

        order = {s.id: i for i, s in enumerate(plan.scenarios)}
        explored_as: dict[str, str] = {}  # scenario id -> name of its test user

        async def explore(scenario: Scenario) -> ExploredScenario:
            async with reserved_user(settings, order[scenario.id]) as user:
                if user is None:
                    return await explore_as(scenario, settings, frozenset())
                explored_as[scenario.id] = user.name
                log.info("%s: explored as the test user %s", scenario.id, user.name)
                taken = {u.username for u in settings.parallel_users} - {user.username}
                return await explore_as(scenario, settings.as_user(user), frozenset(taken))

        async def explore_as(
            scenario: Scenario, own: EngineConfig, taken: frozenset[str]
        ) -> ExploredScenario:
            if no_login:  # the next worker starts before LangGraph stops the graph
                raise no_login[0]
            # An error leaving the browser's block would be wrapped by the MCP client's task
            # group in an ExceptionGroup: it is raised again, as it was, once it is closed.
            failure: Exception | None = None
            found: ExploredScenario | None = None
            async with tools_factory("\n".join(scenario_lines(scenario)), own) as tools:
                try:
                    found = await explore_scenario(
                        model,
                        tools,
                        prompt,
                        scenario,
                        own,
                        locators_file=locators_file,
                        memory=memory,
                        taken=taken,
                    )
                except Exception as exc:
                    failure = exc
            if found is None:
                raise failure or AutomationAgentError("the browser closed while exploring")
            if found.failed_logins and needs_login(scenario):
                # Tests written from the login page alone check the wrong thing (SHOP-15,
                # 2026-12-24). The other scenarios need the same login: stop here.
                no_login.append(
                    AutomationAgentError(
                        f"could not log in while exploring {scenario.id}: "
                        f"{found.failed_logins} failed logins",
                        usage=found.usage,
                    )
                )
                raise no_login[0]
            return found

        final = await build_explore_graph(explore).ainvoke(
            {"plan": plan, "scenarios": [], "completed": [], "results": [], "report": ""},
            {"max_concurrency": settings.explore_at_once},
        )
        results: list[WorkerResult] = final["results"]
        snapshots = [p for r in results for p in r.explored.snapshots]
        if not snapshots:
            why = "; ".join(f"{r.scenario.id}: {r.explored.error}" for r in results)
            raise AutomationAgentError(
                f"exploration of {settings.target_base_url} produced no page snapshot "
                f"({why[:MAX_ERROR_CHARS]})"
            )
        shown = {
            r.scenario.id: Exploration(snapshots=r.explored.snapshots, calls=r.explored.calls)
            for r in results
        }
        save_exploration(folder, shown, final["report"])
        # a test case is used only when every action of it was seen to work in the app
        failures: dict[str, str] = {}
        cases: list[AutomationTestCase] = []
        for result in results:
            case, problems = result.explored.test_case, result.explored.coverage_problems
            if problems:
                failures[result.scenario.id] = "; ".join(problems[:3])
            elif case is None:
                reason = result.explored.error or "no drafted test case to check"
                failures[result.scenario.id] = f"no case to gate ({reason})"
            else:
                cases.append(case)
        if failures:
            details = " | ".join(f"{i}: {why}" for i, why in failures.items())
            if len(cases) < min(settings.min_explored_test_cases, len(results)):
                log.error("exploration coverage gate stopped the run: %s", details[:1000])
                raise AutomationAgentError(
                    f"exploration coverage gate could not prove every test action or route: "
                    f"{details[:1500]}"
                )
            log.warning(
                "%d of %d test cases explored; left out: %s",
                len(cases),
                len(results),
                details[:1000],
            )
        skipping = [c.scenario_id for c in cases if c.step_problems]
        partly = [c.scenario_id for c in cases if c.not_reached]
        shorter = [c.scenario_id for c in cases if c.left_out]
        unproven = sum(len(c.unproven_checks) for c in cases)
        calls = [c for r in results for c in r.explored.calls]
        detail = (
            f"scenarios={len(results)} test_cases={len(cases)} snapshots={len(snapshots)} "
            f"locators={len(locator_lines(locators_file, snapshots=snapshots))} "
            f"tool_calls={len(calls)}"
            + (
                f" users={','.join(explored_as[s.id] for s in plan.scenarios)}"
                if len(settings.parallel_users) > 1
                else ""
            )
            + (f" dropped={','.join(failures)}" if failures else "")
            + (f" wrong_pages={','.join(skipping)}" if skipping else "")
            + (f" ended_early={','.join(partly)}" if partly else "")
            + (f" unconfirmed_checks={unproven}" if unproven else "")
            + (f" left_out_actions={','.join(shorter)}" if shorter else "")
        )
        return {
            "test_cases": tuple(cases),
            "dropped_tests": tuple(
                d.model_copy(update={"stage": "explore"}) for d in dropped_tests(plan, failures)
            ),
            "tool_calls": calls,
            "usage": [u for r in results for u in r.explored.usage],
            "events": [NodeEvent(node="explore_scenarios", detail=detail)],
        }

    return explore_scenarios
