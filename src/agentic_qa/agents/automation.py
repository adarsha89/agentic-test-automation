"""Automation Agent: TestPlan + live pages -> one gated Playwright spec per scenario.

Two phases (D22):
1. explore: a bounded `create_agent` loop over the Step 5 browser tools; the result is the
   page snapshots it saw (text) and a trace of every tool call (rule 4).
2. write: one structured call (AutomationDraft, no tools): page objects as data + specs
   (Step 6 revision, POM). Code checks the page data against the snapshots, renders the
   page objects, names the files, writes them to this run's sandbox folder and runs the
   gate; problems and gate errors go back to the model once.

The node is async (D21): MCP tools are async only. The CLI runs the graph with `ainvoke`.
"""

import asyncio
import json
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, cast

from ai_qe_core.prompts import RenderedPrompt
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from ollama import ResponseError

from agentic_qa.agents.messages import block
from agentic_qa.automation.gate import GateResult
from agentic_qa.automation.pages import page_problems, to_generated
from agentic_qa.automation.writer import discard, run_dir, write_scripts, write_snapshots
from agentic_qa.config import Settings
from agentic_qa.graph import AsyncNode, Update
from agentic_qa.llm import for_structured_output, usage_from
from agentic_qa.state import (
    AutomationDraft,
    GeneratedPage,
    GeneratedScript,
    ModelUsage,
    NodeEvent,
    Scenario,
    TestPlan,
    ToolCall,
    WorkflowState,
)

MAX_PAGES = 6  # the last snapshots seen go into the write prompt (bounded context)
MAX_PAGE_CHARS = 6000  # per snapshot
MAX_ERROR_CHARS = 4000
MAX_LAST_ERROR_CHARS = 600  # in the final exception
SNAPSHOT_TOOL = "browser_snapshot"

ToolsFactory = Callable[[], AbstractAsyncContextManager[list[BaseTool]]]
Gate = Callable[[Path, Sequence[GeneratedScript], Settings], GateResult]


class AutomationAgentError(RuntimeError):
    """No gated scripts: exploration saw no page, or two write attempts failed."""


# ---- messages (run data: only in HumanMessages, so the system prefix stays cached) --------


def scenario_lines(s: Scenario) -> list[str]:
    lines = [f"{s.id}: {s.title} ({s.kind}; checks {', '.join(s.criterion_ids)})"]
    lines += [f"  precondition: {p}" for p in s.preconditions]
    lines += [f"  step: {p}" for p in s.steps]
    lines += [f"  expected: {e}" for e in s.expected]
    lines += [f"  test data: {d}" for d in s.test_data]
    return lines


def plan_message(plan: TestPlan) -> str:
    return block("plan", "\n".join(line for s in plan.scenarios for line in scenario_lines(s)))


def explore_message(plan: TestPlan, start_url: str) -> str:
    return f"Start URL: {start_url}\n\n{plan_message(plan)}"


def without_origin(page: str, origin: str) -> str:
    """'Page URL: http://127.0.0.1:8000/login' -> 'Page URL: /login'. Specs must use relative
    URLs (the gate rejects absolute ones); a model copies what it sees (found 2026-12-08)."""
    return page.replace(origin.rstrip("/"), "")


def write_message(plan: TestPlan, pages: Sequence[str]) -> str:
    snapshots = "\n\n".join(block("page", p) for p in pages)
    return f"Story id: {plan.story_id}\n\n{plan_message(plan)}\n\n{snapshots}"


# ---- phase 1: explore ----------------------------------------------------------------------


def _text(content: str | list[str | dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    parts = [p if isinstance(p, str) else str(p.get("text", "")) for p in content]
    return "\n".join(parts)


def collect(messages: Sequence[BaseMessage]) -> tuple[list[str], list[ToolCall]]:
    """Agent transcript -> (page snapshots it read, trace of every tool call)."""
    requested = {
        c["id"]: c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls if c["id"]
    }
    pages: list[str] = []
    calls: list[ToolCall] = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        call = requested.get(m.tool_call_id)
        text = _text(m.content)
        calls.append(
            ToolCall(
                name=m.name or (call["name"] if call else "unknown"),
                args=json.dumps(call["args"] if call else {}, sort_keys=True),
                result_excerpt=text[:500],
            )
        )
        if m.name == SNAPSHOT_TOOL and m.status != "error" and "### Snapshot" in text:
            pages.append(text[:MAX_PAGE_CHARS])
    return pages, calls


async def explore(
    model: BaseChatModel,
    tools: list[BaseTool],
    prompt: RenderedPrompt,
    plan: TestPlan,
    settings: Settings,
) -> tuple[list[str], list[ToolCall], list[ModelUsage]]:
    # Limits in code, whatever the model wants (D26). "end": stop and keep what was seen,
    # instead of raising: a half-explored app may still be enough to write the tests.
    # (Annotated: each middleware has its own state type; create_agent takes any of them.)
    limits: list[AgentMiddleware[Any, Any, Any]] = [
        ModelCallLimitMiddleware(run_limit=settings.max_explore_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=settings.max_explore_calls, exit_behavior="end"),
    ]
    agent = create_agent(model, tools, system_prompt=prompt.text, middleware=limits)
    start_url = f"{str(settings.target_base_url).rstrip('/')}/login"
    out = await agent.ainvoke({"messages": [HumanMessage(explore_message(plan, start_url))]})
    messages = cast(list[BaseMessage], out["messages"])
    pages, calls = collect(messages)
    usage = [
        usage_from(m, node="automation_explore", prompt_version=prompt.version_id)
        for m in messages
        if isinstance(m, AIMessage)
    ]
    return pages, calls, usage


# ---- phase 2: write ------------------------------------------------------------------------


def to_scripts(plan: TestPlan, draft: AutomationDraft) -> tuple[list[GeneratedScript], list[str]]:
    """Code, not the model: one script per scenario; file names from scenario ids."""
    known = [s.id for s in plan.scenarios]
    ids = [d.scenario_id for d in draft.scripts]
    problems: list[str] = []
    if unknown := sorted(set(ids) - set(known)):
        problems.append(f"unknown scenario ids: {', '.join(unknown)}")
    if missing := [s for s in known if s not in ids]:
        problems.append(f"no script for: {', '.join(missing)}")
    if duplicated := sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"more than one script for: {', '.join(duplicated)}")
    by_id = {d.scenario_id: d for d in draft.scripts}
    scripts = [
        GeneratedScript(path=f"{sid.lower()}.spec.ts", scenario_ids=(sid,), code=by_id[sid].code)
        for sid in known
        if sid in by_id
    ]
    return scripts, problems


def to_pages(
    draft: AutomationDraft, snapshots: Sequence[str]
) -> tuple[list[GeneratedPage], list[str]]:
    """Code, not the model: check the page data, then render each page object (D48)."""
    problems = page_problems(draft.pages, snapshots)
    return ([] if problems else to_generated(draft.pages)), problems


def make_automation_node(
    model: BaseChatModel,
    explore_prompt: RenderedPrompt,
    write_prompt: RenderedPrompt,
    *,
    settings: Settings,
    tools_factory: ToolsFactory,
    gate: Gate,
) -> AsyncNode:
    """tools_factory and gate are parameters, so tests inject fakes (no browser, no Node)."""
    # tool-free structured call: stop at Qwen's tool-call token (llm.for_structured_output)
    structured = for_structured_output(model).with_structured_output(
        AutomationDraft, include_raw=True
    )
    system = SystemMessage(write_prompt.text)

    async def automation(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.plan
        if plan is None:
            raise AutomationAgentError("automation ran without a test plan")
        failed: str | None = None
        pages: list[str] = []
        calls: list[ToolCall] = []
        usage: list[ModelUsage] = []
        async with tools_factory() as tools:  # Step 5: one browser for the whole exploration
            try:
                pages, calls, usage = await explore(model, tools, explore_prompt, plan, settings)
            except ResponseError as exc:
                # e.g. Ollama's "token repeat limit reached". Caught HERE and raised below:
                # an error leaving this block is wrapped by the MCP client's task group in an
                # ExceptionGroup, which the CLI can't turn into exit 5.
                failed = str(exc)
        if failed is not None:
            raise AutomationAgentError(
                f"exploration stopped: the model call failed ({failed[:MAX_LAST_ERROR_CHARS]}). "
                "Check that the story describes pages the target app has; then run again."
            )
        if not pages:
            raise AutomationAgentError(
                f"exploration of {settings.target_base_url} produced no page snapshot"
            )
        origin = str(settings.target_base_url)
        pages = [without_origin(p, origin) for p in pages[-MAX_PAGES:]]

        folder = run_dir(settings, state.run_id)
        messages: list[BaseMessage] = [system, HumanMessage(write_message(plan, pages))]
        stages: list[str] = []
        for attempt in (1, 2):
            out = cast(dict[str, Any], await structured.ainvoke(messages))
            raw = cast(AIMessage, out["raw"])
            usage.append(
                usage_from(raw, node="automation_write", prompt_version=write_prompt.version_id)
            )
            draft = out["parsed"]
            if isinstance(draft, AutomationDraft):
                scripts, problems = to_scripts(plan, draft)
                page_objects, page_issues = to_pages(draft, pages)
                problems += page_issues
                if problems:
                    stages.append("draft")
                    error = "; ".join(problems)
                else:
                    write_scripts(folder, scripts, page_objects)
                    # subprocesses block: run the gate in a thread, not on the event loop
                    result = await asyncio.to_thread(gate, folder, scripts, settings)
                    stages.append(result.stage)
                    if result.ok:
                        write_snapshots(folder, pages)  # D45: what the specs were written from
                        detail = (
                            f"attempt={attempt} scripts={len(scripts)} "
                            f"page_objects={len(page_objects)} snapshots={len(pages)} "
                            f"tool_calls={len(calls)} gate={','.join(stages)}"
                        )
                        return {
                            "scripts": tuple(scripts),
                            "pages": tuple(page_objects),
                            "tool_calls": calls,
                            "usage": usage,
                            "events": [NodeEvent(node="automation", detail=detail)],
                        }
                    error = f"({result.stage}) {result.errors}"
            else:
                stages.append("schema")
                error = str(out["parsing_error"])
            retry = (
                f"Your scripts did not pass the checks: {error[:MAX_ERROR_CHARS]}\n"
                "Answer again with all page objects and all scripts, one per scenario."
            )
            messages.append(HumanMessage(retry))
        discard(folder)  # never leave code that failed the gate on disk
        # The last error is in the message: a CLI user must see WHY, the folder is gone.
        raise AutomationAgentError(
            f"no gated scripts for {plan.story_id} after 2 attempts "
            f"(gate: {','.join(stages)}): {error[:MAX_LAST_ERROR_CHARS]}"
        )

    return automation
