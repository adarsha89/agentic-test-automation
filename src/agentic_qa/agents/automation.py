"""Automation Agent: TestPlan + live pages -> one gated Playwright spec per scenario.

Two phases (D22):
1. explore: a bounded `create_agent` loop over the Step 5 browser tools; the result is the
   page snapshots it saw (text) and a trace of every tool call (rule 4).
2. write: one structured call (AutomationDraft, no tools): page objects as data + specs
   (Step 6 revision, POM). Code checks the page data against the snapshots, renders the
   page objects, names the files, writes them to this run's sandbox folder and runs the
   gate; problems and gate errors go back to the model once.

The node is async (D21): MCP tools are async only. The CLI runs the graph with `ainvoke`.

RAG (optional): before the write call, a `Retriever` is asked once per scenario; the merged
background goes into the write message as a <knowledge> block. Exploration gets none (its
context fills with snapshots). Off (NO_RETRIEVER) = the messages are unchanged.
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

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
from pydantic import ValidationError

from agentic_qa.agents.messages import block
from agentic_qa.automation.checks import observed_checks
from agentic_qa.automation.gate import GateResult
from agentic_qa.automation.pages import (
    locator_texts,
    page_problems,
    prune_unused,
    to_generated,
    ungrounded,
)
from agentic_qa.automation.steps import proven_steps, ran_code
from agentic_qa.automation.writer import (
    discard,
    keep_failed,
    run_dir,
    write_scripts,
    write_snapshots,
)
from agentic_qa.automation_repo.render import change_plan_block
from agentic_qa.config import Settings
from agentic_qa.graph import AsyncNode, Update
from agentic_qa.knowledge import NO_RETRIEVER, Retriever, knowledge_message, plan_query, retrieve
from agentic_qa.llm import for_structured_output, usage_from
from agentic_qa.state import (
    NOT_A_ROLE,
    AutomationDraft,
    GeneratedPage,
    GeneratedScript,
    HostedAutomationDraft,
    ModelUsage,
    NodeEvent,
    OllamaAutomationDraft,
    Scenario,
    TestPlan,
    ToolCall,
    WorkflowState,
)

log = logging.getLogger(__name__)

# Every model (ollama-fixes 1.22, hosted too since 2026-12-10): the write prompt gets the
# NEWEST snapshot of each page, up to MAX_PAGES pages. Not the last N snapshots: SHOP-17
# snapshotted Cart twice and lost Login, so the model wrote a LoginPage with no elements
# (Ollama) or guessed its labels from the prompt's example (Claude: 'Username', 'Sign in').
MAX_PAGES = 8
MAX_PAGE_CHARS = 6000  # per snapshot
MAX_ERROR_CHARS = 4000
MAX_CODE_CHARS = 4000  # Playwright code of one tool call
MAX_LAST_ERROR_CHARS = 600  # in the final exception
SNAPSHOT_TOOL = "browser_snapshot"

# called with the test plan's text: the browser tools may open the pages it names directly
ToolsFactory = Callable[[str], AbstractAsyncContextManager[list[BaseTool]]]
Gate = Callable[[Path, Sequence[GeneratedScript], Settings], GateResult]
# pages, tool calls, usage, why it stopped early (None = it didn't)
Explored = tuple[list[str], list[ToolCall], list[ModelUsage], str | None]
Explorer = Callable[[TestPlan], Awaitable[Explored]]


class AutomationAgentError(RuntimeError):
    """No gated scripts: exploration saw no page, or two write attempts failed."""


# ---- schema errors: short, with the rejected value (the role list hid it, KAN-27) ----------

MAX_SCHEMA_ERRORS = 5


def _validation_error(err: BaseException) -> ValidationError | None:
    seen: BaseException | None = err
    while seen is not None:  # the parser may wrap it: look at the causes
        if isinstance(seen, ValidationError):
            return seen
        seen = seen.__cause__ or seen.__context__
    return None


def answer_of(raw: AIMessage) -> Any:
    """The JSON the model sent: a tool call's args, or JSON text (Ollama's json_schema)."""
    if raw.tool_calls:
        return raw.tool_calls[0]["args"]
    text = raw.content if isinstance(raw.content, str) else ""
    try:
        return json.loads(text)
    except ValueError:
        return text  # not JSON: kept as text for diagnosis


def _named(loc: Sequence[Any], answer: Any) -> str:
    """'pages.5.elements' -> 'pages.5 (LoginPage).elements': the model doesn't see its own
    answer on a retry, so an index alone tells it nothing (SHOP-17, 2026-12-10)."""
    parts = [str(p) for p in loc if not str(p).startswith("literal[")]
    if len(parts) >= 2 and parts[1].isdigit() and isinstance(answer, dict):
        items = answer.get(parts[0])
        index = int(parts[1])
        if isinstance(items, list) and index < len(items) and isinstance(items[index], dict):
            label = items[index].get("name") or items[index].get("scenario_id")
            if isinstance(label, str) and label:
                parts[1] = f"{parts[1]} ({label})"
    return ".".join(parts)


def schema_error_text(err: BaseException, answer: Any = None) -> str:
    """One line per field: where (with the page's or script's name when `answer`, the parsed
    JSON the model sent, is given), what was given, and a hint where one helps.
    Pydantic's own text lists all 59 allowed roles before the value it rejected."""
    found = _validation_error(err)
    if found is None:
        return str(err)
    lines: list[str] = []
    places: set[str] = set()
    for e in found.errors(include_url=False):
        place = _named(e["loc"], answer)
        if e["type"] == "none_required" and place in places:
            continue  # the `| None` half of the same field: no news
        places.add(place)
        given = e.get("input")
        if e["type"] == "literal_error":
            line = f"{place}: {given!r} is not allowed"
            if place.endswith(".role") and given in NOT_A_ROLE:
                line += (
                    f" ({given!r} in a snapshot is not a role: use text, or the role of "
                    'the control it belongs to, e.g. {"role": "combobox", "name": "Sort by"})'
                )
        elif e["type"] == "none_required":
            line = f"{place}: {given!r} is not allowed"
        elif e["type"] == "too_short" and place.endswith(".elements"):
            line = (
                f"{place}: a page object needs at least 1 element; add the elements its "
                "snapshot shows that the scenarios use"
            )
        else:
            line = f"{place}: {e['msg']}"
        lines.append(line)
    more = len(lines) - MAX_SCHEMA_ERRORS
    shown = lines[:MAX_SCHEMA_ERRORS] + ([f"... and {more} more"] if more > 0 else [])
    return "; ".join(shown)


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


def start_url(settings: Settings) -> str:
    return f"{str(settings.target_base_url).rstrip('/')}/login"


def explore_message(plan: TestPlan, start_url: str) -> str:
    return f"Start URL: {start_url}\n\n{plan_message(plan)}"


def without_origin(page: str, origin: str) -> str:
    """'Page URL: http://127.0.0.1:8000/login' -> 'Page URL: /login'. Specs must use relative
    URLs (the gate rejects absolute ones); a model copies what it sees (found 2026-12-08)."""
    return page.replace(origin.rstrip("/"), "")


def write_message(
    plan: TestPlan,
    pages: Sequence[str],
    knowledge: str = "",
    checks: Sequence[str] = (),
    steps: Sequence[str] = (),
) -> str:
    snapshots = "\n\n".join(block("page", p) for p in pages)
    message = f"Story id: {plan.story_id}\n\n{plan_message(plan)}\n\n{snapshots}"
    if steps:  # the actions that worked, as Playwright ran them (D102)
        message += "\n\n" + block("steps", "\n".join(steps))
    if checks:  # what the browser answered to the testing tools (D101)
        message += "\n\n" + block("checks", "\n".join(checks))
    return f"{message}\n\n{knowledge}" if knowledge else message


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
                code="" if m.status == "error" else ran_code(text)[:MAX_CODE_CHARS],
            )
        )
        if m.name == SNAPSHOT_TOOL and m.status != "error" and "### Snapshot" in text:
            pages.append(text[:MAX_PAGE_CHARS])
    return pages, calls


_SNAPSHOT_URL = re.compile(r"^- Page URL: (\S+)", re.MULTILINE)


def latest_per_page(snapshots: Sequence[str], limit: int = MAX_PAGES) -> list[str]:
    """The newest snapshot of each page (by URL path), in the order the pages were first
    visited. More pages than `limit`: the ones visited most recently are kept."""
    newest: dict[str, str] = {}  # path -> text; keeps first-visit order, value = newest
    last_seen: dict[str, int] = {}
    for i, text in enumerate(snapshots):
        found = _SNAPSHOT_URL.search(text)
        key = (urlsplit(found.group(1)).path.rstrip("/") or "/") if found else f"#{i}"
        newest[key] = text
        last_seen[key] = i
    keep = set(sorted(last_seen, key=last_seen.__getitem__)[-limit:])
    return [text for key, text in newest.items() if key in keep]


def first_tool_call_only(message: AIMessage) -> AIMessage | None:
    """The same message with only its first tool call; None if there is nothing to drop.
    Content blocks of the dropped calls go too (Anthropic's tool_use blocks): every tool call
    left in the history must get a result."""
    if len(message.tool_calls) <= 1:
        return None
    kept = message.tool_calls[0]
    content = message.content
    if isinstance(content, list):
        content = [
            b
            for b in content
            if not (
                isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") != kept["id"]
            )
        ]
    return message.model_copy(
        update={"tool_calls": [kept], "invalid_tool_calls": [], "content": content}
    )


class OneToolCallPerTurn(AgentMiddleware[Any, Any, Any]):
    """Keep only the first tool call of each model turn: act, see the result, then decide.

    qwen2.5:14b-instruct wrote the whole journey as ONE turn of 16 calls before it had seen
    a page (SHOP-17, 2026-12-09): about:blank, invented targets ("standard_user_login"), every
    action failed, 500-1300 tokens a turn at 5 tokens/s. Ollama has no parallel_tool_calls
    switch, so this is done in code, for every model. The message keeps its id, so the
    add_messages reducer replaces it in the state.
    """

    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        last = state["messages"][-1] if state["messages"] else None
        trimmed = first_tool_call_only(last) if isinstance(last, AIMessage) else None
        return {"messages": [trimmed]} if trimmed is not None else None

    async def aafter_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return self.after_model(state, runtime)


async def explore(
    model: BaseChatModel,
    tools: list[BaseTool],
    prompt: RenderedPrompt,
    plan: TestPlan,
    settings: Settings,
) -> Explored:
    """(pages, tool calls, usage, why it stopped early: None, or the failed model call).

    Limits in code, whatever the model wants (D26). "end": stop and keep what was seen,
    instead of raising: a half-explored app may still be enough to write the tests. A model
    call that fails (Ollama's "token repeat limit reached", seen 2026-12-10 AFTER every page
    had been explored) is treated the same way: the state after every step is kept, so the
    snapshots taken so far survive the error.
    """
    # (Annotated: each middleware has its own state type; create_agent takes any of them.)
    # OneToolCallPerTurn is LAST: after_model hooks run in reverse list order, so it trims a
    # turn before ToolCallLimitMiddleware counts it (a dropped call costs no budget).
    limits: list[AgentMiddleware[Any, Any, Any]] = [
        ModelCallLimitMiddleware(run_limit=settings.max_explore_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=settings.max_explore_calls, exit_behavior="end"),
        OneToolCallPerTurn(),
    ]
    agent = create_agent(model, tools, system_prompt=prompt.text, middleware=limits)
    first = HumanMessage(explore_message(plan, start_url(settings)))
    messages: list[BaseMessage] = [first]
    stopped: str | None = None
    try:
        # "values": the whole state after every step, so a later failure loses nothing
        async for state in agent.astream({"messages": [first]}, stream_mode="values"):
            messages = cast(list[BaseMessage], state["messages"])
    except ResponseError as exc:
        stopped = str(exc)
    pages, calls = collect(messages)
    usage = [
        usage_from(m, node="automation_explore", prompt_version=prompt.version_id)
        for m in messages
        if isinstance(m, AIMessage)
    ]
    return pages, calls, usage, stopped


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
) -> tuple[list[GeneratedPage], list[str], list[str]]:
    """Code, not the model: drop what no spec uses, check the rest against the snapshots
    (every one exploration took, newest first), then render each page object (D48).
    Returns (pages, problems, what was dropped)."""
    pages, pruned = prune_unused(draft.pages, [s.code for s in draft.scripts])
    problems = page_problems(pages, snapshots)
    return ([] if problems else to_generated(pages)), problems, pruned


def missing_texts(draft: AutomationDraft, snapshots: Sequence[str]) -> dict[str, str]:
    """'LoginPage.signIn' -> 'Sign in': the strings of USED elements no snapshot shows."""
    pages, _ = prune_unused(draft.pages, [s.code for s in draft.scripts])
    out: dict[str, str] = {}
    for page, element, text, _roles in ungrounded(pages, snapshots):
        out.setdefault(f"{page.name}.{element}", text)
    return out


def substitutions(missing: dict[str, str], pages: Sequence[GeneratedPage]) -> list[str]:
    """Elements whose text the model changed after the check said it wasn't on the page:
    "LoginPage.signIn:'Sign in'->'Login'". A person reads these in the run's events: the
    story may name a control the app calls something else (a requirement gap, not a typo)."""
    now = {f"{p.model.name}.{e.name}": e for p in pages for e in p.model.elements}
    out: list[str] = []
    for key, before in missing.items():
        element = now.get(key)
        if element is None:
            continue
        texts = [t for t, _ in locator_texts(element.locator)]
        if before not in texts:
            target = element.locator.target
            out.append(f"{key}:{before!r}->{target.value or target.test_id or ''!r}")
    return out


def make_automation_node(
    model: BaseChatModel,
    explore_prompt: RenderedPrompt,
    write_prompt: RenderedPrompt,
    *,
    settings: Settings,
    tools_factory: ToolsFactory,
    gate: Gate,
    retriever: Retriever = NO_RETRIEVER,
    ollama: bool = False,
    explorer: Explorer | None = None,
) -> AsyncNode:
    """tools_factory and gate are parameters, so tests inject fakes (no browser, no Node).

    ollama=True: the model is Ollama, so the Ollama-only workarounds apply (ollama-fixes):
    the Ollama answer format with its repairs (1.6, 1.7, 1.13, 1.15, 1.19), short named schema
    errors (1.14, 1.24), keeping the snapshots when a
    model call fails (1.23) and keeping failed drafts (1.25). False (a hosted model): none of
    them; the answer format is the original strategy + value one, `meaning` required.

    explorer: runs the explore step instead of explore() + tools_factory
    (USE_CLAUDE_CLI_MODEL: explore_cli.make_cli_explorer, which starts its own browser).
    None = `model` explores, with the tools of tools_factory."""
    schema: type[OllamaAutomationDraft | HostedAutomationDraft] = (
        OllamaAutomationDraft if ollama else HostedAutomationDraft
    )
    # tool-free structured call: stop at Qwen's tool-call token (llm.for_structured_output,
    # Ollama only)
    structured = for_structured_output(model).with_structured_output(schema, include_raw=True)
    system = SystemMessage(write_prompt.text)

    async def automation(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.plan
        if plan is None:
            raise AutomationAgentError("automation ran without a test plan")
        if explorer is not None:
            pages, calls, usage, failed = await explorer(plan)
        else:
            # Step 5: one browser for the whole exploration. explore() returns a failed model
            # call instead of raising: an error leaving this block is wrapped by the MCP
            # client's task group in an ExceptionGroup, which the CLI can't turn into exit 5.
            async with tools_factory(plan_message(plan)) as tools:
                pages, calls, usage, failed = await explore(
                    model, tools, explore_prompt, plan, settings
                )
        stopped = ""
        if failed is not None and not ollama:  # hosted: a failed call ends the run, as before
            raise AutomationAgentError(
                f"exploration stopped: the model call failed ({failed[:MAX_LAST_ERROR_CHARS]}). "
                "Check that the story describes pages the target app has; then run again."
            )
        if failed is not None:  # Ollama only (1.23): keep what was explored
            if not pages:
                raise AutomationAgentError(
                    "exploration stopped before any page snapshot: the model call failed "
                    f"({failed[:MAX_LAST_ERROR_CHARS]}). Run again; if it repeats, check that "
                    "the model is running and the story describes pages the target app has."
                )
            log.warning(
                "exploration ended early, the model call failed (%s); writing the tests "
                "from the %d snapshots taken so far",
                failed[:MAX_LAST_ERROR_CHARS],
                len(pages),
            )
            stopped = " explore=model_error"
        if not pages:
            raise AutomationAgentError(
                f"exploration of {settings.target_base_url} produced no page snapshot"
            )
        origin = str(settings.target_base_url)
        # every snapshot, newest first: what names are checked against (any state of a page)
        explored = [without_origin(p, origin) for p in reversed(pages)]
        pages = [without_origin(p, origin) for p in latest_per_page(pages)]  # the prompt

        # sync search (embedding call + Chroma): in a thread, not on the event loop
        chunks, found = await asyncio.to_thread(
            retrieve,
            retriever,
            plan_query(plan),
            k=settings.knowledge_top_k,
            limit=settings.knowledge_max_chunks,
        )
        knowledge = knowledge_message(chunks)
        approved = state.change_plan_approval is not None and state.change_plan_approval.approved
        if state.change_plan is not None and approved:  # the team's repo: names, conventions
            extra = change_plan_block(state.change_plan)
            knowledge = f"{knowledge}\n\n{extra}" if knowledge else extra

        folder = run_dir(settings, state.run_id)
        checks = observed_checks(calls)
        steps = [without_origin(s, origin) for s in proven_steps(calls)]
        prompt = write_message(plan, pages, knowledge, checks, steps)
        messages: list[BaseMessage] = [system, HumanMessage(prompt)]
        stages: list[str] = []
        attempts: list[dict[str, Any]] = []  # kept for diagnosis if both fail
        missing: dict[str, str] = {}  # element -> text the check didn't find, first seen
        for attempt in (1, 2):
            out = cast(dict[str, Any], await structured.ainvoke(messages))
            raw = cast(AIMessage, out["raw"])
            usage.append(
                usage_from(raw, node="automation_write", prompt_version=write_prompt.version_id)
            )
            parsed = out["parsed"]
            draft: AutomationDraft | None = None
            parse_error: BaseException | None = out["parsing_error"]
            if isinstance(parsed, OllamaAutomationDraft | HostedAutomationDraft):
                try:
                    draft = parsed.to_draft()
                except ValidationError as exc:  # the converted page data broke a rule
                    parse_error = exc
            if draft is not None:
                scripts, problems = to_scripts(plan, draft)
                page_objects, page_issues, pruned = to_pages(draft, explored)
                problems += page_issues
                if problems:
                    stages.append("draft")
                    error = "; ".join(problems)
                    for key, text in missing_texts(draft, explored).items():
                        missing.setdefault(key, text)
                else:
                    write_scripts(folder, scripts, page_objects)
                    # subprocesses block: run the gate in a thread, not on the event loop
                    result = await asyncio.to_thread(gate, folder, scripts, settings)
                    stages.append(result.stage)
                    if result.ok:
                        write_snapshots(folder, pages)  # D45: what the specs were written from
                        changed = substitutions(missing, page_objects)
                        if changed:
                            log.warning("locator text changed after the check: %s", changed)
                        detail = (
                            f"attempt={attempt} scripts={len(scripts)} "
                            f"page_objects={len(page_objects)} snapshots={len(pages)} "
                            f"tool_calls={len(calls)}"
                            + (f" steps={len(steps)}" if steps else "")
                            + (f" checks={len(checks)}" if checks else "")
                            + (f" pruned={','.join(pruned)}" if pruned else "")
                            + (f" substituted={','.join(changed)}" if changed else "")
                            + f" gate={','.join(stages)}{found}{stopped}"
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
                # Ollama only (1.13, 1.14, 1.24): short lines, named pages, role hints.
                # Hosted: the validation error as Pydantic gives it.
                error = (
                    schema_error_text(cast(BaseException, parse_error), answer_of(raw))
                    if ollama
                    else str(parse_error)
                )
            attempts.append({"stage": stages[-1], "error": error, "answer": answer_of(raw)})
            retry = (
                f"Your scripts did not pass the checks: {error[:MAX_ERROR_CHARS]}\n"
                "Answer again with all page objects and all scripts, one per scenario."
            )
            messages.append(HumanMessage(retry))
        discard(folder)  # never leave code that failed the gate on disk
        # Ollama only (1.25): keep what was sent and answered, data only, never run
        kept = (
            f" (sent and answered: {keep_failed(settings, state.run_id, prompt, attempts)})"
            if ollama
            else ""
        )
        # The last error is in the message: a CLI user must see WHY, the folder is gone.
        raise AutomationAgentError(
            f"no gated scripts for {plan.story_id} after 2 attempts "
            f"(gate: {','.join(stages)}): {error[:MAX_LAST_ERROR_CHARS]}{kept}"
        )

    return automation
