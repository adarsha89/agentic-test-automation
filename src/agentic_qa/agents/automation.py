"""Automation Agent: TestPlan + live pages -> one gated Playwright spec per scenario.

Two phases (D22):
1. explore: a bounded `create_agent` loop over the Step 5 browser tools; the result is the
   page snapshots it saw (text) and a trace of every tool call (rule 4).
2. write: one structured call (AutomationDraft): page objects as data + specs (Step 6
   revision, POM). With write_tools (2026-12-19) the call is a bounded `create_agent` loop
   over the same browser tools, in the same browser, so the model can check doubtful
   locators live before it answers; otherwise it has no tools. Code checks the page data
   against the snapshots (the write step's own included), renders the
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
from collections.abc import Awaitable, Callable, Mapping, Sequence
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
    ToolCallRequest,
)
from langchain.agents.structured_output import (
    StructuredOutputError,
    StructuredOutputValidationError,
    ToolStrategy,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from ollama import ResponseError
from pydantic import ValidationError, create_model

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
from agentic_qa.automation.tags import story_tag
from agentic_qa.automation.writer import (
    discard,
    keep_failed,
    run_dir,
    write_scripts,
    write_snapshots,
)
from agentic_qa.automation_repo.render import change_plan_block
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import AsyncNode, Update
from agentic_qa.knowledge import NO_RETRIEVER, Retriever, knowledge_message, plan_query, retrieve
from agentic_qa.llm import for_structured_output, usage_from
from agentic_qa.state import (
    NOT_A_ROLE,
    AutomationDraft,
    ExpectationMismatch,
    GeneratedPage,
    GeneratedScript,
    HostedAutomationDraft,
    ModelUsage,
    NodeEvent,
    OllamaAutomationDraft,
    Scenario,
    ScriptRepair,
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
MAX_PAGE_OBJECT_CHARS = 3000  # per page object in a repair message
SNAPSHOT_TOOL = "browser_snapshot"

# called with the test plan's text: the browser tools may open the pages it names directly
ToolsFactory = Callable[[str], AbstractAsyncContextManager[list[BaseTool]]]
Gate = Callable[[Path, Sequence[GeneratedScript], EngineConfig], GateResult]
# pages, tool calls, usage, why it stopped early (None = it didn't)
Explored = tuple[list[str], list[ToolCall], list[ModelUsage], str | None]
Explorer = Callable[[TestPlan], Awaitable[Explored]]


class AutomationAgentError(RuntimeError):
    """No gated scripts: exploration saw no page, or every write attempt failed."""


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


# ---- gate errors: quote the line and say how to fix it (SHOP-11, 2026-12-17) ---------------
# The raw ESLint text alone was not enough: Claude sent the same allTextContents() comparison
# on both attempts. The model doesn't see its own answer on a retry, so the line is quoted.
# Hints are kept for the rules models break again and again; any other rule gets its docs URL.

GATE_HINTS = {
    "playwright/prefer-web-first-assertions": (
        "assert on the locator, so Playwright waits and retries: for the exact texts of a list "
        "use `await expect(locator).toHaveText([...])` (likewise toBeVisible, toHaveValue, "
        "toHaveCount). Read texts with allTextContents() only to compare them with a value the "
        "test computes, such as a sorted copy, never with a fixed list."
    ),
    # SHOP-11 attempt 2: the assertion was removed, the variable it read into was left
    "@typescript-eslint/no-unused-vars": (
        "every variable must be used: delete the line, or assert on the value it holds. A "
        "list's texts are checked on the locator (`await expect(locator).toHaveText([...])`), "
        "not read into a variable first."
    ),
}
MAX_QUOTED_LINES = 8


def gate_error_text(
    result: GateResult, files: Mapping[str, str], limit: int = MAX_ERROR_CHARS
) -> str:
    """The gate's errors for the model: the raw text, each failing line quoted from `files`
    (path -> code, as on disk after the gate) and one hint per rule. The quotes and hints
    are kept whole; the raw text is cut to make room for them."""
    raw = f"({result.stage}) {result.errors}"
    quoted: list[str] = []
    rules: dict[str, str] = {}  # rule -> docs URL, in order of appearance
    for problem in result.problems:
        lines = files.get(problem.file, "").splitlines()
        if 0 < problem.line <= len(lines) and len(quoted) < MAX_QUOTED_LINES:
            quoted.append(f"  {problem.file}:{problem.line}: {lines[problem.line - 1].strip()}")
        if problem.rule:
            rules.setdefault(problem.rule, problem.docs)
    hints = [
        f"- {rule}: {GATE_HINTS[rule]}" if rule in GATE_HINTS else f"- {rule}: see {docs}"
        for rule, docs in rules.items()
        if rule in GATE_HINTS or docs
    ]
    extra = ""
    if quoted:
        extra += "\nThe failing lines:\n" + "\n".join(quoted)
    if hints:
        extra += "\nHow to fix:\n" + "\n".join(hints)
    if not extra:
        return raw[:limit]
    return raw[: max(0, limit - len(extra))] + extra


def repair_message(
    failing: Sequence[GeneratedScript], pages: Sequence[GeneratedPage], error: str
) -> str:
    """Only what a repair needs: the rejected specs as they are on disk, the page objects
    they may use (rendered code: element and action names) and the errors."""
    specs = "\n\n".join(
        block("spec", f"// {s.path} ({s.scenario_ids[0]})\n{s.code}") for s in failing
    )
    objects = "\n\n".join(block("page_object", p.code[:MAX_PAGE_OBJECT_CHARS]) for p in pages)
    ids = ", ".join(s.scenario_ids[0] for s in failing)
    return (
        f"These specs did not pass the checks: {ids}. The page objects and every other spec "
        "passed and stay as they are: do not send them.\n"
        f"Answer with ScriptRepair: one script per scenario id ({ids}), each the whole file, "
        "with every error below fixed. Use only the page objects' elements and actions shown "
        "here.\n\n"
        f"{specs}\n\n{objects}\n\n{block('errors', error)}"
    )


def with_codes(draft: AutomationDraft, codes: Mapping[str, str]) -> AutomationDraft:
    """The draft with some scripts' code replaced: scenario id -> new code."""
    if not codes:
        return draft
    scripts = tuple(
        d.model_copy(update={"code": codes[d.scenario_id]}) if d.scenario_id in codes else d
        for d in draft.scripts
    )
    return draft.model_copy(update={"scripts": scripts})


def fixed_codes(
    scripts: Sequence[GeneratedScript], fixed: Sequence[tuple[str, str]]
) -> dict[str, str]:
    """eslint --fix rewrote these specs on disk: scenario id -> the code as it is now."""
    by_path = {s.path: s.scenario_ids[0] for s in scripts}
    return {by_path[path]: code for path, code in fixed if path in by_path}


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


def start_url(settings: EngineConfig) -> str:
    return settings.target_start_url


def users_block(settings: EngineConfig, *, for_code: bool = False) -> str:
    """Your own app only: its test users. The explorer types the placeholder of a password;
    the writer (for_code) gets the exact fixture values. The ShopFlow prompts name its one
    user themselves."""
    if settings.target_kind != "external" or not settings.target_users:
        return ""
    lines = [
        f"{u.name} ({u.username}): credentials.{u.name}.username, credentials.{u.name}.password"
        if for_code
        else f"{u.name}: username {u.username}, password {u.placeholder}"
        for u in settings.target_users
    ]
    return block("test_users", "\n".join(lines))


def explore_message(plan: TestPlan, start_url: str, users: str = "") -> str:
    message = f"Start URL: {start_url}\n\n{plan_message(plan)}"
    if not users:
        return message
    # The last line matters: without it qwen2.5 wrote the whole session at once, with invented
    # fields, until Ollama stopped it (Helpdesk, 2026-12-13). With it: one call, then it waits.
    return f"{message}\n\n{users}\n\nStart now: open the start URL."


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
    message = (
        f"Story id: {plan.story_id}\nStory tag: {story_tag(plan.story_id)}\n\n"
        f"{plan_message(plan)}\n\n{snapshots}"
    )
    if steps:  # the actions that worked, as Playwright ran them (D102)
        message += "\n\n" + block("steps", "\n".join(steps))
    if checks:  # what the browser answered to the testing tools (D101)
        message += "\n\n" + block("checks", "\n".join(checks))
    return f"{message}\n\n{knowledge}" if knowledge else message


def reported_mismatches(
    draft: AutomationDraft, scripts: Sequence[GeneratedScript]
) -> tuple[ExpectationMismatch, ...]:
    """What the writer said the pages contradict (SHOP-20), for the scenarios that kept a
    test, each once. Shown at "Review the tests"; failure analysis keeps it a product bug."""
    kept = {i for s in scripts for i in s.scenario_ids}
    seen: dict[tuple[str, str], ExpectationMismatch] = {}
    for m in draft.mismatches:
        if m.scenario_id in kept:
            seen.setdefault((m.scenario_id, m.expected.strip()), m)
    return tuple(seen.values())


MAX_PREVIOUS_TEST_CHARS = 30_000  # the tests a reviewer sent back, all files together


def change_request_message(
    scripts: Sequence[GeneratedScript], pages: Sequence[GeneratedPage], requests: Sequence[str]
) -> str:
    """The reviewer sent the tests back (approve_scripts): the tests they saw, and what they
    asked for, oldest first. The latest request is new; the earlier ones are already in."""
    files = [*((s.path, s.code) for s in scripts), *((p.path, p.code) for p in pages)]
    previous = "\n\n".join(f"// {path}\n{code}" for path, code in files)
    if len(previous) > MAX_PREVIOUS_TEST_CHARS:
        previous = previous[:MAX_PREVIOUS_TEST_CHARS] + "\n// … (cut)"
    asked = "\n".join(f"{n}. {text}" for n, text in enumerate(requests, start=1))
    return (
        "The reviewer sent the tests back. <previous_tests> holds the tests they reviewed; "
        "<review_comments> what they asked to change, oldest first: the last one is new.\n"
        + block("previous_tests", previous)
        + "\n"
        + block("review_comments", asked)
    )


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
    settings: EngineConfig,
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
    first = HumanMessage(explore_message(plan, start_url(settings), users_block(settings)))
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

# The write step's answer, by the name every model and test knows (with_structured_output
# names the tool after the schema's title; ToolStrategy after its class name).
ANSWER_TOOL = "AutomationDraft"
WRITE_ANSWERS: dict[bool, type[OllamaAutomationDraft | HostedAutomationDraft]] = {
    True: create_model(ANSWER_TOOL, __base__=OllamaAutomationDraft),
    False: create_model(ANSWER_TOOL, __base__=HostedAutomationDraft),
}
BUDGET_SPENT = (
    "Not run: no browser calls are left for this answer. Answer now with AutomationDraft; "
    "give a locator you could not check validated false."
)
NO_ANSWER = (
    "the model stopped without an AutomationDraft answer (its browser or turn budget ran out, "
    "or it answered in text)"
)


class BrowserBudget(AgentMiddleware[Any, Any, Any]):
    """At most `limit` browser calls in one write call; past it a call is not run and the
    model is told to answer. Not ToolCallLimitMiddleware: it counts the AutomationDraft answer
    as a tool call too, and with exit_behavior "end" blocks the answer itself (langchain 1.5).
    The answer is never a tool call this sees: create_agent parses it in the model step."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit
        self.used = 0

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        if self.used >= self.limit:
            call = request.tool_call
            return ToolMessage(
                BUDGET_SPENT, tool_call_id=call["id"], name=call["name"], status="error"
            )
        self.used += 1
        return await handler(request)


async def write_with_browser(
    model: BaseChatModel,
    tools: list[BaseTool],
    system: str,
    messages: Sequence[BaseMessage],
    *,
    ollama: bool,
    settings: EngineConfig,
) -> tuple[dict[str, Any], list[BaseMessage]]:
    """One write call in which the model may check its locators in the browser first.

    Returns what with_structured_output(include_raw=True) returns (raw, parsed,
    parsing_error), so the write loop treats both kinds of call alike, and the messages this
    call added (browser calls, their results, the answer). handle_errors=False: a draft that
    fails validation comes back as parsing_error, like the tool-free call, and the write loop
    retries it with its own error text, instead of create_agent retrying inside its budget."""
    agent = create_agent(
        model,
        tools,
        system_prompt=system,
        middleware=[
            ModelCallLimitMiddleware(run_limit=settings.max_write_model_calls, exit_behavior="end"),
            BrowserBudget(settings.max_write_tool_calls),
            OneToolCallPerTurn(),
        ],
        response_format=ToolStrategy(
            WRITE_ANSWERS[ollama], handle_errors=False, tool_message_content="Answer received."
        ),
    )
    sent = len(messages)
    transcript: list[BaseMessage] = list(messages)
    final: dict[str, Any] = {}
    try:
        # (cast: the input is the agent's state TypedDict; a plain dict is what it accepts)
        start = cast(Any, {"messages": list(messages)})
        async for final in agent.astream(start, stream_mode="values"):
            transcript = cast(list[BaseMessage], final["messages"])
    except StructuredOutputError as exc:
        added = [*transcript[sent:], exc.ai_message]
        cause = exc.source if isinstance(exc, StructuredOutputValidationError) else exc
        return {"raw": exc.ai_message, "parsed": None, "parsing_error": cause}, added
    added = transcript[sent:]
    raw = next((m for m in reversed(added) if isinstance(m, AIMessage)), AIMessage(""))
    parsed = final.get("structured_response")
    error = None if parsed is not None else ValueError(NO_ANSWER)
    return {"raw": raw, "parsed": parsed, "parsing_error": error}, added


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
    tag = story_tag(plan.story_id)  # the gate requires it in every spec
    scripts = [
        GeneratedScript(
            path=f"{sid.lower()}.spec.ts", scenario_ids=(sid,), code=by_id[sid].code, tag=tag
        )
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
    settings: EngineConfig,
    tools_factory: ToolsFactory,
    gate: Gate,
    retriever: Retriever = NO_RETRIEVER,
    ollama: bool = False,
    explorer: Explorer | None = None,
    write_tools: bool = False,
) -> AsyncNode:
    """tools_factory and gate are parameters, so tests inject fakes (no browser, no Node).

    ollama=True: the model is Ollama, so the Ollama-only workarounds apply (ollama-fixes):
    the Ollama answer format with its repairs (1.6, 1.7, 1.13, 1.15, 1.19), short named schema
    errors (1.14, 1.24), keeping the snapshots when a
    model call fails (1.23) and keeping failed drafts (1.25). False (a hosted model): none of
    them; the answer format is the original strategy + value one, `meaning` required.

    explorer: runs the explore step instead of explore() + tools_factory
    (USE_CLAUDE_CLI_MODEL: explore_cli.make_cli_explorer, which starts its own browser).
    None = `model` explores, with the tools of tools_factory.

    write_tools=True (2026-12-19): the write call may use the browser tools too, to check
    doubtful locators in the live app (write_with_browser, at most
    settings.max_write_tool_calls browser calls per attempt). The browser stays open from
    exploring to the last write attempt, so the writer finds the app as exploring left it
    (logged in). Repair calls stay tool-free. False: one tool-free call per attempt."""
    schema: type[OllamaAutomationDraft | HostedAutomationDraft] = (
        OllamaAutomationDraft if ollama else HostedAutomationDraft
    )
    # tool-free structured call: stop at Qwen's tool-call token (llm.for_structured_output,
    # Ollama only)
    structured = for_structured_output(model).with_structured_output(schema, include_raw=True)
    repairing = for_structured_output(model).with_structured_output(ScriptRepair, include_raw=True)
    system = SystemMessage(write_prompt.text)

    async def run(state: WorkflowState, plan: TestPlan, browser: list[BaseTool] | None) -> Update:
        """browser: the open browser's tools, for exploring and checking locators; None = no
        browser for the write step (exploring opens its own, as before 2026-12-19)."""
        if explorer is not None:
            pages, calls, usage, failed = await explorer(plan)
        elif browser is not None:
            pages, calls, usage, failed = await explore(
                model, browser, explore_prompt, plan, settings
            )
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
        origin = settings.target_origin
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
        if users := users_block(settings, for_code=True):
            prompt += f"\n\n{users}"
        if browser is not None and write_tools:  # the snapshots' URLs are relative: the origin
            prompt += (
                f"\n\nThe browser is open where exploring ended. Start URL: {start_url(settings)}"
            )
        revision = len(state.script_change_requests)
        if revision:  # back from "Review the tests" or "Review the failed run" with a comment
            prompt += "\n\n" + change_request_message(
                state.scripts, state.pages, state.script_change_requests
            )
        messages: list[BaseMessage] = [system, HumanMessage(prompt)]
        stages: list[str] = []
        attempts: list[dict[str, Any]] = []  # kept for diagnosis if every attempt fails
        missing: dict[str, str] = {}  # element -> text the check didn't find, first seen
        autofixed: set[str] = set()  # specs eslint --fix rewrote
        error = ""

        async def gated(
            draft: AutomationDraft,
        ) -> tuple[
            AutomationDraft, list[GeneratedScript], list[GeneratedPage], list[str], GateResult | str
        ]:
            """Write the draft and run the gate. Returns the draft with eslint's fixes, its
            scripts and page objects as on disk, what was pruned, and the gate's result, or
            the draft's problems (text) when it could not be written."""
            scripts, problems = to_scripts(plan, draft)
            page_objects, page_issues, pruned = to_pages(draft, explored)
            problems += page_issues
            if problems:
                for key, text in missing_texts(draft, explored).items():
                    missing.setdefault(key, text)
                return draft, scripts, page_objects, pruned, "; ".join(problems)
            write_scripts(folder, scripts, page_objects)
            # subprocesses block: run the gate in a thread, not on the event loop
            result = await asyncio.to_thread(gate, folder, scripts, settings)
            if codes := fixed_codes(scripts, result.fixed):
                autofixed.update(s.path for s in scripts if s.scenario_ids[0] in codes)
                draft = with_codes(draft, codes)
                scripts = [
                    s.model_copy(update={"code": codes[s.scenario_ids[0]]})
                    if s.scenario_ids[0] in codes
                    else s
                    for s in scripts
                ]
            return draft, scripts, page_objects, pruned, result

        def written(
            scripts: Sequence[GeneratedScript], pages: Sequence[GeneratedPage]
        ) -> dict[str, str]:
            return {s.path: s.code for s in scripts} | {p.path: p.code for p in pages}

        async def repair(
            failing: Sequence[GeneratedScript], pages: Sequence[GeneratedPage], text: str
        ) -> tuple[dict[str, str], AIMessage, str]:
            """One repair call: (scenario id -> new code for the specs asked about, the raw
            answer, why nothing usable came back)."""
            ask = HumanMessage(repair_message(failing, pages, text))
            out = cast(dict[str, Any], await repairing.ainvoke([system, HumanMessage(prompt), ask]))
            raw = cast(AIMessage, out["raw"])
            usage.append(
                usage_from(raw, node="automation_write", prompt_version=write_prompt.version_id)
            )
            parsed = out["parsed"]
            if not isinstance(parsed, ScriptRepair):
                return {}, raw, str(out["parsing_error"])
            wanted = {s.scenario_ids[0] for s in failing}
            codes = {d.scenario_id: d.code for d in parsed.scripts if d.scenario_id in wanted}
            return codes, raw, "" if codes else f"no script for {', '.join(sorted(wanted))}"

        async def write(messages: Sequence[BaseMessage]) -> dict[str, Any]:
            """One write call: tool-free, or with the browser (write_tools). What the browser
            showed joins `explored`, so a name the writer checked live counts as grounded."""
            version = write_prompt.version_id
            if browser is None or not write_tools:
                out = cast(dict[str, Any], await structured.ainvoke(messages))
                raw = cast(AIMessage, out["raw"])
                usage.append(usage_from(raw, node="automation_write", prompt_version=version))
                return out
            out, answers = await write_with_browser(
                model, browser, write_prompt.text, messages[1:], ollama=ollama, settings=settings
            )
            seen, used = collect(answers)
            calls.extend(c for c in used if c.name != ANSWER_TOOL)
            explored[:0] = [without_origin(p, origin) for p in reversed(seen)]
            usage.extend(
                usage_from(m, node="automation_write", prompt_version=version)
                for m in answers
                if isinstance(m, AIMessage) and m.usage_metadata  # not the limit's own message
            )
            return out

        for attempt in range(1, settings.max_write_attempts + 1):
            out = await write(messages)
            raw = cast(AIMessage, out["raw"])
            parsed = out["parsed"]
            draft: AutomationDraft | None = None
            parse_error: BaseException | None = out["parsing_error"]
            if isinstance(parsed, OllamaAutomationDraft | HostedAutomationDraft):
                try:
                    draft = parsed.to_draft()
                except ValidationError as exc:  # the converted page data broke a rule
                    parse_error = exc
            if draft is None:
                stages.append("schema")
                # Ollama only (1.13, 1.14, 1.24): short lines, named pages, role hints.
                # Hosted: the validation error as Pydantic gives it.
                error = (
                    schema_error_text(cast(BaseException, parse_error), answer_of(raw))
                    if ollama
                    else str(parse_error)
                )
            else:
                draft, scripts, page_objects, pruned, result = await gated(draft)
                repairs = 0
                dropped: list[str] = []
                # Repair rounds: only the specs that failed go back; the rest stay frozen.
                while (
                    isinstance(result, GateResult)
                    and not result.ok
                    and (failing_paths := result.failing_specs())
                    and repairs < settings.max_repair_rounds
                ):
                    stages.append(result.stage)
                    repairs += 1
                    error = gate_error_text(result, written(scripts, page_objects))
                    failing = [s for s in scripts if s.path in failing_paths]
                    codes, answer, why = await repair(failing, page_objects, error)
                    attempts.append(
                        {"stage": result.stage, "error": error, "answer": answer_of(answer)}
                    )
                    stages.append("repair")
                    if not codes:  # an unusable answer costs the round, nothing else
                        log.warning("repair round %d of %s: %s", repairs, plan.story_id, why)
                        continue
                    draft, scripts, page_objects, pruned, result = await gated(
                        with_codes(draft, codes)
                    )
                # Still failing in some specs only: drop them if enough scenarios passed.
                if (
                    isinstance(result, GateResult)
                    and not result.ok
                    and (failing_paths := result.failing_specs())
                ):
                    kept = [
                        d
                        for d in draft.scripts
                        if f"{d.scenario_id.lower()}.spec.ts" not in failing_paths
                    ]
                    share = len(kept) / len(plan.scenarios)
                    if kept and share >= settings.min_gated_fraction:
                        stages.append(result.stage)
                        error = gate_error_text(result, written(scripts, page_objects))
                        dropped = sorted(
                            s.scenario_ids[0] for s in scripts if s.path in failing_paths
                        )
                        log.warning(
                            "%s: dropping %s, still failing the gate after %d repair rounds: %s",
                            plan.story_id,
                            ", ".join(dropped),
                            repairs,
                            error[:MAX_LAST_ERROR_CHARS],
                        )
                        draft = draft.model_copy(update={"scripts": tuple(kept)})
                        scripts = [s for s in scripts if s.path not in failing_paths]
                        page_objects, page_issues, pruned = to_pages(draft, explored)
                        if page_issues:  # can't happen: the same pages passed before
                            result = "; ".join(page_issues)
                        else:
                            write_scripts(folder, scripts, page_objects)
                            result = await asyncio.to_thread(gate, folder, scripts, settings)
                if isinstance(result, GateResult) and result.ok:
                    stages.append(result.stage)
                    write_snapshots(folder, pages)  # D45: what the specs were written from
                    changed = substitutions(missing, page_objects)
                    if changed:
                        log.warning("locator text changed after the check: %s", changed)
                    fixed = sorted(autofixed & {s.path for s in scripts})
                    mismatches = reported_mismatches(draft, scripts)
                    detail = (
                        f"attempt={attempt} scripts={len(scripts)} "
                        f"page_objects={len(page_objects)} snapshots={len(pages)} "
                        f"tool_calls={len(calls)}"
                        + (f" steps={len(steps)}" if steps else "")
                        + (f" checks={len(checks)}" if checks else "")
                        + (f" pruned={','.join(pruned)}" if pruned else "")
                        + (f" substituted={','.join(changed)}" if changed else "")
                        + (f" repairs={repairs}" if repairs else "")
                        + (f" autofixed={','.join(fixed)}" if fixed else "")
                        + (f" dropped={','.join(dropped)}" if dropped else "")
                        + (f" revision={revision}" if revision else "")
                        + (
                            f" mismatches={','.join(sorted({m.scenario_id for m in mismatches}))}"
                            if mismatches
                            else ""
                        )
                        + f" gate={','.join(stages)}{found}{stopped}"
                    )
                    return {
                        "scripts": tuple(scripts),
                        "pages": tuple(page_objects),
                        "expectation_mismatches": mismatches,
                        "tool_calls": calls,
                        "usage": usage,
                        "events": [NodeEvent(node="automation", detail=detail)],
                    }
                if isinstance(result, str):
                    stages.append("draft")
                    error = result
                else:
                    stages.append(result.stage)
                    error = gate_error_text(result, written(scripts, page_objects))
            attempts.append({"stage": stages[-1], "error": error, "answer": answer_of(raw)})
            retry = (
                f"Your scripts did not pass the checks: {error[:MAX_ERROR_CHARS]}\n"
                "Answer again with all page objects and all scripts, one per scenario."
            )
            messages.append(HumanMessage(retry))
        discard(folder)  # never leave code that failed the gate on disk
        # Kept for every model (1.25, hosted too since SHOP-11): data only, never run
        kept_at = keep_failed(settings, state.run_id, prompt, attempts)
        # The last error is in the message: a CLI user must see WHY, the folder is gone.
        raise AutomationAgentError(
            f"no gated scripts for {plan.story_id} after {settings.max_write_attempts} attempts "
            f"(gate: {','.join(stages)}): {error[:MAX_LAST_ERROR_CHARS]}"
            f" (sent and answered: {kept_at})"
        )

    async def automation(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        plan = state.plan
        if plan is None:
            raise AutomationAgentError("automation ran without a test plan")
        if not write_tools:
            return await run(state, plan, None)
        # One browser from exploring to the last write attempt. An error leaving this block
        # would be wrapped by the MCP client's task group in an ExceptionGroup, which the CLI
        # can't turn into exit 5: it is raised again, as it was, once the browser is closed.
        failure: Exception | None = None
        async with tools_factory(plan_message(plan)) as tools:
            try:
                return await run(state, plan, tools)
            except Exception as exc:
                failure = exc
        raise failure or AutomationAgentError("the browser closed before the tests were written")

    return automation
