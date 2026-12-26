"""App exploration as a LangGraph subgraph: a copy of app_exploration/explore_app.py.

The subgraph runs a browser agent (Playwright MCP) through the numbered steps in the
`user_input` it receives when the graph runs, records each verified step, saves an ARIA
snapshot of every page it reaches, stores the locators it used and takes a final screenshot.

    TaskMaster --(steps left)--> Task --> TaskMaster --(all done)--> Screenshot --> END

How it differs from the original script:
- No hard-coded USER_INPUT: the steps come from the state when the graph runs.
  `ExploreInput` is what the subgraph reads, `ExploreOutput` is what it returns.
- `build_explore_graph(model, tools, storage)` returns the compiled subgraph without running
  it. Add it to a parent graph as a node (`parent.add_node("explore", explore_graph)`). The
  parent state must have a `user_input` field, and it receives the `ExploreOutput` fields
  it also has.
- Every place the run writes to is a placeholder in `ExploreStorage` (see "Storage
  placeholders" below). Nothing is written next to this module.
- The MCP connection uses langchain-mcp-adapters (`explore_tools`), as the rest of
  agentic_qa does. The original used `langchain.mcp.MCPAdapter`, which needs fastmcp, and
  fastmcp is not a dependency of this project.

The browser tools exist only inside the `async with explore_tools(...)` block, so the parent
graph must run inside that block.

    uv run python -m agentic_qa.explore_app steps.txt     # or: ... < steps.txt
"""

import asyncio
import base64
import json
import logging
import re
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ModelRequest,
    ToolCallRequest,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from ollama import ResponseError
from pydantic import BaseModel

from agentic_qa.engine.config import PROJECT_ROOT, SANDBOX_ROOT
from agentic_qa.tools.playwright_mcp import SERVER_BIN

logger = logging.getLogger(__name__)

# ---- Storage placeholders --------------------------------------------------------------------
# PLACEHOLDER: decide where exploration output belongs (one folder per run? the
# EngineConfig sandbox? a database?). Each default sits under sandbox/, which git ignores.
EXPLORATION_ROOT = SANDBOX_ROOT / "exploration"  # PLACEHOLDER
SNAPSHOTS_DIR = EXPLORATION_ROOT / "snapshots"  # PLACEHOLDER: the <timestamp>-<slug>.md files
SNAPSHOT_INDEX_FILE = SNAPSHOTS_DIR / "index.json"  # PLACEHOLDER: page URL -> snapshot files
LOCATORS_FILE = EXPLORATION_ROOT / "locators.json"  # PLACEHOLDER: page URL -> [{element, locator}]
SCREENSHOTS_DIR = EXPLORATION_ROOT / "screenshots"  # PLACEHOLDER: browser_take_screenshot images
MCP_OUTPUT_DIR = EXPLORATION_ROOT / "mcp-output"  # PLACEHOLDER: files Playwright MCP writes itself


@dataclass(frozen=True)
class ExploreStorage:
    """Where one exploration writes. Pass your own to build_explore_graph and explore_tools
    to change any location. The defaults are the placeholders above."""

    snapshots_dir: Path = SNAPSHOTS_DIR
    snapshot_index_file: Path = SNAPSHOT_INDEX_FILE  # was snapshots/index.json
    locators_file: Path = LOCATORS_FILE  # was locators.json
    screenshots_dir: Path = SCREENSHOTS_DIR  # was screenshots/
    mcp_output_dir: Path = MCP_OUTPUT_DIR  # was the working directory (the stray .yml files)


# ---- Run limits and texts ---------------------------------------------------------------------
MAX_ROUNDS = 20  # TaskMaster -> Task rounds before the run fails
NOT_DONE = "Steps are not completed. Complete all the steps."

NEEDED_TOOLS = frozenset(
    {
        "browser_navigate",
        "browser_snapshot",
        "browser_click",
        "browser_type",
        "browser_press_key",
        "browser_wait_for",
        "browser_find",
        "browser_generate_locator",
        "browser_verify_text_visible",
        "browser_take_screenshot",
    }
)

SYSTEM_PROMPT = """
You are an expert Playwright browser automation executor.

Your responsibility is to execute the task assigned by the
user using Playwright MCP tools step by step and call mark_step_completed after successful
completion of each step.

EXECUTION RULES:

1. Execute the assigned steps in order.
2. Inspect the browser before performing an action.
3. Prefer accessible roles, labels and text.
4. Never invent selectors or snapshot references.
5. Perform browser actions sequentially.
6. Inspect the browser after important actions.
7. Never assume an action succeeded just because
   the tool call returned successfully.
8. If an action fails, inspect the latest browser state
   and attempt an appropriate recovery.
9. Before retrying an action, check whether it has
   already succeeded.
10. Never repeat an action that could create duplicate
    side effects without checking the current state.
11. Do not skip a step because it appears difficult.
12. Call mark_step_completed only after a step is completed and you have verified.
13. Do not fabricate verification evidence.

COMPLETION RULES:

- A step is complete only when its success criteria
  are independently verified.
- If you cannot complete the task assigned by user, report
  the actual blocker and available evidence.
- Never claim that a browser action was successful
  without inspecting the resulting state.
- Recording each step is mandatory. After you verify a step, call
  mark_step_completed(step_number, evidence) with the step's number from
  the user's list. Do not start the next step until it returns "Recorded".

SNAPSHOTS:

- After each page change, call save_page_snapshot with a short
  name, e.g. "cart-page".
- Use get_page_snapshot only for historical reference.
- Never use old snapshot references for browser actions.
"""


class IncompleteRunError(RuntimeError):
    """The steps were still not all completed after MAX_ROUNDS rounds."""


# ---- Subgraph state ---------------------------------------------------------------------------
class ExploreInput(BaseModel):
    """What the subgraph reads from the caller when the graph runs."""

    user_input: str  # numbered steps: "1. ...", "2. ...", one per line


class ExploreOutput(BaseModel):
    """What the subgraph hands back to the parent graph."""

    total_no_of_steps: int = 0
    completed_steps: int = 0
    rounds: int = 0
    screenshots: list[str] = []  # files the Screenshot node saved in storage.screenshots_dir


class ExploreState(ExploreInput, ExploreOutput):
    """The subgraph's own state: the input, the output and the working fields."""

    current_instruction: str = ""
    agent_thread_id: str = ""  # the browser agent's conversation, the same for every round


def count_steps(user_input: str) -> int:
    """Count the numbered steps ("1.", "2.", ...) at the start of a line."""
    return len(re.findall(r"^\s*\d+\.", user_input, re.MULTILINE))


# ---- Step tracking ----------------------------------------------------------------------------
class Progress:
    """Completed-step counter shared by the mark_step_completed tool and the Task node.

    One per compiled subgraph: do not run two explorations of the same graph at once.
    """

    def __init__(self) -> None:
        self.completed = 0
        self.total = 0


def make_mark_step_completed(progress: Progress) -> BaseTool:
    @tool
    def mark_step_completed(step_number: int, evidence: str) -> str:
        """Record that a step from the user's list succeeded. Call it once per step, in order,
        only after you have inspected the browser and verified the step's result.

        Args:
            step_number: Number of the step in the user's list, e.g. 3.
            evidence: What you saw that proves the step succeeded.
        """
        expected = progress.completed + 1
        if step_number != expected:
            return f"Not recorded: step {expected} is the next step to complete, not {step_number}."
        progress.completed += 1
        logger.info("Step %d/%d completed: %s", step_number, progress.total, evidence)
        if progress.completed == progress.total:
            return "Recorded. All steps are completed."
        return f"Recorded. Continue with step {progress.completed + 1}."

    return mark_step_completed


class RecordStepReminder(AgentMiddleware[Any, Any, Any]):
    """Append a reminder to every browser tool result.

    A small model follows the latest tool result far more than the system prompt:
    without this, gpt-oss runs all the browser actions first and records the steps
    only at the end, which it never reaches when it stops early.
    """

    def __init__(self, progress: Progress) -> None:
        super().__init__()
        self.progress = progress

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        result = await handler(request)
        if not request.tool_call["name"].startswith("browser_") or not isinstance(
            result, ToolMessage
        ):
            return result
        step = self.progress.completed + 1
        note = (
            f"\n\nREMINDER: the current step is {step}. If this result shows step {step} "
            f"is done, call mark_step_completed(step_number={step}) now, before any other action."
        )
        if isinstance(result.content, str):
            content: str | list[Any] = result.content + note
        else:
            content = [*result.content, {"type": "text", "text": note}]
        return result.model_copy(update={"content": content})


# ---- Snapshot store (snapshots + their index) -------------------------------------------------
def page_key(url: str) -> str:
    """Treat .../todomvc, .../todomvc/ and .../todomvc/#/ as one page (#/active stays its own)."""
    return url.strip().rstrip("/#")


def load_index(storage: ExploreStorage) -> dict[str, list[str]]:
    """The snapshot index: page URL -> snapshot file names, oldest first."""
    path = storage.snapshot_index_file
    if not path.exists():
        return {}
    index: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8"))
    return index


def add_to_index(storage: ExploreStorage, page: str, file_name: str) -> None:
    index = load_index(storage)
    index.setdefault(page, []).append(file_name)
    storage.snapshot_index_file.parent.mkdir(parents=True, exist_ok=True)
    storage.snapshot_index_file.write_text(json.dumps(index, indent=2), encoding="utf-8")


def tool_text(content: Any) -> str:
    """MCP tools return a list of content blocks: keep the text ones."""
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text")


async def store_snapshot(storage: ExploreStorage, browser_snapshot: BaseTool, name: str) -> str:
    """Save the current page's accessibility snapshot and add it to the snapshot index."""
    text = tool_text(await browser_snapshot.ainvoke({}))
    # The URL comes from the snapshot itself, so the model can't record the wrong page
    match = re.search(r"^- Page URL: (\S+)", text, re.MULTILINE)
    if match is None:
        return "Snapshot not saved: no page URL found. Navigate to a page first."
    page = page_key(match.group(1))
    # The model picks the name: sanitise it so it can't escape the folder
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "page"
    storage.snapshots_dir.mkdir(parents=True, exist_ok=True)
    path = storage.snapshots_dir / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{slug}.md"
    path.write_text(text, encoding="utf-8")
    add_to_index(storage, page, path.name)
    return f"Snapshot created for page {page}: {path.name}"


def make_save_snapshot(storage: ExploreStorage, browser_snapshot: BaseTool) -> BaseTool:
    @tool
    async def save_page_snapshot(name: str) -> str:
        """Save the current page's accessibility snapshot to the snapshots folder.

        Args:
            name: Short label for the page state, e.g. "todos-added".
        """
        return await store_snapshot(storage, browser_snapshot, name)

    return save_page_snapshot


def make_get_page_snapshot(storage: ExploreStorage) -> BaseTool:
    @tool
    def get_page_snapshot(page_url: str) -> str:
        """Fetch the most recently saved snapshot of a page from the snapshots folder.

        This is a stored copy, not the live page: use browser_snapshot to get
        element refs for clicking or typing.

        Args:
            page_url: URL of the page, e.g. "https://example.com/login".
        """
        index = load_index(storage)
        page = page_key(page_url)
        if page not in index:
            known = ", ".join(index) or "none"
            return f"No snapshot saved for page {page}. Pages with snapshots: {known}"
        file_name = index[page][-1]
        path = storage.snapshots_dir / file_name
        if not path.exists():
            return f"Snapshot file {file_name} for page {page} is missing. Save a new one."
        return f"Saved snapshot for page {page} ({file_name}):\n{path.read_text(encoding='utf-8')}"

    return get_page_snapshot


# ---- Locator store ----------------------------------------------------------------------------
def add_locator(storage: ExploreStorage, page: str, element: str, locator: str) -> None:
    """Store a locator under its page, once."""
    path = storage.locators_file
    pages: dict[str, list[dict[str, str]]] = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    )
    entries = pages.setdefault(page, [])
    if any(entry["locator"] == locator for entry in entries):
        return
    entries.append({"element": element, "locator": locator})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")


class LocatorStoreMiddleware(AgentMiddleware[Any, Any, Any]):
    """Save the Playwright locator of every element a browser tool call located,
    and a snapshot of every page the browser arrives on."""

    def __init__(
        self, storage: ExploreStorage, generate_locator: BaseTool, browser_snapshot: BaseTool
    ) -> None:
        super().__init__()
        self.storage = storage
        self.generate_locator = generate_locator
        self.browser_snapshot = browser_snapshot
        self.page: str | None = None  # the page the browser is on
        # Parallel tool calls run one by one, so self.page always fits the current call
        self.lock = asyncio.Lock()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        name, args = request.tool_call["name"], request.tool_call["args"]
        # Other tools can return the URL of a page that is not open (get_page_snapshot)
        if not name.startswith("browser_"):
            return await handler(request)

        async with self.lock:
            # Before the call: a click can open another page or remove the element
            page, locator = self.page, None
            if args.get("target") and name != self.generate_locator.name:
                locator = await self.locator_of(args["target"])

            result = await handler(request)
            if not isinstance(result, ToolMessage):
                return result
            if match := re.search(r"^### Page\n- Page URL: (\S+)", result.text, re.MULTILINE):
                self.page = page_key(match.group(1))
                if self.page != page:  # arrived on another page: snapshot it, every time
                    path = urlparse(self.page).path.strip("/") or "home"
                    logger.info(
                        await store_snapshot(self.storage, self.browser_snapshot, f"auto-{path}")
                    )
            if result.status == "error":
                return result  # not located, or the action on it failed

            # browser_generate_locator only returns a candidate. A later successful action
            # using the target is what commits its locator below.
            if name == "browser_verify_text_visible":  # has no target: read the code it ran
                found = re.search(
                    r"^await expect\(page\.(.+)\)\.toBeVisible\(\);$", result.text, re.MULTILINE
                )
                locator = found.group(1) if found else None

            if page and locator:
                element = args.get("element") or args.get("text") or ""
                add_locator(self.storage, page, element, locator)
            return result

    async def locator_of(self, target: str) -> str | None:
        """Ask Playwright for the locator of a snapshot ref (None if the ref is not on the page)."""
        result = await self.generate_locator.ainvoke(
            {
                "type": "tool_call",
                "id": "locator-store",
                "name": self.generate_locator.name,
                "args": {"target": target},
            }
        )
        if not isinstance(result, ToolMessage) or result.status == "error":
            return None
        return self.parse_result(result)

    @staticmethod
    def parse_result(result: ToolMessage) -> str | None:
        match = re.search(r"^### Result\n(.+)", result.text, re.MULTILINE)
        return match.group(1).strip() if match else None


# ---- Screenshot store -------------------------------------------------------------------------
IMAGE_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def save_screenshot_images(storage: ExploreStorage, result: ToolMessage, label: str) -> list[str]:
    """Write the image blocks of a browser_take_screenshot result to storage.screenshots_dir."""
    blocks = result.content if isinstance(result.content, list) else []
    images = [b for b in blocks if isinstance(b, dict) and b.get("type") == "image"]
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40] or "page"
    saved = []
    for image in images:
        storage.screenshots_dir.mkdir(parents=True, exist_ok=True)
        ext = IMAGE_EXTENSIONS.get(image.get("mime_type", ""), "png")
        path = storage.screenshots_dir / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{slug}.{ext}"
        path.write_bytes(base64.b64decode(image["base64"]))
        saved.append(path.name)
    return saved


class ScreenshotStoreMiddleware(AgentMiddleware[Any, Any, Any]):
    """Save every browser_take_screenshot image in the screenshots folder.

    The model gets a short text note instead of the image: gpt-oss cannot read
    images, and the base64 data would fill its context window.
    """

    def __init__(self, storage: ExploreStorage) -> None:
        super().__init__()
        self.storage = storage

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        if request.tool_call["name"] != "browser_take_screenshot":
            return await handler(request)

        # The folder is ours to choose: drop any file name the model made up
        args = {k: v for k, v in request.tool_call["args"].items() if k != "filename"}
        result = await handler(request.override(tool_call={**request.tool_call, "args": args}))
        if not isinstance(result, ToolMessage) or result.status == "error":
            return result
        saved = save_screenshot_images(self.storage, result, args.get("element") or "page")
        if not saved:
            return result

        blocks = result.content if isinstance(result.content, list) else []
        text = [b for b in blocks if not (isinstance(b, dict) and b.get("type") == "image")]
        text.append({"type": "text", "text": f"Screenshot saved: {', '.join(saved)}"})
        return result.model_copy(update={"content": text})


# ---- Broken tool calls (Ollama) ---------------------------------------------------------------
def is_bad_tool_call(exc: Exception) -> bool:
    """The model mixed text into a tool call: asking again usually works."""
    return isinstance(exc, ResponseError) and "error parsing tool call" in str(exc)


class ToolCallRepairMiddleware(AgentMiddleware[Any, Any, Any]):
    """Retry a broken tool call with feedback, so the retry is not the same request.

    At temperature 0 an identical request gives an identical (broken) answer, so each
    retry adds a message quoting the error and raises the temperature a little.
    """

    def __init__(self, max_retries: int = 3, retry_temperature: float = 0.4) -> None:
        super().__init__()
        self.max_retries = max_retries
        self.retry_temperature = retry_temperature

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[Any]],
    ) -> Any:
        messages = list(request.messages)
        for attempt in range(self.max_retries + 1):
            try:
                if attempt == 0:
                    return await handler(request)
                model = request.model.model_copy(update={"temperature": self.retry_temperature})
                return await handler(request.override(messages=messages, model=model))
            except ResponseError as exc:
                if not is_bad_tool_call(exc) or attempt == self.max_retries:
                    raise
                logger.warning(
                    "Bad tool call, retry %d/%d: %s", attempt + 1, self.max_retries, str(exc)[:120]
                )
                messages.append(
                    HumanMessage(
                        "Your last tool call was not valid JSON and was not run. Error: "
                        f"{str(exc)[:500]}\nCall the tool again. The arguments must be one valid "
                        "JSON object only: no comments, no extra text, and use true, false or null."
                    )
                )
        raise AssertionError("unreachable: the last attempt returns or raises")


# ---- Browser tools ----------------------------------------------------------------------------
def server_connection(storage: ExploreStorage) -> StdioConnection:
    """The same server flags as app_exploration/explore_app.py, with two changes: the project's
    pinned Playwright MCP (`npm ci`) instead of @playwright/mcp@latest, and the files the server
    writes go to storage.mcp_output_dir instead of the working directory."""
    return {
        "transport": "stdio",
        "command": str(SERVER_BIN),
        "args": [
            "--caps=testing,vision",
            "--browser=chrome",
            f"--output-dir={storage.mcp_output_dir}",
        ],
        "cwd": str(PROJECT_ROOT),
    }


@asynccontextmanager
async def explore_tools(storage: ExploreStorage | None = None) -> AsyncIterator[list[BaseTool]]:
    """One Playwright MCP server and one browser for the whole block, with the NEEDED_TOOLS.

    client.get_tools() would open a new session (a new browser) for every tool call;
    client.session() keeps one, so a click acts on the page a navigate opened.
    """
    storage = storage or ExploreStorage()
    client = MultiServerMCPClient({"playwright": server_connection(storage)})
    async with client.session("playwright") as session:
        # handle_tool_errors (the default): an MCP error comes back as a ToolMessage with
        # status="error", which the middlewares above check, instead of an exception
        tools = await load_mcp_tools(session, server_name="playwright")
        yield [t for t in tools if t.name in NEEDED_TOOLS]


def find_tool(tools: Sequence[BaseTool], name: str) -> BaseTool:
    found = next((t for t in tools if t.name == name), None)
    if found is None:
        raise ValueError(f"Playwright MCP tool {name} is missing")
    return found


# ---- The subgraph -----------------------------------------------------------------------------
ExploreGraph = CompiledStateGraph[ExploreState, None, ExploreInput, ExploreOutput]


def build_explore_graph(
    model: BaseChatModel,
    browser_tools: Sequence[BaseTool],
    storage: ExploreStorage | None = None,
) -> ExploreGraph:
    """Compile the exploration subgraph. It does not run: invoke it, or add it to a parent graph,
    with {"user_input": "<numbered steps>"}. `browser_tools` must stay open (explore_tools)
    while the graph runs."""
    storage = storage or ExploreStorage()
    browser_snapshot = find_tool(browser_tools, "browser_snapshot")
    generate_locator = find_tool(browser_tools, "browser_generate_locator")
    take_screenshot = find_tool(browser_tools, "browser_take_screenshot")
    progress = Progress()
    tools = [
        *browser_tools,
        make_save_snapshot(storage, browser_snapshot),
        make_get_page_snapshot(storage),
        make_mark_step_completed(progress),
    ]

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        middleware=[
            RecordStepReminder(progress),  # outermost: adds its note after the others ran
            ScreenshotStoreMiddleware(storage),
            LocatorStoreMiddleware(storage, generate_locator, browser_snapshot),
            ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=8000, keep=3)]),
            ToolCallRepairMiddleware(max_retries=3),  # retries with feedback, not the same request
        ],
    )

    # Node 1: TaskMaster decides what happens next
    def task_master(state: ExploreState) -> dict[str, Any]:
        total = state.total_no_of_steps or count_steps(state.user_input)
        if total == 0:
            raise ValueError("user_input has no numbered steps (1., 2., ...)")
        update: dict[str, Any] = {"total_no_of_steps": total}
        if not state.agent_thread_id:  # first visit: a new agent conversation for this run
            update["agent_thread_id"] = uuid4().hex
        if state.completed_steps >= total:
            return {**update, "current_instruction": ""}  # all done: end
        if state.rounds >= MAX_ROUNDS:
            raise IncompleteRunError(
                f"Only {state.completed_steps} of {total} steps completed "
                f"after {state.rounds} rounds."
            )
        if state.completed_steps == 0:
            instruction = f"Complete the rest of these steps successfully:\n{state.user_input}"
        else:
            instruction = NOT_DONE
        return {**update, "current_instruction": instruction}

    def after_task_master(state: ExploreState) -> str:
        return "screenshot" if state.completed_steps >= state.total_no_of_steps else "task"

    # Node 2: Task runs the browser agent on the remaining steps
    async def task(state: ExploreState) -> dict[str, Any]:
        progress.completed, progress.total = state.completed_steps, state.total_no_of_steps
        content = state.current_instruction
        if state.completed_steps:
            content += (
                f"\nSteps 1 to {state.completed_steps} of {state.total_no_of_steps} "
                f"are completed. Continue from step {state.completed_steps + 1}."
            )
        content += (
            "\nAfter you verify each step, call mark_step_completed with its number "
            "and what you saw, before you start the next step."
        )
        logger.info("=== Round %d: %s", state.rounds + 1, content.splitlines()[0])
        # Same thread id every round of this run: the agent keeps its conversation so far
        async for step in agent.astream(
            {"messages": [{"role": "user", "content": content}]},
            config={"configurable": {"thread_id": state.agent_thread_id}},
            stream_mode="updates",
        ):
            # each step looks like {"model": {"messages": [...]}} or {"tools": {...}}
            for update in step.values():
                for message in (update or {}).get("messages", []):
                    logger.info(message.pretty_repr())
        return {"completed_steps": progress.completed, "rounds": state.rounds + 1}

    # Node 3: Screenshot of the final page, taken by the code, not the model
    async def screenshot(state: ExploreState) -> dict[str, Any]:
        result = await take_screenshot.ainvoke(
            {
                "type": "tool_call",
                "id": "final-screenshot",
                "name": take_screenshot.name,
                "args": {"fullPage": True},
            }
        )
        if not isinstance(result, ToolMessage) or result.status == "error":
            raise RuntimeError(f"Final screenshot failed: {tool_text(result)}")
        saved = save_screenshot_images(storage, result, "final")
        if not saved:
            raise RuntimeError("Final screenshot failed: the result had no image")
        logger.info("=== Screenshot saved to %s: %s", storage.screenshots_dir, ", ".join(saved))
        return {"screenshots": saved}

    graph = StateGraph(ExploreState, input_schema=ExploreInput, output_schema=ExploreOutput)
    graph.add_node("task_master", task_master)
    graph.add_node("task", task)
    graph.add_node("screenshot", screenshot)
    graph.add_edge(START, "task_master")
    graph.add_conditional_edges("task_master", after_task_master, ["task", "screenshot"])
    graph.add_edge("task", "task_master")
    graph.add_edge("screenshot", END)
    return graph.compile()


# ---- Demo: the subgraph inside a parent graph, user input given at run time ------------------
class DemoParentState(BaseModel):
    """A stand-in for the parent workflow's state: it shares the subgraph's keys."""

    user_input: str
    total_no_of_steps: int = 0
    completed_steps: int = 0
    screenshots: list[str] = []


def demo_model() -> ChatOllama:
    """The model app_exploration/explore_app.py uses."""
    return ChatOllama(
        model="gpt-oss:20b",
        temperature=0.0,
        repeat_penalty=1.15,  # discourages repeated tokens
        repeat_last_n=256,  # how far back the penalty looks
        num_ctx=20000,
    )


async def main(user_input: str) -> None:
    """Run the demo parent graph; the steps are its input, given only now."""
    storage = ExploreStorage()  # PLACEHOLDER: the parent workflow's locations
    async with explore_tools(storage) as browser_tools:
        explore = build_explore_graph(demo_model(), browser_tools, storage)
        parent = StateGraph(DemoParentState)
        parent.add_node("explore", explore)  # the compiled subgraph is the node
        parent.add_edge(START, "explore")
        parent.add_edge("explore", END)
        final = await parent.compile().ainvoke(DemoParentState(user_input=user_input))
    print(
        f"\nAll {final['total_no_of_steps']} steps completed. "
        f"Screenshot: {', '.join(final['screenshots'])}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    steps = Path(sys.argv[1]).read_text(encoding="utf-8") if sys.argv[1:] else sys.stdin.read()
    asyncio.run(main(steps))
