"""Our guarded browser tools as a stdio MCP server, for the `claude` CLI (D97).

With USE_CLAUDE_CLI_MODEL=true the explore step's loop runs inside `claude -p`, so our code
can't sit between the model and the browser as it does in agents/automation.explore(). This
server puts it back there: the CLI may call these tools and nothing else.

    claude -p ──▶ this server ──▶ interceptors ──▶ Playwright MCP ──▶ browser

- The tools are playwright_tools(): the same allow-list, OriginGuard, KnownPagesOnly and
  SecretFiller as with the API model.
- The limits a client can't be trusted with are enforced here: the browser call budget
  (APP_MAX_EXPLORE_CALLS) and one call at a time.

Started by the CLI (agents/explore_cli.py writes the job file and the MCP config):

    python -m agentic_qa.tools.explore_server <job.json>

The password is not in the job file: it comes in the environment (PASSWORD_ENV).
"""

import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, HttpUrl, SecretStr

from agentic_qa.engine.config import EngineConfig, TargetKind, TargetUser
from agentic_qa.tools.playwright_mcp import playwright_tools

SERVER_NAME = "explore"  # the CLI calls the tools mcp__explore__<name>
PASSWORD_ENV = "APP_DEMO_PASSWORD"  # noqa: S105 (a variable name, not a password)
# Claude Code saves a longer tool result to a file and shows the model a preview; it can't
# read files here, and our record of the page would be the preview (500,000 is its maximum).
MAX_RESULT_CHARS = 500_000
BUDGET_USED = (
    "blocked: all {limit} browser tool calls of this run are used. Call no more tools: "
    "answer with one short line."
)


class ExploreJob(BaseModel):
    """What the server needs from the run. No secret: it is a file."""

    plan_text: str  # KnownPagesOnly: the paths it names may be opened directly
    target_base_url: HttpUrl
    target_kind: TargetKind = "shopflow"
    target_start_path: str = "/login"
    target_allowed_origins: tuple[str, ...] = ()
    usernames: dict[str, str] = {}  # external: user name -> login name; no password
    browser_headed: bool
    max_calls: int

    def settings(self, password: str) -> EngineConfig:
        """Not a validated EngineConfig: that needs every setting of the app. These values
        were validated by the process that wrote the job. `password`: the demo password, or
        for your own app a JSON object, user name -> password."""
        external = self.target_kind == "external"
        passwords: dict[str, str] = json.loads(password or "{}") if external else {}
        return EngineConfig.model_construct(
            llm_provider="ollama",  # no model is called here
            chat_model="unused",
            target_base_url=self.target_base_url,
            target_kind=self.target_kind,
            target_start_path=self.target_start_path,
            target_allowed_origins=self.target_allowed_origins,
            target_users=tuple(
                TargetUser(name=n, username=u, password=SecretStr(passwords.get(n, "")))
                for n, u in self.usernames.items()
            ),
            browser_headed=self.browser_headed,
            demo_password=SecretStr("" if external else password),
        )


def _blocks(content: Any) -> list[TextContent]:
    """A ToolMessage's content -> MCP text blocks (the browser tools return only text)."""
    parts = [content] if isinstance(content, str) else content
    texts = [p if isinstance(p, str) else str(p.get("text", "")) for p in parts]
    return [TextContent(type="text", text=t) for t in texts]


def _input_schema(tool: BaseTool) -> dict[str, Any]:
    schema = tool.args_schema
    if isinstance(schema, dict):  # MCP tools: the server's own JSON schema
        return schema
    return tool.get_input_jsonschema()


def build_server(tools: Sequence[BaseTool], max_calls: int) -> Server[Any, Any]:
    by_name = {t.name: t for t in tools}
    server: Server[Any, Any] = Server(SERVER_NAME)
    one_at_a_time = asyncio.Lock()  # a turn with several calls: run them in order
    used = 0

    @server.list_tools()  # type: ignore[no-untyped-call, untyped-decorator]
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name=t.name,
                description=t.description,
                inputSchema=_input_schema(t),
                _meta={"anthropic/maxResultSizeChars": MAX_RESULT_CHARS},
            )
            for t in tools
        ]

    @server.call_tool()  # type: ignore[untyped-decorator]
    async def call_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
        nonlocal used
        async with one_at_a_time:
            if name not in by_name:
                text, failed = f"blocked: tool {name} is not allowed", True
                return CallToolResult(content=_blocks(text), isError=failed)
            if used >= max_calls:
                return CallToolResult(
                    content=_blocks(BUDGET_USED.format(limit=max_calls)), isError=True
                )
            used += 1  # blocked and failed calls count too, as in explore()
            message: ToolMessage = await by_name[name].ainvoke(
                {"type": "tool_call", "id": f"call-{used}", "name": name, "args": arguments}
            )
            return CallToolResult(
                content=_blocks(message.content), isError=message.status == "error"
            )

    return server


async def serve(job: ExploreJob, password: str) -> None:
    async with playwright_tools(job.settings(password), job.plan_text) as tools:
        server = build_server(tools, job.max_calls)
        async with stdio_server() as (read, write):  # ends when the CLI closes our stdin
            await server.run(read, write, server.create_initialization_options())


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise SystemExit("usage: python -m agentic_qa.tools.explore_server <job.json>")
    job = ExploreJob.model_validate_json(Path(argv[0]).read_text())
    asyncio.run(serve(job, os.environ.get(PASSWORD_ENV, "")))


if __name__ == "__main__":
    main(sys.argv[1:])
