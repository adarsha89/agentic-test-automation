"""Code-only MCP calls (Step 11, D61-D63): no model ever holds these tools.

`open_tools(params, allowed, required)` starts ONE server process over stdio, checks what it
offers, and yields a `ToolCaller` that refuses every tool name outside `allowed` BEFORE
anything is sent. The server's own restriction (READ_ONLY_MODE, --repository, a server with
no write tool) is the second layer; this allow-list is the one you own and test.

mcp-atlassian keeps its write tools LISTED in read-only mode (calling them fails), so tools the
server offers beyond `allowed` are recorded, not fatal. A missing `required` tool is fatal: a
server upgrade that renames one must stop the run, not skip the step.
"""

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Protocol

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

MAX_RESULT_CHARS = 20_000


class ToolBoundaryError(RuntimeError):
    """A tool outside the allow-list was asked for, or a required one is missing."""


class ToolCallError(RuntimeError):
    """The server answered a call with an error."""


class ToolCaller(Protocol):
    allowed: frozenset[str]

    async def call(self, name: str, args: Mapping[str, Any]) -> str: ...


def check_offered(offered: set[str], required: frozenset[str]) -> None:
    if missing := sorted(required - offered):
        raise ToolBoundaryError(f"the server offers no {', '.join(missing)}: version changed?")


@dataclass
class SessionCaller:
    session: ClientSession
    allowed: frozenset[str]
    timeout_s: float
    extra_offered: frozenset[str] = frozenset()
    calls: list[str] = field(default_factory=list)  # names only: never the arguments

    async def call(self, name: str, args: Mapping[str, Any]) -> str:
        if name not in self.allowed:  # refused here: the server never sees the request
            raise ToolBoundaryError(f"tool {name} is not allowed for this server")
        self.calls.append(name)
        result = await self.session.call_tool(
            name, dict(args), read_timeout_seconds=timedelta(seconds=self.timeout_s)
        )
        text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
        if result.isError:
            raise ToolCallError(f"{name}: {text[:500]}")
        return text[:MAX_RESULT_CHARS]


@asynccontextmanager
async def open_tools(
    params: StdioServerParameters,
    *,
    allowed: frozenset[str],
    required: frozenset[str],
    timeout_s: float = 60.0,
) -> AsyncIterator[SessionCaller]:
    if not required <= allowed:  # a config bug, not a server problem
        raise ToolBoundaryError(f"required tools not allowed: {sorted(required - allowed)}")
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write, read_timeout_seconds=timedelta(seconds=timeout_s)) as session,
    ):
        await session.initialize()
        offered = {t.name for t in (await session.list_tools()).tools}
        check_offered(offered, required)
        yield SessionCaller(session, allowed, timeout_s, frozenset(offered - allowed))


def loads(text: str) -> Any:
    """A tool's JSON answer; {} when it isn't JSON (servers sometimes answer in prose)."""
    try:
        return json.loads(text)
    except ValueError:
        return {}
