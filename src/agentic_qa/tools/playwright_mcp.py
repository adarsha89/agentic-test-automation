"""Playwright MCP for the agents: pinned server, least-privilege tools, origin enforced in code.

The agents explore the target app through these tools (Step 6 Automation, Step 9 Self-Healing).
The tests they write are plain Playwright Test code; no LLM runs at test time.

    uv run python -m agentic_qa.tools.playwright_mcp     # lists the tools, snapshots the app

Security layers (each one alone is not enough):
1. `--allowed-origins` + `--isolated` + `--no-webmcp` on the server. Playwright MCP's README:
   the origin flags are "not a security boundary" and don't cover redirects.
2. An allow-list of tool names: no JavaScript evaluation, no code runner, no file upload, no
   screenshots to disk, no tabs, no network inspection.
3. `OriginGuard`, an MCP tool-call interceptor: rejects calls to tools outside the allow-list
   and navigation outside the target origin, and returns the browser to the target app when
   any action (a click, a redirect) ends on another origin.
4. `SecretFiller` (Step 6, D24): the model types {{DEMO_PASSWORD}}; the browser gets the
   real value; no result ever shows it to the model.
"""

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import (
    MCPToolCallRequest,
    MCPToolCallResult,
    ToolCallInterceptor,
)
from langchain_mcp_adapters.sessions import StdioConnection
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from agentic_qa.config import PROJECT_ROOT, SANDBOX_ROOT, Settings, get_settings

PLAYWRIGHT_MCP_VERSION = "0.0.86"  # == package.json devDependencies (tests/tools checks it)
SERVER_NAME = "playwright"
SERVER_BIN = PROJECT_ROOT / "node_modules" / ".bin" / "playwright-mcp"  # `npm ci` installs it
OUTPUT_DIR = SANDBOX_ROOT / "mcp-output"  # snapshot files; git-ignored with sandbox/**

# What exploring a page needs. Everything else the server offers is not loaded.
EXPLORATION_TOOLS = frozenset(
    {
        "browser_navigate",
        "browser_navigate_back",
        "browser_snapshot",
        "browser_find",
        "browser_click",
        "browser_type",
        "browser_fill_form",
        "browser_select_option",
        "browser_press_key",
        "browser_hover",
        "browser_wait_for",
        "browser_handle_dialog",
        "browser_close",
    }
)
FILE_ARGS = frozenset({"filename"})  # arguments that make the server write a file
# Without these the agents can't work: a server upgrade that renames them must fail loudly.
REQUIRED_TOOLS = frozenset({"browser_navigate", "browser_snapshot", "browser_click"})

_PAGE_URL = re.compile(r"^- Page URL: (\S+)$", re.MULTILINE)
# The browser's own empty page (before the first navigate, after "back" past it): no content,
# no origin. Not a page outside the target app, so it must not trigger the guard.
BLANK_PAGE = "about:blank"
_DEFAULT_PORTS = {"http": 80, "https": 443}


class PlaywrightToolsError(RuntimeError):
    """The Playwright MCP server doesn't offer a tool the agents need."""


def origin_of(url: str) -> tuple[str, str, int] | None:
    """(scheme, host, port) of an absolute http(s) URL; None for anything else."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:  # e.g. a port outside 0-65535
        return None
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        return None
    return parts.scheme, parts.hostname, port or _DEFAULT_PORTS[parts.scheme]


def is_allowed_url(url: str, allowed_origin: str) -> bool:
    found = origin_of(url)
    return found is not None and found == origin_of(allowed_origin)


def page_urls(result: MCPToolCallResult) -> list[str]:
    """The "- Page URL: …" lines Playwright MCP adds to a tool result."""
    if not isinstance(result, CallToolResult):
        return []
    text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
    return _PAGE_URL.findall(text)


def _error(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], isError=True)


Handler = Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]]


class OriginGuard:
    """MCP tool-call interceptor: runs in code for every call, whatever the model asked for."""

    def __init__(self, allowed_origin: str) -> None:
        self.allowed_origin = allowed_origin.rstrip("/")

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        if request.name not in EXPLORATION_TOOLS:
            return _error(f"blocked: tool {request.name} is not allowed")
        if FILE_ARGS & request.args.keys():
            # browser_snapshot / browser_find accept `filename` and write it under the project
            # root (found in review 2026-12-08). Exploring never needs to save a file.
            return _error(f"blocked: {request.name} may not save files; omit 'filename'")
        if request.name == "browser_navigate":
            url = str(request.args.get("url", ""))
            if not is_allowed_url(url, self.allowed_origin):
                return _error(
                    f"blocked: {url!r} is outside {self.allowed_origin}. "
                    f"Use an absolute URL that starts with {self.allowed_origin}/"
                )
        result = await handler(request)
        if off := [u for u in page_urls(result) if not self._stays_inside(u)]:
            # A click or a redirect left the target app: go back before the model acts again.
            back = request.override(name="browser_navigate", args={"url": self.allowed_origin})
            await handler(back)
            return _error(
                f"blocked: the page left {self.allowed_origin} (to {off[0]}); "
                "the browser was returned to the target app"
            )
        return result

    def _stays_inside(self, page_url: str) -> bool:
        return page_url == BLANK_PAGE or is_allowed_url(page_url, self.allowed_origin)


PASSWORD_PLACEHOLDER = "{{DEMO_PASSWORD}}"  # noqa: S105 (a placeholder, not a password)
TYPING_TOOLS = frozenset({"browser_type", "browser_fill_form"})


def _replace(value: object, old: str, new: str) -> object:
    """Replace text inside nested args (browser_fill_form takes a list of field dicts)."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [_replace(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: _replace(v, old, new) for k, v in value.items()}
    return value


def _redact(result: MCPToolCallResult, secret: str) -> MCPToolCallResult:
    if not isinstance(result, CallToolResult):
        return result
    content = [
        c.model_copy(update={"text": c.text.replace(secret, PASSWORD_PLACEHOLDER)})
        if isinstance(c, TextContent)
        else c
        for c in result.content
    ]
    return result.model_copy(update={"content": content})


class SecretFiller:
    """MCP tool-call interceptor: the model types the placeholder, the browser gets the value.

    Playwright MCP's own `secrets` option only redacts responses, and its README calls it "a
    convenience and not a security feature". This one is code you own and test.
    """

    def __init__(self, secret: SecretStr) -> None:
        self._secret = secret

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        value = self._secret.get_secret_value()
        if not value:
            return await handler(request)
        if request.name in TYPING_TOOLS:
            args = _replace(request.args, PASSWORD_PLACEHOLDER, value)
            request = request.override(args=args)  # type: ignore[arg-type]
        return _redact(await handler(request), value)


def server_connection(settings: Settings) -> StdioConnection:
    """How to start the pinned server, with least privilege."""
    # APP_BROWSER_HEADED=true (debugging) shows the window; every other flag stays the same.
    display = [] if settings.browser_headed else ["--headless"]
    return {
        "transport": "stdio",
        "command": str(SERVER_BIN),
        "args": [
            *display,
            "--isolated",  # profile in memory: no cookies or logins kept between runs
            "--browser=chromium",  # the bundled browser that `npx playwright install` provides
            f"--allowed-origins={str(settings.target_base_url).rstrip('/')}",
            "--no-webmcp",  # a page must not be able to add tools to the agent
            "--image-responses=omit",  # text snapshots only, never images into the prompt
            f"--output-dir={OUTPUT_DIR}",
            "--timeout-navigation=15000",
        ],
        "cwd": str(PROJECT_ROOT),
    }


def select_tools(tools: Iterable[BaseTool]) -> list[BaseTool]:
    """Keep only the exploration tools; fail if a required one is missing."""
    by_name = {t.name: t for t in tools}
    if missing := sorted(REQUIRED_TOOLS - by_name.keys()):
        raise PlaywrightToolsError(
            f"Playwright MCP {PLAYWRIGHT_MCP_VERSION} offers no {', '.join(missing)}: "
            "did the server version change?"
        )
    return [by_name[name] for name in sorted(EXPLORATION_TOOLS & by_name.keys())]


@asynccontextmanager
async def playwright_tools(settings: Settings) -> AsyncIterator[list[BaseTool]]:
    """One server process and ONE browser for the whole block.

    client.get_tools() would open a new session (a new browser) for every tool call, so a
    click could never act on the page a navigate opened. client.session() keeps one.
    """
    client = MultiServerMCPClient({SERVER_NAME: server_connection(settings)})
    # Onion order: the first interceptor is the outermost. The guard decides first; the filler
    # sits next to the server, so the guard never sees (or logs) the real password.
    interceptors: list[ToolCallInterceptor] = [
        OriginGuard(str(settings.target_base_url)),
        SecretFiller(settings.demo_password),
    ]
    async with client.session(SERVER_NAME) as session:
        tools = await load_mcp_tools(
            session, server_name=SERVER_NAME, tool_interceptors=interceptors
        )
        yield select_tools(tools)


async def _demo(settings: Settings) -> None:
    async with playwright_tools(settings) as tools:
        print("tools:", ", ".join(t.name for t in tools))
        by_name = {t.name: t for t in tools}
        await by_name["browser_navigate"].ainvoke({"url": str(settings.target_base_url)})
        print(await by_name["browser_snapshot"].ainvoke({}))


if __name__ == "__main__":
    asyncio.run(_demo(get_settings()))
