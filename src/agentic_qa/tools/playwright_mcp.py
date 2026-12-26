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
5. `KnownPagesOnly`: browser_navigate only to a page the run knows (the start URL, a path the
   test plan names, a page or link seen in a result). Not security: it stops a model from
   guessing URLs (qwen2.5 tried /cart/checkout, a 404, on 2026-12-10) and points it at the link.
"""

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urljoin, urlsplit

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

from agentic_qa.config import get_settings
from agentic_qa.engine.config import DEMO_PLACEHOLDER, PROJECT_ROOT, EngineConfig

PLAYWRIGHT_MCP_VERSION = "0.0.86"  # == package.json devDependencies (tests/tools checks it)
SERVER_NAME = "playwright"
SERVER_BIN = PROJECT_ROOT / "node_modules" / ".bin" / "playwright-mcp"  # `npm ci` installs it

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
        # --caps=testing (D101), all five: they read the page and change nothing
        "browser_generate_locator",
        "browser_verify_element_visible",
        "browser_verify_list_visible",
        "browser_verify_text_visible",
        "browser_verify_value",  # the only way to see a dropdown option's value
        # Some more useful tools
        "browser_console_messages",
        "browser_network_requests",
        "browser_network_request",
    }
)
FILE_ARGS = frozenset({"filename"})  # arguments that make the server write a file
# Without these the agents can't work: a server upgrade that renames them must fail loudly.
REQUIRED_TOOLS = frozenset({"browser_navigate", "browser_snapshot", "browser_click"})

# A snapshot ref: e12, or f3e12 inside a frame. The server also takes CSS selectors as
# `target`; the agent never needs them, and a guessed one (qwen2.5 sent "standard_user_login",
# 2026-12-09) only fails later with a vaguer error.
_REF = re.compile(r"(f[0-9]+)?e[0-9]+")

_PAGE_URL = re.compile(r"^- Page URL: (\S+)$", re.MULTILINE)
# A link's address in a snapshot: `- link "Cart" [ref=f1e7]:` then `  - /url: /cart`.
_LINK_URL = re.compile(r"^\s*- /url: (\S+)\s*$", re.MULTILINE)
# A path written in plan text ("opens /orders"); not part of a word or a longer path (and/or).
_PLAN_PATH = re.compile(r"(?<![\w/.:])(/[A-Za-z0-9._~%-]+(?:/[A-Za-z0-9._~%-]+)*/?)")
_ABSOLUTE_URL = re.compile(r"https?://[^\s\"'<>)]+")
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


def _result_text(result: MCPToolCallResult) -> str:
    if not isinstance(result, CallToolResult):
        return ""
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent))


def page_urls(result: MCPToolCallResult) -> list[str]:
    """The "- Page URL: …" lines Playwright MCP adds to a tool result."""
    return _PAGE_URL.findall(_result_text(result))


def link_urls(result: MCPToolCallResult) -> list[str]:
    """The links' "- /url: …" lines of a snapshot, as written (relative or absolute)."""
    return _LINK_URL.findall(_result_text(result))


def path_of(url: str) -> str:
    """'/cart/' and 'http://host/cart?x=1#y' -> '/cart'; '' for an empty path -> '/'."""
    path = urlsplit(url.strip()).path or "/"
    return path.rstrip("/") or "/"


def plan_paths(text: str, origin: str) -> set[str]:
    """Paths the test plan names: '/orders', or absolute URLs on the target's origin."""
    found = {path_of(p) for p in _PLAN_PATH.findall(text)}
    found |= {path_of(u) for u in _ABSOLUTE_URL.findall(text) if is_allowed_url(u, origin)}
    return found


def targets(args: Mapping[str, Any]) -> list[object]:
    """Every `target` of a tool call: top level (click, type, hover, select_option, snapshot)
    and inside browser_fill_form's fields."""
    found: list[object] = [args["target"]] if "target" in args else []
    fields = args.get("fields")
    if isinstance(fields, list):
        found += [f["target"] for f in fields if isinstance(f, dict) and "target" in f]
    return found


def _error(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], isError=True)


Handler = Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]]


class WholeSnapshots:
    """MCP tool-call interceptor: browser_snapshot shows the whole page, or the element of a ref.

    gpt-oss fills in every optional argument: filename "" and target "body" were blocked (4 of 5
    snapshots of a run), depth 3 hid the buttons of a table (SHOP-15, 2026-12-24). They are taken
    out, not refused: nothing is saved, and the model sees the page the first time. Runs before
    OriginGuard, which still refuses a file name of any other tool and every other target.
    """

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        if request.name == "browser_snapshot":
            args = {k: v for k, v in request.args.items() if k not in {*FILE_ARGS, "depth"}}
            target = args.get("target")
            if not (isinstance(target, str) and _REF.fullmatch(target)):
                args.pop("target", None)
            if args != request.args:
                request = request.override(args=args)
        return await handler(request)


class OriginGuard:
    """MCP tool-call interceptor: runs in code for every call, whatever the model asked for."""

    def __init__(self, allowed_origin: str, also: Sequence[str] = ()) -> None:
        """also: other origins the app itself uses (its login domain); external apps only."""
        self.allowed_origin = allowed_origin.rstrip("/")
        self.also = tuple(also)

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        if request.name not in EXPLORATION_TOOLS:
            return _error(f"blocked: tool {request.name} is not allowed")
        if FILE_ARGS & request.args.keys():
            # browser_snapshot / browser_find accept `filename` and write it under the project
            # root (found in review 2026-12-08). Exploring never needs to save a file.
            return _error(f"blocked: {request.name} may not save files; omit 'filename'")
        if bad := [
            t for t in targets(request.args) if not (isinstance(t, str) and _REF.fullmatch(t))
        ]:
            return _error(
                f"blocked: target {bad[0]!r} is not a ref. Use a ref from the latest "
                'browser_snapshot, for example target "e12"; call browser_snapshot first '
                "if you have not seen the page."
            )
        if request.name == "browser_navigate":
            url = str(request.args.get("url", ""))
            if not self._allowed(url):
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

    def _allowed(self, url: str) -> bool:
        return any(is_allowed_url(url, o) for o in (self.allowed_origin, *self.also))

    def _stays_inside(self, page_url: str) -> bool:
        return page_url == BLANK_PAGE or self._allowed(page_url)


class KnownPagesOnly:
    """MCP tool-call interceptor: browser_navigate only to a page this run knows.

    Known from the start: the start URL and the paths the test plan names (a scenario may
    need to open /orders without a link, e.g. as an anonymous visitor). Learned from every
    result: the page URLs and the snapshot's link URLs. Anything else is a guess: blocked,
    with the known pages listed, so the model clicks the link instead. Runs after OriginGuard
    (which already refused other origins); one instance per browser session.
    """

    def __init__(self, start_url: str, plan_text: str = "") -> None:
        self.start_url = start_url
        self.known = {path_of(start_url), *plan_paths(plan_text, start_url)}

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        if request.name == "browser_navigate":
            path = path_of(str(request.args.get("url", "")))
            if path not in self.known:
                return _error(
                    f"blocked: {path} is not a page you have seen. Do not guess URLs: to reach "
                    "another page, click its link or button in the latest browser_snapshot "
                    "(a link shows its address as '- /url: ...'). Pages you may open directly: "
                    f"{', '.join(sorted(self.known))}"
                )
        result = await handler(request)
        for page in page_urls(result):
            if page != BLANK_PAGE:
                self.known.add(path_of(page))
        base = (page_urls(result) or [self.start_url])[-1]
        for link in link_urls(result):
            url = urljoin(base, link)
            if is_allowed_url(url, self.start_url):  # links to other sites stay unknown
                self.known.add(path_of(url))
        return result


class OneAtATime:
    """MCP tool-call interceptor: run the browser tools one call at a time. Ollama only
    (ollama-fixes 1.16): added by playwright_tools(..., ollama=True).

    A model may put several tool calls in one message (Qwen via Ollama does), and the agent
    runs them concurrently. Playwright MCP's ensureTab() is not safe for that: each call that
    finds no current tab opens a new one (@playwright/mcp 0.0.86, reproduced 2026-12-09:
    3 concurrent snapshots -> 3 tabs). Extra tabs also move the "current" tab, so a snapshot
    and the next click can act on different pages. One lock, outermost, fixes it for every model.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        async with self._lock:
            return await handler(request)


PASSWORD_PLACEHOLDER = DEMO_PLACEHOLDER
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


def _redact(result: MCPToolCallResult, secret: str, placeholder: str) -> MCPToolCallResult:
    if not isinstance(result, CallToolResult):
        return result
    # "### Ran Playwright code" has it as a JS string: 'it\\'s' for it's
    escaped = secret.replace("\\", "\\\\").replace("'", "\\'")

    def hide(text: str) -> str:
        return text.replace(escaped, placeholder).replace(secret, placeholder)

    content = [
        c.model_copy(update={"text": hide(c.text)}) if isinstance(c, TextContent) else c
        for c in result.content
    ]
    return result.model_copy(update={"content": content})


class SecretFiller:
    """MCP tool-call interceptor: the model types the placeholder, the browser gets the value.

    Playwright MCP's own `secrets` option only redacts responses, and its README calls it "a
    convenience and not a security feature". This one is code you own and test.
    """

    def __init__(self, secrets: SecretStr | Mapping[str, SecretStr]) -> None:
        """One password (typed as {{DEMO_PASSWORD}}), or one per placeholder."""
        if isinstance(secrets, SecretStr):
            secrets = {PASSWORD_PLACEHOLDER: secrets}
        self._secrets = dict(secrets)

    async def __call__(self, request: MCPToolCallRequest, handler: Handler) -> MCPToolCallResult:
        values = {p: v for p, s in self._secrets.items() if (v := s.get_secret_value())}
        if request.name in TYPING_TOOLS:
            args: object = request.args
            for placeholder, value in values.items():
                args = _replace(args, placeholder, value)
            request = request.override(args=args)  # type: ignore[arg-type]
        result = await handler(request)
        # longest first: one password may be part of another
        for placeholder, value in sorted(values.items(), key=lambda i: -len(i[1])):
            result = _redact(result, value, placeholder)
        return result


def server_connection(settings: EngineConfig) -> StdioConnection:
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
            f"--allowed-origins={';'.join(settings.target_origins)}",
            *([f"--proxy-server={settings.browser_proxy}"] if settings.browser_proxy else []),
            "--no-webmcp",  # a page must not be able to add tools to the agent
            "--caps=testing",  # browser_verify_* and browser_generate_locator; no devtools
            "--image-responses=omit",  # text snapshots only, never images into the prompt
            f"--output-dir={settings.mcp_output_dir}",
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


def guards(settings: EngineConfig, plan_text: str) -> list[ToolCallInterceptor]:
    """The checks every browser call passes, wherever the browser runs."""
    start = settings.target_origin
    known = KnownPagesOnly(start, plan_text)
    known.known.add(path_of(settings.target_start_url))
    return [
        WholeSnapshots(),
        OriginGuard(start, settings.target_origins[1:]),
        known,
        SecretFiller(settings.typed_secrets()),
    ]


@asynccontextmanager
async def playwright_tools(
    settings: EngineConfig, plan_text: str = "", *, ollama: bool = False
) -> AsyncIterator[list[BaseTool]]:
    """One server process and ONE browser for the whole block. `plan_text`: the test plan the
    exploration is for; the paths it names may be opened directly (KnownPagesOnly).
    ollama=True: the exploring model is Ollama, so OneAtATime is added (ollama-fixes 1.16);
    never for a hosted model.

    client.get_tools() would open a new session (a new browser) for every tool call, so a
    click could never act on the page a navigate opened. client.session() keeps one.
    """
    client = MultiServerMCPClient({SERVER_NAME: server_connection(settings)})
    # Onion order: the first interceptor is the outermost. OneAtATime (Ollama only) queues
    # concurrent calls before anything else runs; the guards decide next (origin first, then
    # known pages); the filler sits next to the server, so no guard ever sees the password.
    interceptors: list[ToolCallInterceptor] = [
        *([OneAtATime()] if ollama else []),
        *guards(settings, plan_text),
    ]
    async with client.session(SERVER_NAME) as session:
        tools = await load_mcp_tools(
            session, server_name=SERVER_NAME, tool_interceptors=interceptors
        )
        yield select_tools(tools)


async def _demo(settings: EngineConfig) -> None:
    async with playwright_tools(settings) as tools:
        print("tools:", ", ".join(t.name for t in tools))
        by_name = {t.name: t for t in tools}
        await by_name["browser_navigate"].ainvoke({"url": str(settings.target_base_url)})
        print(await by_name["browser_snapshot"].ainvoke({}))


if __name__ == "__main__":
    asyncio.run(_demo(get_settings()))
