"""Deterministic tests of the Playwright MCP wrapper: no server, no browser, no network."""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.tools.playwright_mcp import (
    EXPLORATION_TOOLS,
    PLAYWRIGHT_MCP_VERSION,
    REQUIRED_TOOLS,
    SERVER_BIN,
    KnownPagesOnly,
    OneAtATime,
    OriginGuard,
    PlaywrightToolsError,
    SecretFiller,
    WholeSnapshots,
    guards,
    is_allowed_url,
    link_urls,
    page_urls,
    path_of,
    plan_paths,
    playwright_tools,
    select_tools,
    server_connection,
    targets,
)

TARGET = "http://127.0.0.1:8000"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8000/",
        "http://127.0.0.1:8000/login?next=/cart#top",
        "HTTP://127.0.0.1:8000/inventory",  # scheme is case-insensitive
    ],
)
def test_same_origin_is_allowed(url: str) -> None:
    assert is_allowed_url(url, TARGET)


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:8000/",  # other scheme
        "http://127.0.0.1:8001/",  # other port
        "http://localhost:8000/",  # other host name, same machine
        "http://127.0.0.1/",  # default port 80
        "http://127.0.0.1:8000@evil.example/",  # userinfo trick: the host is evil.example
        "http://evil.example/?u=http://127.0.0.1:8000",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,<h1>x</h1>",
        "/login",  # relative: the model must use the full origin
        "",
        "http://127.0.0.1:99999/",  # invalid port
    ],
)
def test_other_urls_are_rejected(url: str) -> None:
    assert not is_allowed_url(url, TARGET)


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=is_error)


def _page(url: str) -> CallToolResult:
    return _result(f"### Page\n- Page URL: {url}\n- Page Title: x\n### Snapshot\n- …")


class FakeHandler:
    """The MCP server, as the interceptor sees it: records requests, replays fixed results."""

    def __init__(self, *results: MCPToolCallResult) -> None:
        self.results = iter(results)  # an unexpected extra call raises StopIteration
        self.requests: list[MCPToolCallRequest] = []

    async def __call__(self, request: MCPToolCallRequest) -> MCPToolCallResult:
        self.requests.append(request)
        return next(self.results)


def _request(name: str, args: dict[str, Any]) -> MCPToolCallRequest:
    return MCPToolCallRequest(name=name, args=args, server_name="playwright")


def _text(result: MCPToolCallResult) -> str:
    assert isinstance(result, CallToolResult)
    return " ".join(c.text for c in result.content if isinstance(c, TextContent))


async def test_navigation_inside_the_origin_passes_through() -> None:
    handler = FakeHandler(_page(f"{TARGET}/login"))
    result = await OriginGuard(TARGET)(
        _request("browser_navigate", {"url": f"{TARGET}/login"}), handler
    )
    assert result == _page(f"{TARGET}/login")
    assert [r.args for r in handler.requests] == [{"url": f"{TARGET}/login"}]


async def test_navigation_outside_the_origin_never_reaches_the_server() -> None:
    handler = FakeHandler()
    result = await OriginGuard(TARGET)(
        _request("browser_navigate", {"url": "https://evil.example/"}), handler
    )
    assert isinstance(result, CallToolResult) and result.isError
    assert "outside http://127.0.0.1:8000" in _text(result)
    assert handler.requests == []


async def test_a_tool_outside_the_allow_list_is_blocked() -> None:
    handler = FakeHandler()
    result = await OriginGuard(TARGET)(
        _request("browser_evaluate", {"function": "() => document.cookie"}), handler
    )
    assert isinstance(result, CallToolResult) and result.isError
    assert "browser_evaluate is not allowed" in _text(result)
    assert handler.requests == []


async def test_an_action_that_leaves_the_origin_is_undone() -> None:
    # e.g. a click on an external link, or a server-side redirect
    handler = FakeHandler(_page("https://evil.example/landing"), _page(f"{TARGET}/"))
    result = await OriginGuard(TARGET)(_request("browser_click", {"ref": "e7"}), handler)

    assert isinstance(result, CallToolResult) and result.isError
    assert "left http://127.0.0.1:8000 (to https://evil.example/landing)" in _text(result)
    assert [(r.name, r.args) for r in handler.requests] == [
        ("browser_click", {"ref": "e7"}),
        ("browser_navigate", {"url": TARGET}),  # back to the target app
    ]


@pytest.mark.parametrize("tool", ["browser_snapshot", "browser_navigate_back"])
async def test_the_blank_start_page_is_not_off_origin(tool: str) -> None:
    # Found in review 2026-12-08: a snapshot before the first navigate (or "back" to the
    # start page) reports about:blank. That is not another site: return it unchanged.
    handler = FakeHandler(_page("about:blank"))
    result = await OriginGuard(TARGET)(_request(tool, {}), handler)
    assert result == _page("about:blank")
    assert len(handler.requests) == 1  # no navigate-back


async def test_navigating_to_about_blank_is_still_rejected() -> None:
    # The model can't ask for about:blank (not http(s)); only the browser can show it.
    handler = FakeHandler()
    result = await OriginGuard(TARGET)(
        _request("browser_navigate", {"url": "about:blank"}), handler
    )
    assert isinstance(result, CallToolResult) and result.isError
    assert handler.requests == []


async def test_a_server_error_is_returned_unchanged() -> None:
    error = _result("Error: element not found", is_error=True)
    result = await OriginGuard(TARGET)(
        _request("browser_click", {"ref": "e99"}), FakeHandler(error)
    )
    assert result is error


def test_page_urls() -> None:
    assert page_urls(_page(f"{TARGET}/a")) == [f"{TARGET}/a"]
    assert page_urls(_result("no page section")) == []


def _tool(name: str) -> BaseTool:
    return StructuredTool.from_function(func=lambda: "", name=name, description=name)


SERVER_TOOLS = [
    *EXPLORATION_TOOLS,
    "browser_evaluate",
    "browser_run_code_unsafe",
    "browser_file_upload",
    "browser_take_screenshot",
    "browser_tabs",
    "browser_network_requests",
]


def test_only_exploration_tools_are_kept() -> None:
    kept = [t.name for t in select_tools([_tool(n) for n in SERVER_TOOLS])]
    assert kept == sorted(EXPLORATION_TOOLS)
    assert not {"browser_evaluate", "browser_run_code_unsafe"} & set(kept)


@pytest.mark.parametrize("missing", sorted(REQUIRED_TOOLS))
def test_a_missing_required_tool_fails_loudly(missing: str) -> None:
    with pytest.raises(PlaywrightToolsError, match=missing):
        select_tools([_tool(n) for n in SERVER_TOOLS if n != missing])


def test_server_is_started_with_least_privilege() -> None:
    settings = Settings(target_base_url="http://127.0.0.1:8123")
    conn = server_connection(settings)
    assert conn["transport"] == "stdio"
    assert conn["command"] == str(SERVER_BIN)  # the pinned local install, never npx @latest
    args = conn["args"]
    for flag in ("--headless", "--isolated", "--no-webmcp", "--image-responses=omit"):
        assert flag in args
    assert "--allowed-origins=http://127.0.0.1:8123" in args
    assert f"--output-dir={settings.mcp_output_dir}" in args
    caps = [a for a in args if a.startswith("--caps")]
    assert caps == ["--caps=testing"]  # browser_verify_*, generate_locator; no vision/pdf/devtools
    assert "--allow-unrestricted-file-access" not in args


def test_pinned_version_matches_package_json_and_lock() -> None:
    package = json.loads((PROJECT_ROOT / "package.json").read_text())
    assert package["devDependencies"]["@playwright/mcp"] == PLAYWRIGHT_MCP_VERSION  # exact pin
    lock = json.loads((PROJECT_ROOT / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/@playwright/mcp"]["version"] == PLAYWRIGHT_MCP_VERSION


# ---- SecretFiller (Step 6, D24) --------------------------------------------------------

PLACEHOLDER = "{{secret:standard}}"
SECRET = SecretStr("s3cret-demo")


async def test_the_placeholder_is_filled_in_typing_tools_only() -> None:
    handler = FakeHandler(_result("typed"), _result("clicked"))
    filler = SecretFiller({PLACEHOLDER: SECRET})
    await filler(_request("browser_type", {"target": "e9", "text": PLACEHOLDER}), handler)
    await filler(_request("browser_click", {"element": PLACEHOLDER}), handler)
    assert handler.requests[0].args == {"target": "e9", "text": "s3cret-demo"}
    assert handler.requests[1].args == {"element": PLACEHOLDER}  # not a typing tool


async def test_fill_form_fields_are_filled_inside_the_list() -> None:
    fields = [
        {"name": "Username", "target": "e8", "type": "textbox", "value": "standard_user"},
        {"name": "Password", "target": "e9", "type": "textbox", "value": PLACEHOLDER},
    ]
    handler = FakeHandler(_result("filled"))
    await SecretFiller({PLACEHOLDER: SECRET})(
        _request("browser_fill_form", {"fields": fields}), handler
    )
    sent = handler.requests[0].args["fields"]
    assert [f["value"] for f in sent] == ["standard_user", "s3cret-demo"]
    assert fields[1]["value"] == PLACEHOLDER  # the model's args are not mutated


async def test_the_secret_is_redacted_from_results() -> None:
    leaked = _result("- textbox \"Password\": s3cret-demo\nawait fill('s3cret-demo')")
    result = await SecretFiller({PLACEHOLDER: SECRET})(
        _request("browser_snapshot", {}), FakeHandler(leaked)
    )
    assert "s3cret-demo" not in _text(result)
    assert _text(result).count(PLACEHOLDER) == 2


async def test_an_empty_secret_changes_nothing() -> None:
    handler = FakeHandler(_result("ok"))
    request = _request("browser_type", {"target": "e9", "text": PLACEHOLDER})
    result = await SecretFiller({PLACEHOLDER: SecretStr("")})(request, handler)
    assert handler.requests == [request] and _text(result) == "ok"


@pytest.mark.parametrize("tool", ["browser_snapshot", "browser_find"])
async def test_saving_files_is_blocked(tool: str) -> None:
    handler = FakeHandler()
    result = await OriginGuard(TARGET)(
        _request(tool, {"text": "Login", "filename": "../../pyproject.toml"}), handler
    )
    assert isinstance(result, CallToolResult) and result.isError
    assert "may not save files" in _text(result)
    assert handler.requests == []


def test_headless_by_default_headed_only_on_request() -> None:
    base = server_connection(Settings(target_base_url="http://127.0.0.1:8123"))["args"]
    headed = server_connection(
        Settings(target_base_url="http://127.0.0.1:8123", browser_headed=True)
    )["args"]
    assert "--headless" in base
    assert "--headless" not in headed
    assert [a for a in base if a != "--headless"] == headed  # nothing else loosens


async def test_concurrent_calls_reach_the_server_one_at_a_time() -> None:
    running = 0
    most = 0

    async def handler(request: MCPToolCallRequest) -> MCPToolCallResult:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0)  # let the other calls in, if nothing stops them
        running -= 1
        return CallToolResult(content=[TextContent(type="text", text=request.name)])

    serial = OneAtATime()
    results = await asyncio.gather(
        *(serial(_request("browser_snapshot", {}), handler) for _ in range(3))
    )

    assert most == 1
    assert len(results) == 3


async def test_one_at_a_time_returns_the_server_result_unchanged() -> None:
    expected = CallToolResult(content=[TextContent(type="text", text="ok")])

    async def handler(request: MCPToolCallRequest) -> MCPToolCallResult:
        return expected

    assert await OneAtATime()(_request("browser_click", {"ref": "e1"}), handler) is expected


# ---- targets must be snapshot refs (qwen2.5 guessed "standard_user_login", 2026-12-09) -----


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("browser_click", {"target": "e12", "element": "Login button"}),
        ("browser_type", {"target": "f3e9", "text": "standard_user"}),  # ref inside a frame
        ("browser_fill_form", {"fields": [{"target": "e9", "value": "x"}, {"target": "e11"}]}),
        ("browser_navigate", {"url": f"{TARGET}/login"}),  # no target at all
    ],
)
async def test_refs_as_targets_pass_through(tool: str, args: dict[str, Any]) -> None:
    handler = FakeHandler(_page(f"{TARGET}/login"))
    result = await OriginGuard(TARGET)(_request(tool, args), handler)
    assert isinstance(result, CallToolResult) and not result.isError
    assert len(handler.requests) == 1


@pytest.mark.parametrize(
    ("tool", "args", "shown"),
    [
        ("browser_click", {"target": "standard_user_login"}, "'standard_user_login'"),
        ("browser_type", {"target": "#username", "text": "x"}, "'#username'"),  # CSS selector
        ("browser_hover", {"target": "e12 >> nth=0"}, "'e12 >> nth=0'"),
        ("browser_snapshot", {"target": 12}, "12"),
        ("browser_fill_form", {"fields": [{"target": "e9"}, {"target": "Username"}]}, "'Username'"),
    ],
)
async def test_a_target_that_is_not_a_ref_never_reaches_the_server(
    tool: str, args: dict[str, Any], shown: str
) -> None:
    handler = FakeHandler()
    result = await OriginGuard(TARGET)(_request(tool, args), handler)
    assert isinstance(result, CallToolResult) and result.isError
    assert f"target {shown} is not a ref" in _text(result)
    assert 'target "e12"' in _text(result)  # says what a good one looks like
    assert handler.requests == []


def test_targets_finds_top_level_and_form_field_targets() -> None:
    assert targets({"target": "e1"}) == ["e1"]
    assert targets({"fields": [{"target": "e2"}, {"name": "x"}, "junk"]}) == ["e2"]
    assert targets({"url": "x"}) == []


# ---- KnownPagesOnly: navigate only to pages the run knows ---------------------------------

PRODUCTS = _result(
    "### Page\n- Page URL: http://127.0.0.1:8000/inventory\n### Snapshot\n```yaml\n"
    '      - link "Cart" [ref=f1e7] [cursor=pointer]:\n        - /url: /cart\n'
    '      - link "Help" [ref=f1e9]:\n        - /url: https://help.example/faq\n'
    '      - link "Next" [ref=f1e10]:\n        - /url: page/2\n```'
)


def _navigate(path: str) -> MCPToolCallRequest:
    return _request("browser_navigate", {"url": f"{TARGET}{path}"})


async def test_a_guessed_url_never_reaches_the_server() -> None:
    # 2026-12-10: qwen2.5 navigated to /cart/checkout (a 404) instead of clicking "Checkout"
    guard, handler = KnownPagesOnly(f"{TARGET}/"), FakeHandler()
    result = await guard(_navigate("/cart/checkout"), handler)
    assert isinstance(result, CallToolResult) and result.isError
    text = _text(result)
    assert "blocked: /cart/checkout is not a page you have seen" in text
    assert "click its link or button" in text and "open directly: /" in text
    assert handler.requests == []


async def test_the_start_url_and_plan_paths_are_known_from_the_start() -> None:
    plan = "SC-1: anonymous visitor opens /orders and sees the login page"
    guard = KnownPagesOnly(f"{TARGET}/", plan)
    handler = FakeHandler(_page(f"{TARGET}/login"), _page(f"{TARGET}/login"))
    for path in ("/", "/orders/"):  # a trailing slash is the same page
        result = await guard(_navigate(path), handler)
        assert not (isinstance(result, CallToolResult) and result.isError)
    assert len(handler.requests) == 2


async def test_pages_and_links_seen_become_known() -> None:
    guard = KnownPagesOnly(f"{TARGET}/")
    await guard(_request("browser_snapshot", {}), FakeHandler(PRODUCTS))
    assert {"/inventory", "/cart", "/page/2"} <= guard.known  # page URL, links (relative ok)
    assert "/faq" not in guard.known  # a link to another site never becomes known
    handler = FakeHandler(_page(f"{TARGET}/cart"))
    await guard(_navigate("/cart?x=1"), handler)
    assert len(handler.requests) == 1


async def test_other_tools_pass_through_unchanged() -> None:
    handler = FakeHandler(_page(f"{TARGET}/inventory"))
    result = await KnownPagesOnly(f"{TARGET}/")(
        _request("browser_click", {"target": "e12"}), handler
    )
    assert result == _page(f"{TARGET}/inventory")


def test_link_urls_and_paths() -> None:
    assert link_urls(PRODUCTS) == ["/cart", "https://help.example/faq", "page/2"]
    assert path_of("http://h:1/cart/?a=1#b") == "/cart"
    assert path_of("http://h:1") == "/"


def test_plan_paths_finds_paths_and_same_origin_urls_only() -> None:
    text = (
        "open /orders; then and/or check http://127.0.0.1:8000/cart/ and "
        "https://evil.example/x, ratio 1/2, (/checkout)"
    )
    assert plan_paths(text, TARGET) == {"/orders", "/cart", "/checkout"}


@pytest.mark.parametrize(("ollama", "first"), [(True, "OneAtATime"), (False, "WholeSnapshots")])
async def test_one_at_a_time_is_added_for_ollama_only(
    monkeypatch: pytest.MonkeyPatch, ollama: bool, first: str
) -> None:
    # ollama-fixes 1.16: a hosted model's browser calls are not queued; the guards stay
    seen: list[str] = []

    class _Client:
        def __init__(self, *_: object) -> None: ...

        @contextlib.asynccontextmanager
        async def session(self, _name: str) -> AsyncIterator[object]:
            yield object()

    async def load(_session: object, **kwargs: Any) -> list[BaseTool]:
        seen.extend(type(i).__name__ for i in kwargs["tool_interceptors"])
        return []

    monkeypatch.setattr("agentic_qa.tools.playwright_mcp.MultiServerMCPClient", _Client)
    monkeypatch.setattr("agentic_qa.tools.playwright_mcp.load_mcp_tools", load)
    monkeypatch.setattr("agentic_qa.tools.playwright_mcp.select_tools", lambda tools: tools)
    async with playwright_tools(Settings(), ollama=ollama):
        pass
    assert seen[0] == first
    assert seen[-3:] == ["OriginGuard", "KnownPagesOnly", "SecretFiller"]


async def test_the_password_is_hidden_in_playwrights_code_too() -> None:
    # "### Ran Playwright code" has it as a JS string, with quotes and backslashes escaped
    handler = FakeHandler(_result("fill('a\\'b\\\\c'); value: a'b\\c"))
    result = await SecretFiller({PLACEHOLDER: SecretStr("a'b\\c")})(
        _request("browser_type", {}), handler
    )
    assert isinstance(result, CallToolResult) and isinstance(result.content[0], TextContent)
    expected = f"fill('{PLACEHOLDER}'); value: {PLACEHOLDER}"
    assert result.content[0].text == expected


@pytest.mark.parametrize(
    ("args", "sent"),
    [
        ({"target": "body", "boxes": False, "depth": 3, "filename": ""}, {"boxes": False}),
        ({"filename": "../../pyproject.toml"}, {}),  # never saved, whatever the name
        ({"target": "f3e12", "depth": 5}, {"target": "f3e12"}),
        ({"target": None}, {}),
        ({}, {}),
    ],
)
async def test_a_snapshot_is_of_the_whole_page_or_of_a_ref(
    args: dict[str, Any], sent: dict[str, Any]
) -> None:
    handler = AsyncMock(return_value=_page(f"{TARGET}/cart"))
    await WholeSnapshots()(_request("browser_snapshot", args), handler)
    assert handler.await_args is not None and handler.await_args.args[0].args == sent


async def test_other_tools_keep_their_arguments_for_the_guard_to_refuse() -> None:
    args = {"target": "body", "filename": "x"}
    handler = AsyncMock(return_value=_result("ok"))
    await WholeSnapshots()(_request("browser_click", args), handler)
    assert handler.await_args is not None and handler.await_args.args[0].args == args


def test_snapshots_are_made_whole_before_the_guard_sees_them(sandbox_settings: Settings) -> None:
    first, second, *_ = guards(sandbox_settings, "")
    assert isinstance(first, WholeSnapshots) and isinstance(second, OriginGuard)
