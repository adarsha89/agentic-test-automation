"""Deterministic tests of the Playwright MCP wrapper: no server, no browser, no network."""

import json
from typing import Any

import pytest
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.tools.playwright_mcp import (
    EXPLORATION_TOOLS,
    OUTPUT_DIR,
    PASSWORD_PLACEHOLDER,
    PLAYWRIGHT_MCP_VERSION,
    REQUIRED_TOOLS,
    SERVER_BIN,
    OriginGuard,
    PlaywrightToolsError,
    SecretFiller,
    is_allowed_url,
    page_urls,
    select_tools,
    server_connection,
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
    conn = server_connection(Settings(target_base_url="http://127.0.0.1:8123"))
    assert conn["transport"] == "stdio"
    assert conn["command"] == str(SERVER_BIN)  # the pinned local install, never npx @latest
    args = conn["args"]
    for flag in ("--headless", "--isolated", "--no-webmcp", "--image-responses=omit"):
        assert flag in args
    assert "--allowed-origins=http://127.0.0.1:8123" in args
    assert f"--output-dir={OUTPUT_DIR}" in args
    assert not [a for a in args if a.startswith("--caps")]  # no vision/pdf/devtools
    assert "--allow-unrestricted-file-access" not in args


def test_pinned_version_matches_package_json_and_lock() -> None:
    package = json.loads((PROJECT_ROOT / "package.json").read_text())
    assert package["devDependencies"]["@playwright/mcp"] == PLAYWRIGHT_MCP_VERSION  # exact pin
    lock = json.loads((PROJECT_ROOT / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/@playwright/mcp"]["version"] == PLAYWRIGHT_MCP_VERSION


# ---- SecretFiller (Step 6, D24) --------------------------------------------------------

SECRET = SecretStr("s3cret-demo")


async def test_the_placeholder_is_filled_in_typing_tools_only() -> None:
    handler = FakeHandler(_result("typed"), _result("clicked"))
    filler = SecretFiller(SECRET)
    await filler(_request("browser_type", {"target": "e9", "text": PASSWORD_PLACEHOLDER}), handler)
    await filler(_request("browser_click", {"element": PASSWORD_PLACEHOLDER}), handler)
    assert handler.requests[0].args == {"target": "e9", "text": "s3cret-demo"}
    assert handler.requests[1].args == {"element": PASSWORD_PLACEHOLDER}  # not a typing tool


async def test_fill_form_fields_are_filled_inside_the_list() -> None:
    fields = [
        {"name": "Username", "target": "e8", "type": "textbox", "value": "standard_user"},
        {"name": "Password", "target": "e9", "type": "textbox", "value": PASSWORD_PLACEHOLDER},
    ]
    handler = FakeHandler(_result("filled"))
    await SecretFiller(SECRET)(_request("browser_fill_form", {"fields": fields}), handler)
    sent = handler.requests[0].args["fields"]
    assert [f["value"] for f in sent] == ["standard_user", "s3cret-demo"]
    assert fields[1]["value"] == PASSWORD_PLACEHOLDER  # the model's args are not mutated


async def test_the_secret_is_redacted_from_results() -> None:
    leaked = _result("- textbox \"Password\": s3cret-demo\nawait fill('s3cret-demo')")
    result = await SecretFiller(SECRET)(_request("browser_snapshot", {}), FakeHandler(leaked))
    assert "s3cret-demo" not in _text(result)
    assert _text(result).count(PASSWORD_PLACEHOLDER) == 2


async def test_an_empty_secret_changes_nothing() -> None:
    handler = FakeHandler(_result("ok"))
    request = _request("browser_type", {"target": "e9", "text": PASSWORD_PLACEHOLDER})
    result = await SecretFiller(SecretStr(""))(request, handler)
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
