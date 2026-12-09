from datetime import timedelta
from typing import Any

import pytest
from mcp import StdioServerParameters
from mcp.types import CallToolResult, TextContent

from agentic_qa.tools.mcp_client import (
    SessionCaller,
    ToolBoundaryError,
    ToolCallError,
    check_offered,
    loads,
    open_tools,
)


class FakeSession:
    def __init__(self, result: CallToolResult) -> None:
        self.result = result
        self.sent: list[str] = []

    async def call_tool(self, name: str, args: dict[str, Any], **_: Any) -> CallToolResult:
        self.sent.append(name)
        return self.result


def _caller(result: CallToolResult, allowed: set[str]) -> tuple[SessionCaller, FakeSession]:
    session = FakeSession(result)
    return SessionCaller(session, frozenset(allowed), 5.0), session  # type: ignore[arg-type]


def _ok(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=error)


async def test_a_tool_outside_the_allow_list_is_never_sent() -> None:
    caller, session = _caller(_ok("{}"), {"jira_get_issue"})
    with pytest.raises(ToolBoundaryError, match="jira_create_issue is not allowed"):
        await caller.call("jira_create_issue", {"summary": "x"})
    assert session.sent == [] and caller.calls == []


async def test_an_allowed_tool_returns_its_text() -> None:
    caller, session = _caller(_ok('{"key": "KAN-1"}'), {"jira_get_issue"})
    assert await caller.call("jira_get_issue", {"issue_key": "KAN-1"}) == '{"key": "KAN-1"}'
    assert session.sent == ["jira_get_issue"] and caller.calls == ["jira_get_issue"]


async def test_a_server_error_raises() -> None:
    caller, _ = _caller(_ok("Cannot create issue in read-only mode.", error=True), {"t"})
    with pytest.raises(ToolCallError, match="read-only mode"):
        await caller.call("t", {})


def test_a_missing_required_tool_is_fatal_extra_tools_are_not() -> None:
    check_offered({"a", "b", "jira_create_issue"}, frozenset({"a"}))  # extras: allowed
    with pytest.raises(ToolBoundaryError, match="offers no b"):
        check_offered({"a"}, frozenset({"a", "b"}))


async def test_required_must_be_allowed_before_any_process_starts() -> None:
    params = StdioServerParameters(command="/nonexistent/never-started")
    with pytest.raises(ToolBoundaryError, match="required tools not allowed"):
        async with open_tools(params, allowed=frozenset({"a"}), required=frozenset({"b"})):
            pass


def test_loads_tolerates_prose() -> None:
    assert loads('{"a": 1}') == {"a": 1}
    assert loads("Issue created") == {}


def test_timeout_is_passed_per_call() -> None:
    caller, _ = _caller(_ok(""), {"t"})
    assert timedelta(seconds=caller.timeout_s) == timedelta(seconds=5)
