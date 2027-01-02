"""The explore MCP server (D97) with fake browser tools, over an in-memory MCP session.
The interceptors behind the real tools are tested in test_playwright_mcp.py."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult, TextContent

from agentic_qa.tools import explore_server
from agentic_qa.tools.explore_server import ExploreJob, build_server

SCHEMA = {"type": "object", "properties": {"target": {"type": "string"}}}


class Browser:
    def __init__(self) -> None:
        self.running = self.most_at_once = self.calls = 0

    async def click(self, **_: Any) -> str:
        self.calls += 1
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        await asyncio.sleep(0)
        self.running -= 1
        return "clicked"

    async def refuse(self, **_: Any) -> str:
        raise ToolException("blocked: outside the app")

    def tools(self) -> list[BaseTool]:
        return [
            StructuredTool.from_function(
                coroutine=run, name=name, description=name, args_schema=SCHEMA,
                handle_tool_error=True,
            )
            for name, run in (("browser_click", self.click), ("browser_navigate", self.refuse))
        ]  # fmt: skip


def _text(result: CallToolResult) -> str:
    return "\n".join(c.text for c in result.content if isinstance(c, TextContent))


async def test_it_offers_the_browser_tools_with_their_schema() -> None:
    server = build_server(Browser().tools(), max_calls=5)
    async with create_connected_server_and_client_session(server) as client:
        tools = (await client.list_tools()).tools
    assert [t.name for t in tools] == ["browser_click", "browser_navigate"]
    assert tools[0].inputSchema == SCHEMA
    assert tools[0].meta == {"anthropic/maxResultSizeChars": 500_000}  # no cut-off snapshots


async def test_results_and_refusals_reach_the_client() -> None:
    server = build_server(Browser().tools(), max_calls=5)
    async with create_connected_server_and_client_session(server) as client:
        ok = await client.call_tool("browser_click", {"target": "e1"})
        refused = await client.call_tool("browser_navigate", {})
        unknown = await client.call_tool("browser_evaluate", {})
    assert (_text(ok), ok.isError) == ("clicked", False)
    assert (_text(refused), refused.isError) == ("blocked: outside the app", True)
    assert unknown.isError and "browser_evaluate is not allowed" in _text(unknown)


async def test_the_call_budget_is_enforced_here() -> None:
    browser = Browser()
    server = build_server(browser.tools(), max_calls=2)
    async with create_connected_server_and_client_session(server) as client:
        await client.call_tool("browser_navigate", {})  # a refused call counts too
        results = [await client.call_tool("browser_click", {}) for _ in range(3)]
    assert [r.isError for r in results] == [False, True, True]
    assert "all 2 browser tool calls" in _text(results[-1])
    assert browser.calls == 1  # the browser never saw the rest


async def test_concurrent_calls_run_one_at_a_time() -> None:
    browser = Browser()
    server = build_server(browser.tools(), max_calls=5)
    async with create_connected_server_and_client_session(server) as client:
        await asyncio.gather(*(client.call_tool("browser_click", {}) for _ in range(4)))
    assert (browser.calls, browser.most_at_once) == (4, 1)


def test_main_reads_the_job_file_and_the_password_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[ExploreJob, str]] = []

    async def serve(job: ExploreJob, password: str) -> None:
        seen.append((job, password))

    monkeypatch.setattr(explore_server, "serve", serve)
    monkeypatch.setenv("EXPLORE_PASSWORDS", '{"admin": "s3cret-demo"}')
    job_file = tmp_path / "job.json"
    job_file.write_text(
        '{"plan_text": "log in", "target_base_url": "http://127.0.0.1:8123",'
        ' "usernames": {"admin": "ann"},'
        ' "browser_headed": true, "max_calls": 7}'
    )
    explore_server.main([str(job_file)])
    ((job, password),) = seen
    settings = job.settings(password)
    assert str(settings.target_base_url) == "http://127.0.0.1:8123/"
    assert settings.browser_headed and job.max_calls == 7
    assert settings.target_users[0].password.get_secret_value() == "s3cret-demo"


@pytest.mark.parametrize("argv", [[], ["a", "b"]])
def test_main_needs_one_job_file(argv: Sequence[str]) -> None:
    with pytest.raises(SystemExit, match="usage"):
        explore_server.main(list(argv))
