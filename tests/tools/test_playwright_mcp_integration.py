"""Real Playwright MCP server + real ShopFlow app. Deselected by default:

uv run pytest -m integration tests/tools/test_playwright_mcp_integration.py
"""

import pytest

from agentic_qa.config import Settings
from agentic_qa.tools.playwright_mcp import EXPLORATION_TOOLS, playwright_tools

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


async def test_tools_navigate_and_snapshot_the_target_app(shopflow_url: str) -> None:
    settings = Settings(target_base_url=shopflow_url)
    async with playwright_tools(settings) as tools:
        assert {t.name for t in tools} == EXPLORATION_TOOLS
        by_name = {t.name: t for t in tools}

        page = str(await by_name["browser_navigate"].ainvoke({"url": f"{shopflow_url}/login"}))
        assert f"Page URL: {shopflow_url}/login" in page

        snapshot = str(await by_name["browser_snapshot"].ainvoke({}))
        assert 'heading "Login"' in snapshot
        assert 'textbox "Username"' in snapshot and 'button "Login"' in snapshot

        blocked = str(await by_name["browser_navigate"].ainvoke({"url": "https://example.com/"}))
        assert "blocked:" in blocked and "outside" in blocked
