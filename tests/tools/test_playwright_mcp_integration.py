"""Real Playwright MCP server + real ShopFlow app. Deselected by default:

uv run pytest -m integration tests/tools/test_playwright_mcp_integration.py
"""

import json
import re

import pytest

from agentic_qa.automation.checks import observed_checks
from agentic_qa.config import Settings
from agentic_qa.state import ToolCall
from agentic_qa.tools.playwright_mcp import (
    EXPLORATION_TOOLS,
    playwright_tools,
)
from tests.conftest import SHOPFLOW_DEMO_PASSWORD
from tests.fakes import shop_users

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


async def test_tools_navigate_and_snapshot_the_target_app(shopflow_url: str) -> None:
    settings = Settings(target_base_url=shopflow_url)
    async with playwright_tools(settings, f"{shopflow_url}/login") as tools:
        assert {t.name for t in tools} == EXPLORATION_TOOLS
        by_name = {t.name: t for t in tools}

        page = str(await by_name["browser_navigate"].ainvoke({"url": f"{shopflow_url}/login"}))
        assert f"Page URL: {shopflow_url}/login" in page

        snapshot = str(await by_name["browser_snapshot"].ainvoke({}))
        assert 'heading "Login"' in snapshot
        assert 'textbox "Username"' in snapshot and 'button "Login"' in snapshot

        blocked = str(await by_name["browser_navigate"].ainvoke({"url": "https://example.com/"}))
        assert "blocked:" in blocked and "outside" in blocked


async def test_the_verify_tools_answer_and_give_facts(shopflow_url: str) -> None:
    # SHOP-11 SC-6: the option's value is not in any snapshot; browser_verify_value tells it
    settings = Settings(
        target_base_url=shopflow_url, target_users=shop_users(SHOPFLOW_DEMO_PASSWORD)
    )
    calls: list[ToolCall] = []
    async with playwright_tools(settings, f"{shopflow_url}/login") as tools:
        by_name = {t.name: t for t in tools}

        async def use(name: str, **args: object) -> str:
            result = await by_name[name].ainvoke(
                {"type": "tool_call", "id": "1", "name": name, "args": args}
            )
            text = "\n".join(b["text"] for b in result.content)
            calls.append(ToolCall(name=name, args=json.dumps(args), result_excerpt=text[:500]))
            return text

        def ref(snapshot: str, what: str) -> str:
            found = re.search(rf"{re.escape(what)}.*?\[ref=(\w+)\]", snapshot)
            assert found, what
            return found[1]

        await use("browser_navigate", url=f"{shopflow_url}/login")
        login = await use("browser_snapshot")
        await use("browser_type", target=ref(login, 'textbox "Username"'), text="standard_user")
        password = ref(login, 'textbox "Password"')
        await use("browser_type", target=password, text="{{secret:standard}}")
        guess = {"type": "textbox", "element": "Password", "target": password, "value": "x"}
        assert SHOPFLOW_DEMO_PASSWORD not in await use("browser_verify_value", **guess)
        await use("browser_click", target=ref(login, 'button "Login"'))
        products = await use("browser_snapshot")
        sort = ref(products, 'combobox "Sort by"')
        await use("browser_select_option", target=sort, values=["Name (Z to A)"])
        guess = {"type": "combobox", "element": "Sort by", "target": sort, "value": "Name (Z to A)"}
        await use("browser_verify_value", **guess)
        await use("browser_verify_element_visible", role="button", accessibleName="Apply sort")
        await use("browser_verify_text_visible", text="No such text")

        answer = await use("browser_generate_locator", element="Sort by", target=sort)
        locator = answer.split("\n")[1]
        assert "Sort by" in locator
        for items in (["Name (A to Z)", "Price (low to high)"], ["Name (A to Z)", "Rating"]):
            await use("browser_verify_list_visible", element="Sort by", target=sort, items=items)
        # partial matches: "Add Coffee Mug to cart" too, so the tool fails and it is no fact
        main = ref(products, "main")
        unclear = await use(
            "browser_verify_list_visible", element="Products", target=main, items=["Coffee Mug"]
        )
        assert "strict mode violation" in unclear

    facts = [line.split(": ", 1)[1] for line in observed_checks(calls)]
    after = ' (after selecting "Name (Z to A)")'
    assert facts == [  # and nothing about the password field
        f'"Sort by" (combobox) has value "name_desc", not "Name (Z to A)"{after}',
        f'button "Apply sort" is visible{after}',
        f'text "No such text" was not found{after}',
        f'Playwright finds "Sort by" with {locator}{after}',
        f'list "Sort by" shows "Name (A to Z)", "Price (low to high)" (any order){after}',
        f'list "Sort by" does not show "Rating"{after}',
    ]
