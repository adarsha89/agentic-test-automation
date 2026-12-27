"""Your own app in the browser tools: several users, several origins."""

from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent

from agentic_qa.automation.gate import script_problems
from agentic_qa.prompts.registry import get_prompt, prompt_name
from agentic_qa.state import GeneratedScript
from agentic_qa.tools.playwright_mcp import OriginGuard, SecretFiller, guards
from tests.engine.test_config import ADMIN, external


class Request:
    def __init__(self, name: str, args: dict[str, Any]) -> None:
        self.name, self.args = name, args

    def override(self, **changes: Any) -> "Request":
        return Request(changes.get("name", self.name), changes.get("args", self.args))


def result(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)])


def text_of(answer: Any) -> str:
    return "".join(c.text for c in answer.content)


async def test_the_model_types_a_placeholder_and_never_sees_a_password() -> None:
    sent: list[Any] = []

    async def browser(request: Any) -> Any:
        sent.append(request.args)
        return result(f"typed {request.args['text']}")

    fill = SecretFiller(external().typed_secrets())
    request: Any = Request("browser_type", {"target": "e1", "text": ADMIN.placeholder})
    answer = await fill(request, browser)
    assert sent == [{"target": "e1", "text": "pw-admin"}]
    assert text_of(answer) == "typed {{secret:admin}}"


@pytest.mark.parametrize(
    ("url", "blocked"),
    [
        ("https://shop.test/cart", False),
        ("https://login.test/sso", False),
        ("https://evil.test/", True),
        ("http://shop.test/", True),
        ("http://169.254.169.254/latest", True),
    ],
)
async def test_only_the_configured_origins_open(url: str, blocked: bool) -> None:
    async def browser(_: Any) -> Any:
        return result(f"- Page URL: {url}")

    guard = OriginGuard("https://shop.test", ["https://login.test"])
    answer = await guard(Request("browser_navigate", {"url": url}), browser)  # type: ignore[arg-type]
    assert text_of(answer).startswith("blocked") is blocked


def test_the_start_page_is_known() -> None:
    known = guards(external(target_start_path="/signin"), "")[2]
    assert {"/", "/signin"} <= known.known  # type: ignore[attr-defined]


def test_external_prompts_name_no_shopflow_user() -> None:
    for agent in ("automation_explore", "automation_write"):
        for ollama in (True, False):
            name = prompt_name(agent, ollama=ollama, external=True)
            spec = get_prompt(name)
            flat = " ".join(spec.template.split())
            assert name.endswith("_external")
            assert "demoPassword" not in flat and "standard_user" not in flat
            assert all(i in flat for i in spec.instructions)
    assert prompt_name("requirement", ollama=True, external=True) == "requirement_analysis"
    assert prompt_name("automation_write", ollama=True) == "automation_write"  # ShopFlow: same


def test_the_gate_refuses_a_placeholder_or_password_of_any_user() -> None:
    for leak in ("{{secret:admin}}", "pw-admin"):
        code = (
            "import { expect, test } from './fixtures';\n"
            "test('SC-1: x', async ({ loginPage }) => {\n"
            f"  await expect(loginPage.password).toHaveValue('{leak}');\n"
            "});\n"
        )
        script = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=code)
        [problem] = script_problems(script, ["pw-admin"], "credentials")
        assert "credentials fixture" in problem


def test_the_last_word_to_the_explorer_is_to_start() -> None:
    """Without it, qwen2.5 invented the whole session in one answer (2026-12-13)."""
    from agentic_qa.agents.automation import explore_message, users_block
    from tests.agents.test_automation import PLAN

    text = explore_message(PLAN, "https://shop.test/login", users_block(external()))
    assert text.endswith("Start now: open the start URL.")
    assert "{{secret:admin}}" in text and "pw-admin" not in text
    for_code = users_block(external(), for_code=True)
    assert "credentials.admin.username, credentials.admin.password" in for_code
    assert "Start now" not in explore_message(PLAN, "http://127.0.0.1:8000/login")
