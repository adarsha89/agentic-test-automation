"""Real local model + real Playwright MCP + real ShopFlow + real gate. Free, slow (minutes).

    uv run pytest -m integration tests/agents/test_automation_integration.py -v

The plan is fixed (not from the Test Design Agent), so only Step 6 varies.
"""

import pytest

from agentic_qa.agents.automation import make_automation_node
from agentic_qa.automation.gate import run_gate
from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import Scenario, TestPlan, WorkflowState
from agentic_qa.tools.playwright_mcp import playwright_tools
from tests.conftest import SHOPFLOW_DEMO_PASSWORD
from tests.fakes import shop_users

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]

PLAN = TestPlan(
    story_id="KAN-1",
    scenarios=(
        Scenario(
            id="SC-1",
            title="Valid login shows the Products page",
            kind="positive",
            criterion_ids=("AC-1",),
            steps=("open the login page", "log in as standard_user with the demo password"),
            expected=("the Products page is shown",),
        ),
        Scenario(
            id="SC-2",
            title="Wrong password shows an error and stays on login",
            kind="negative",
            criterion_ids=("AC-2",),
            steps=("open the login page", "log in as standard_user with a wrong password"),
            expected=("an error message is shown", "the login page is still shown"),
        ),
    ),
)


async def test_automation_agent_writes_gated_specs(
    shopflow_url: str, sandbox_settings: Settings
) -> None:
    settings = sandbox_settings.model_copy(
        update={
            "target_base_url": shopflow_url,
            "target_users": shop_users(SHOPFLOW_DEMO_PASSWORD),
        }
    )
    node = make_automation_node(
        get_chat_model(settings),
        get_prompt("automation_explore").render(),
        get_prompt("automation_write").render(),
        settings=settings,
        tools_factory=lambda plan_text: playwright_tools(settings, plan_text),
        gate=run_gate,
    )
    state = WorkflowState(run_id="integration", story_id="KAN-1", story="login", plan=PLAN)

    update = await node(state)

    scripts = update["scripts"]
    assert [s.path for s in scripts] == ["sc-1.spec.ts", "sc-2.spec.ts"]
    folder = settings.sandbox_dir / "integration"
    assert sorted(p.name for p in folder.glob("*.spec.ts")) == ["sc-1.spec.ts", "sc-2.spec.ts"]
    assert any(c.name == "browser_snapshot" for c in update["tool_calls"])
    traced = " ".join(c.args + c.result_excerpt for c in update["tool_calls"])
    assert SHOPFLOW_DEMO_PASSWORD not in traced  # SecretFiller: never in the trace
    pages = update["pages"]  # POM (Step 6 revision): page objects rendered by code
    assert pages and all((folder / p.path).read_text() == p.code for p in pages)
    assert (folder / "pages.json").is_file()
    assert all("page.getBy" not in s.code for s in scripts)  # the gate enforced it
    print(update["events"][0].detail)  # -s shows the generated code for review
    for item in (*pages, *scripts):
        print(f"--- {item.path}\n{item.code}")
