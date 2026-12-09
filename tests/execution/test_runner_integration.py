"""The reference's Step 7 verify: a known-good and a known-failing spec, run for real
(Playwright + Chromium + a throwaway ShopFlow). No model. ~10-40 s.

    uv run pytest -m integration tests/execution/test_runner_integration.py -v
"""

import pytest

from agentic_qa.agents.execution import make_execution_node
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import Settings
from agentic_qa.execution.runner import run_playwright
from agentic_qa.state import ApprovalDecision, GeneratedScript, WorkflowState
from tests.data.generated_specs import GOOD_SC1, PAGES

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]

BAD_SC2 = GOOD_SC1.replace(
    "SC-1: valid login shows the Products page", "SC-2: products heading after login"
).replace(
    "await expect(productsPage.heading).toBeVisible();",
    "await expect(productsPage.heading).toHaveText('Productz');",
)


def test_known_good_and_known_bad(sandbox_settings: Settings) -> None:
    scripts = (
        GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=GOOD_SC1),
        GeneratedScript(path="sc-2.spec.ts", scenario_ids=("SC-2",), code=BAD_SC2),
    )
    folder = run_dir(sandbox_settings, "integration")
    write_scripts(folder, scripts, PAGES)
    state = WorkflowState(
        run_id="integration",
        story_id="KAN-1",
        story="x",
        scripts=scripts,
        pages=PAGES,
        script_approval=ApprovalDecision(approved=True, reviewer="qa"),
    )

    result = make_execution_node(sandbox_settings, run=run_playwright)(state)["execution"]

    assert [(o.test_id, o.status) for o in result.outcomes] == [
        ("SC-1", "passed"),
        ("SC-2", "failed"),
    ]
    failed = result.failed[0]
    assert failed.error is not None and "Productz" in failed.error
    for artifact in (failed.trace, failed.screenshot, failed.error_context):
        assert artifact is not None and (folder / artifact).is_file()
    assert result.exit_code == 1
