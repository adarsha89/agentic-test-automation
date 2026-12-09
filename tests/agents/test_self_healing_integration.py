"""Real Playwright + ShopFlow v2 + the local model (Ollama): page objects written for v1 heal.

    uv run pytest -m integration tests/agents/test_self_healing_integration.py -v -s

ShopFlow v2 drifts three things (target_app templates): the login button reads "Sign in",
"Add … to cart" becomes "Add … to basket", and the cart badge's test id is basket-count.
SC-2 meets all three, one after the other, so it takes three heal rounds (D54). The
diagnoses are given (ui_drift): this tests Step 9, not Step 8.
A product-bug run (tax_rounding) is never healed: that is the router + guard's job, tested
in test_graph / tests/analysis.
"""

import shutil
import uuid
from pathlib import Path

import pytest

from agentic_qa.agents.self_healing import apply_patches, make_self_healing_node
from agentic_qa.automation.pages import to_generated
from agentic_qa.automation.writer import run_dir, write_scripts, write_snapshots
from agentic_qa.config import Settings
from agentic_qa.execution.report import parse_report
from agentic_qa.execution.runner import run_playwright
from agentic_qa.llm import get_chat_model
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    ApprovalDecision,
    ExecutionResult,
    FailureDiagnosis,
    WorkflowState,
)
from tests.data.failures import V1_PAGES
from tests.data.healing import LOGIN, PRODUCTS, SCRIPTS

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]

APPROVED = ApprovalDecision(approved=True, reviewer="test")


def _execute(folder: Path, settings: Settings, number: int) -> ExecutionResult:
    out = run_playwright(folder, settings)
    assert out.report is not None, out.stderr_tail
    return ExecutionResult(run_number=number, outcomes=parse_report(out.report, folder))


def _drift(o_id: str) -> FailureDiagnosis:
    return FailureDiagnosis(
        test_id=o_id,
        category="ui_drift",
        root_cause="given",
        confidence=0.9,
        signal="element_missing",
    )


def test_v1_page_objects_heal_on_v2_in_three_rounds() -> None:
    settings = Settings(
        target_ui_variant="v2", request_timeout_s=300, max_heal_rounds=3, execution_timeout_s=180
    )
    run_id = f"heal-it-{uuid.uuid4().hex[:8]}"
    folder = run_dir(settings, run_id)
    healing = settings.sandbox_dir.parent / "healing" / run_id
    pages = tuple(to_generated([LOGIN, PRODUCTS]))
    write_scripts(folder, SCRIPTS, pages)
    write_snapshots(folder, V1_PAGES)  # D45: the pages the v1 specs were written from
    node = make_self_healing_node(
        settings, get_chat_model(settings), get_prompt("self_healing").render()
    )
    state = WorkflowState(
        run_id=run_id,
        story_id="KAN-8",
        story="log in, add a product",
        scripts=SCRIPTS,
        pages=pages,
        script_approval=APPROVED,
    )
    healed: list[str] = []
    try:
        for number in (1, 2, 3):
            execution = _execute(folder, settings, number)
            failed = [o.test_id for o in execution.failed]
            print(f"\nrun {number}: failed {failed}")
            if not failed:
                break
            state = state.model_copy(
                update={"execution": execution, "diagnoses": tuple(_drift(t) for t in failed)}
            )
            update = node(state)
            for f in update["heal_failures"]:
                print(f"  not healed {f.test_id} at {f.stage}: {f.reason[:300]}")
            print(f"  model calls: {len(update['usage'])}")
            for p in update["patches"]:
                print(
                    f"  {p.element}: {p.old_locator} -> {p.new_locator} ({p.strategy}, "
                    f"model={p.model_picked}, conf={p.confidence}) rerun={p.rerun}"
                )
                print("  counts", p.probe_counts)
            assert update["patches"], "a round without a patch"
            healed += [p.element for p in update["patches"]]
            new_pages = apply_patches(state.pages, update["patches"])  # the human said yes
            write_scripts(folder, SCRIPTS, new_pages)
            state = state.model_copy(update={"pages": tuple(new_pages), "patches": ()})
        final = _execute(folder, settings, 4)
        assert not final.failed, [(o.test_id, o.error) for o in final.failed]
        assert healed == [
            "LoginPage.loginButton",
            "ProductsPage.addCoffeeMug",
            "ProductsPage.cartBadge",
        ]
        by_name = {p.model.name: p.model for p in state.pages}
        locators = {e.name: e.locator.target for m in by_name.values() for e in m.elements}
        assert locators["loginButton"].name == "Sign in"  # same strategy kept (D43)
        assert locators["addCoffeeMug"].name == "Add Coffee Mug to basket"
        assert locators["cartBadge"].test_id == "basket-count"
        assert state.scripts == SCRIPTS  # specs (and so assertions) never changed (D50)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(healing, ignore_errors=True)
