"""D99 through the nodes: snapshots first, then a proven repair, gated, re-run, approved."""

import contextlib
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from agentic_qa.agents.evaluation import evaluate
from agentic_qa.agents.failure_analysis import make_failure_analysis_node
from agentic_qa.agents.self_healing import (
    SelfHealingError,
    apply_assertions,
    make_apply_heal_node,
    make_self_healing_node,
)
from agentic_qa.automation.gate import PASSED, GateResult
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import Settings
from agentic_qa.engine.config import EngineConfig
from agentic_qa.execution.report import parse_report
from agentic_qa.execution.runner import RunOutput, run_playwright
from agentic_qa.graph import after_self_healing, make_after_failure_analysis
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    ApprovalDecision,
    ExecutionResult,
    GeneratedScript,
    TestOutcome,
    WorkflowState,
)
from tests.data.assertions import SORT_PAGES, combobox, mismatch, spec
from tests.fakes import diagnosis_call, fake_model

BODY = """  await inventoryPage.selectSort('Name (Z to A)');
  await expect(inventoryPage.sortBy).toHaveValue('Name (Z to A)');
  await inventoryPage.selectSort('Price (low to high)');
  await expect(inventoryPage.sortBy).toHaveValue('Price (low to high)');
"""
FIXED = BODY.replace("toHaveValue('Name (Z to A)')", "toHaveValue('name_desc')").replace(
    "toHaveValue('Price (low to high)')", "toHaveValue('price_asc')"
)
# the model is wrong twice over: a product bug, and evidence that is no quote
ANSWER: dict[str, Any] = {
    "category": "product_bug",
    "root_cause": "The box shows name_desc.",
    "evidence": ["made up evidence"],
    "suggested_fix": "Fix the app.",
    "confidence": 0.4,
}
BEFORE = "### Page\n- Page URL: /inventory\n### Snapshot\n" + combobox("Name (A to Z)")


@pytest.fixture
def settings(sandbox_settings: Settings) -> Iterator[Settings]:
    yield sandbox_settings
    healing = sandbox_settings.sandbox_dir.parent / "healing"
    shutil.rmtree(healing / "run1", ignore_errors=True)
    with contextlib.suppress(OSError):
        healing.rmdir()


def _gate(folder: Path, scripts: Sequence[GeneratedScript], settings: EngineConfig) -> GateResult:
    return PASSED


def _state(settings: EngineConfig, selected: str = "Name (Z to A)") -> WorkflowState:
    folder = run_dir(settings, "run1")
    write_scripts(folder, [spec(BODY)], SORT_PAGES)
    (folder / "snapshots").mkdir()
    (folder / "snapshots" / "01.md").write_text(BEFORE)
    (folder / "error-context.md").write_text(combobox(selected))
    return WorkflowState(
        run_id="run1",
        story_id="SHOP-11",
        story="s",
        scripts=(spec(BODY),),
        pages=SORT_PAGES,
        execution=ExecutionResult(outcomes=(mismatch(8, "Name (Z to A)", "name_desc"),)),
    )


def _analyse(state: WorkflowState, settings: EngineConfig) -> tuple[WorkflowState, str]:
    model = fake_model(diagnosis_call(ANSWER), diagnosis_call(ANSWER))
    node = make_failure_analysis_node(model, get_prompt("failure_analysis").render(), settings)
    update = node(state)
    shown = str(model.calls[0][1].content)
    return state.model_copy(update={"diagnoses": update["diagnoses"]}), shown


class Runner:
    """The second assertion fails with its own snapshot; with both fixed the test passes."""

    def __init__(self, second: str = "Price (low to high)") -> None:
        self.second, self.runs = second, 0

    def __call__(self, folder: Path, settings: EngineConfig) -> RunOutput:
        self.runs += 1
        passed = "toHaveValue('price_asc')" in (folder / "sc-6.spec.ts").read_text()
        result: dict[str, Any] = {"status": "passed", "duration": 1, "attachments": []}
        if not passed:
            o = mismatch(10, "Price (low to high)", "price_asc")
            context = folder / "error-context.md"
            context.write_text(combobox(self.second))
            result = {
                "status": "failed",
                "duration": 1,
                "error": {"message": o.error},
                "errorLocation": {"file": str(folder / "sc-6.spec.ts"), "line": 10},
                "attachments": [{"name": "error-context", "path": str(context)}],
            }
        specs = [{"title": "SC-6: t", "tests": [{"results": [result]}]}]
        report = {"suites": [{"file": "x", "specs": specs}]}
        return RunOutput(exit_code=0, report=report, stderr_tail="", duration_ms=1)


def test_the_model_reads_the_snapshots_before_the_code_and_the_error(
    settings: EngineConfig,
) -> None:
    _, shown = _analyse(_state(settings), settings)
    order = ["Snapshot check:", "<page_at_failure>", "<page_before>", "<spec>", "<error>"]
    places = [shown.index(text) for text in order]
    assert places == sorted(places)


def test_both_wrong_assertions_are_repaired_and_applied_after_approval(
    settings: EngineConfig,
) -> None:
    state, _ = _analyse(_state(settings), settings)
    (d,) = state.diagnoses
    assert (d.category, d.model_category, d.grounded) == ("script_logic", "product_bug", False)
    assert make_after_failure_analysis(1)(state) == "self_healing"  # proven: confidence ignored

    runner = Runner()
    update = make_self_healing_node(settings, run=runner, gate=_gate)(state)
    (patch,) = update["assertion_patches"]
    assert patch.new_code == spec(FIXED).code and runner.runs == 2
    assert update["heal_failures"] == () and update["usage"] == []

    state = state.model_copy(
        update={
            "assertion_patches": (patch,),
            "heal_approval": ApprovalDecision(approved=True, reviewer="t"),
        }
    )
    assert after_self_healing(state) == "approve_heal"
    applied = make_apply_heal_node(settings)(state)
    assert applied["scripts"] == (spec(FIXED),)
    assert (run_dir(settings, "run1") / "sc-6.spec.ts").read_text() == spec(FIXED).code
    counts = evaluate(state).counts
    assert (counts["patches"], counts["product_bugs_healed"]) == (1, 0)
    with pytest.raises(SelfHealingError, match="changed since"):
        apply_assertions([spec(FIXED)], [patch])


def test_a_wrong_selection_stays_a_product_bug(settings: EngineConfig) -> None:
    state, shown = _analyse(_state(settings, selected="Name (A to Z)"), settings)
    assert state.diagnoses[0].category == "product_bug" and "Snapshot check:" not in shown
    assert make_after_failure_analysis(1)(state) == "evaluation"


def test_a_product_bug_behind_the_first_assertion_stops_the_repair(settings: EngineConfig) -> None:
    state, _ = _analyse(_state(settings), settings)
    node = make_self_healing_node(settings, run=Runner(second="Name (A to Z)"), gate=_gate)
    update = node(state)
    assert update["assertion_patches"] == ()
    assert update["heal_failures"][0].stage == "rerun"


@pytest.mark.integration
@pytest.mark.enable_socket
def test_real_browser_repairs_both_assertions() -> None:
    """Real Playwright, gate and ShopFlow; only the model's (wrong) diagnosis is scripted."""
    settings = Settings()
    folder = run_dir(settings, "run1")
    try:
        write_scripts(folder, [spec(BODY)], SORT_PAGES)
        out = run_playwright(folder, settings)
        outcomes: tuple[TestOutcome, ...] = parse_report(out.report or {}, folder)
        assert outcomes[0].status == "failed"
        state = WorkflowState(
            run_id="run1",
            story_id="SHOP-11",
            story="s",
            scripts=(spec(BODY),),
            pages=SORT_PAGES,
            execution=ExecutionResult(outcomes=outcomes),
        )
        state, _ = _analyse(state, settings)
        update = make_self_healing_node(settings)(state)
        assert update["heal_failures"] == ()
        assert update["assertion_patches"][0].new_code == spec(FIXED).code
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(settings.sandbox_dir.parent / "healing" / "run1", ignore_errors=True)
