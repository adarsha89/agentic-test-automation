"""Self-Healing node with a fake runner and gate: no Node, no browser, no ShopFlow.

The fake runner answers like Playwright would for each stage folder (discover / count /
patched), with the JSON report shape recorded in Step 7 (tests/data/reports).
"""

import contextlib
import json
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from agentic_qa.agents.self_healing import (
    SelfHealingError,
    apply_patches,
    make_apply_heal_node,
    make_self_healing_node,
    rerun_check,
)
from agentic_qa.automation.gate import PASSED, GateResult
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import Settings
from agentic_qa.execution.runner import RunOutput
from agentic_qa.healing.probe import ANNOTATION
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import (
    ApprovalDecision,
    ExecutionResult,
    FailureDiagnosis,
    GeneratedScript,
    TestOutcome,
    WorkflowState,
)
from tests.data.healing import BADGE, LOGIN_CLICK, LOGIN_V2, PAGES, PRODUCTS_V2, SCRIPTS
from tests.fakes import fake_model, structured_call

PASS_SC1 = TestOutcome(test_id="SC-1", status="passed", duration_ms=1)


def _result(o: TestOutcome, folder: Path, data: dict[str, Any] | None) -> dict[str, Any]:
    result: dict[str, Any] = {"status": o.status, "duration": 10, "attachments": []}
    if o.error:
        result["error"] = {"message": o.error}
    if o.error_location:
        file, _, line = o.error_location.rpartition(":")
        result["errorLocation"] = {"file": str(folder / file), "line": int(line)}
    if data is not None:
        result["annotations"] = [{"type": ANNOTATION, "description": json.dumps(data)}]
    return {"title": f"{o.test_id}: t", "tests": [{"results": [result]}]}


class FakeRunner:
    """Per stage: the probe fails the same way and records `found`/counts; the patched copy
    passes (or returns `patched`)."""

    def __init__(
        self,
        failing: TestOutcome,
        found: Sequence[dict[str, str]] = (),
        counts: dict[str, int] | None = None,
        patched: Sequence[TestOutcome] | None = None,
    ) -> None:
        self.failing = failing
        self.found = list(found)
        self.counts = counts or {}
        self.patched = patched
        self.stages: list[str] = []

    def __call__(self, folder: Path, settings: Settings) -> RunOutput:
        stage = folder.name
        self.stages.append(stage)
        if stage in {"discover", "count"}:
            fixtures = (folder / "fixtures.ts").read_text()
            raw = {
                f"c{i}": self.counts.get(loc, 0)
                for i, loc in enumerate(
                    line.split("await ", 1)[1].rsplit(".count()", 1)[0]
                    for line in fixtures.splitlines()
                    if ".count()," in line
                )
            }
            specs = [_result(self.failing, folder, {"found": self.found, "counts": raw})]
        else:
            outs = self.patched or [
                TestOutcome(
                    test_id=s.removesuffix(".spec.ts").upper(), status="passed", duration_ms=1
                )
                for s in sorted(p.name for p in folder.glob("*.spec.ts"))
            ]
            specs = [_result(o, folder, None) for o in outs]
        report = {"suites": [{"file": "x", "specs": specs}]}
        return RunOutput(exit_code=1, report=report, stderr_tail="", duration_ms=10)


def passing_gate(
    folder: Path, scripts: Sequence[GeneratedScript], settings: Settings
) -> GateResult:
    return PASSED


@pytest.fixture
def settings(sandbox_settings: Settings) -> Iterator[Settings]:
    yield sandbox_settings
    healing = sandbox_settings.sandbox_dir.parent / "healing"
    shutil.rmtree(healing / "run1", ignore_errors=True)
    with contextlib.suppress(OSError):  # only if empty: another test may be using it
        healing.rmdir()


def _state(settings: Settings, failing: TestOutcome, page_now: str, **diag: Any) -> WorkflowState:
    folder = run_dir(settings, "run1")
    write_scripts(folder, SCRIPTS, PAGES)
    (folder / "error-context.md").write_text(page_now)
    d = FailureDiagnosis(
        test_id=failing.test_id,
        category="ui_drift",
        root_cause="r",
        confidence=0.9,
        signal="element_missing",
    ).model_copy(update=diag)
    other = (
        PASS_SC1
        if failing.test_id != "SC-1"
        else TestOutcome(test_id="SC-2", status="passed", duration_ms=1)
    )
    return WorkflowState(
        run_id="run1",
        story_id="KAN-8",
        story="s",
        scripts=SCRIPTS,
        pages=PAGES,
        execution=ExecutionResult(outcomes=(failing, other)),
        diagnoses=(d,),
    )


BADGE_FOUND = [
    {"testId": "cart-link", "text": "Cart 1", "title": ""},
    {"testId": "basket-count", "text": "1", "title": ""},
]


def test_a_renamed_test_id_is_healed_without_the_model(settings: Settings) -> None:
    runner = FakeRunner(
        BADGE,
        found=BADGE_FOUND,
        counts={"page.getByTestId('basket-count')": 1, "page.getByText('1', { exact: true })": 1},
    )
    node = make_self_healing_node(settings, run=runner, gate=passing_gate)
    update = node(_state(settings, BADGE, PRODUCTS_V2))

    assert update["heal_failures"] == ()
    (patch,) = update["patches"]
    assert patch.element == "ProductsPage.cartBadge"
    assert patch.new_locator == "page.getByTestId('basket-count')"  # same strategy (D43)
    assert patch.strategy == "test_id" and not patch.model_picked
    assert patch.affected_specs == ("sc-1.spec.ts", "sc-2.spec.ts")  # blast radius
    assert patch.rerun == {"SC-1": "passed", "SC-2": "passed"}
    assert patch.confidence == 0.9
    assert runner.stages == ["discover", "count", "patched"]
    assert update["heal_rounds"] == 1 and update["usage"] == []


def test_no_clear_winner_asks_the_model_for_one_listed_ref(settings: Settings) -> None:
    model = fake_model(
        structured_call("ElementChoice", {"ref": "n99", "reason": "made up"}),  # refused
        structured_call("ElementChoice", {"ref": "n9", "reason": "the form's only button"}),
    )
    runner = FakeRunner(
        LOGIN_CLICK, counts={"page.getByRole('button', { name: 'Sign in', exact: true })": 1}
    )
    node = make_self_healing_node(
        settings, model, get_prompt("self_healing").render(), run=runner, gate=passing_gate
    )
    update = node(_state(settings, LOGIN_CLICK, LOGIN_V2))
    (patch,) = update["patches"]
    assert patch.new_locator == "page.getByRole('button', { name: 'Sign in', exact: true })"
    assert patch.model_picked and patch.confidence == pytest.approx(0.72)
    assert len(update["usage"]) == 2
    retry = model.calls[1][-1].content
    assert "'n99' is not one of" in retry
    shown = model.calls[0][1].content
    assert "<candidates>" in shown and 'n9: button "Sign in"' in shown


def test_without_a_model_an_unclear_element_is_not_healed(settings: Settings) -> None:
    node = make_self_healing_node(settings, run=FakeRunner(LOGIN_CLICK), gate=passing_gate)
    update = node(_state(settings, LOGIN_CLICK, LOGIN_V2))
    assert update["patches"] == ()
    (failure,) = update["heal_failures"]
    assert (failure.stage, failure.reason) == ("match", "no clear winner and no model to ask")


@pytest.mark.parametrize(
    ("runner_kwargs", "stage", "reason"),
    [
        # the probe failed somewhere else: its counts are from the wrong place (§4.2)
        (
            {"failing": BADGE.model_copy(update={"error_location": "sc-2.spec.ts:1"})},
            "discover",
            "did not fail the same way",
        ),
        ({"failing": BADGE, "found": BADGE_FOUND}, "count", "no candidate is unique"),
        (
            {
                "failing": BADGE,
                "found": BADGE_FOUND,
                "counts": {"page.getByTestId('basket-count')": 1},
                "patched": [
                    PASS_SC1.model_copy(update={"status": "failed", "error": "x"}),
                    TestOutcome(test_id="SC-2", status="passed", duration_ms=1),
                ],
            },
            "rerun",
            "SC-1 passed before and now failed",  # the patch broke another spec
        ),
    ],
)
def test_every_check_can_stop_a_heal(
    settings: Settings, runner_kwargs: dict[str, Any], stage: str, reason: str
) -> None:
    node = make_self_healing_node(settings, run=FakeRunner(**runner_kwargs), gate=passing_gate)
    update = node(_state(settings, BADGE, PRODUCTS_V2))
    assert update["patches"] == ()
    (failure,) = update["heal_failures"]
    assert failure.stage == stage and reason in failure.reason


def test_a_failing_gate_stops_the_heal(settings: Settings) -> None:
    def gate(folder: Path, scripts: Sequence[GeneratedScript], s: Settings) -> GateResult:
        return GateResult(ok=False, stage="tsc", errors="bad")

    runner = FakeRunner(BADGE, found=BADGE_FOUND, counts={"page.getByTestId('basket-count')": 1})
    update = make_self_healing_node(settings, run=runner, gate=gate)(
        _state(settings, BADGE, PRODUCTS_V2)
    )
    assert [(f.stage, f.reason) for f in update["heal_failures"]] == [("gate", "tsc: bad")]
    assert runner.stages == ["discover", "count"]  # never ran ungated code


@pytest.mark.parametrize(
    "diag",
    [
        {"signal": "value_mismatch"},  # defence in depth: never a found element
        {"category": "product_bug"},
        {"confidence": 0.5},
        {"grounded": False},
    ],
)
def test_the_healer_rechecks_the_predicate(settings: Settings, diag: dict[str, Any]) -> None:
    runner = FakeRunner(BADGE)
    update = make_self_healing_node(settings, run=runner, gate=passing_gate)(
        _state(settings, BADGE, PRODUCTS_V2, **diag)
    )
    assert update["patches"] == () and runner.stages == []


def test_rerun_check() -> None:
    def o(t: str, status: str, error: str | None = None) -> TestOutcome:
        return TestOutcome(test_id=t, status=status, duration_ms=1, error=error)

    old, new = "getByTestId('a')", "getByTestId('b')"
    later = "Call log:\n  - waiting for getByTestId('c')"
    before = {"SC-1": "failed", "SC-2": "failed", "SC-3": "passed"}
    ok, shown = rerun_check(
        [o("SC-1", "failed", later), o("SC-3", "passed")], "SC-1", before, old, new
    )
    assert ok == [] and shown["SC-1"] == "failed at getByTestId('c')"  # got further (D54)
    bad, _ = rerun_check(
        [o("SC-2", "failed", "  - waiting for getByTestId('b')")], "SC-1", before, old, new
    )
    assert bad == ["SC-2 still fails at the patched element"]
    other, _ = rerun_check(
        [o("SC-1", "failed", "Expected: 1\nReceived: 2")], "SC-1", before, old, new
    )
    assert other and "another reason" in other[0]


def test_apply_heal_writes_the_approved_page_and_updates_state(settings: Settings) -> None:
    runner = FakeRunner(BADGE, found=BADGE_FOUND, counts={"page.getByTestId('basket-count')": 1})
    state = _state(settings, BADGE, PRODUCTS_V2)
    patches = make_self_healing_node(settings, run=runner, gate=passing_gate)(state)["patches"]
    approved = state.model_copy(
        update={"patches": patches, "heal_approval": ApprovalDecision(approved=True, reviewer="me")}
    )
    update = make_apply_heal_node(settings)(approved)
    products = next(p for p in update["pages"] if p.model.name == "ProductsPage")
    assert products.code == patches[0].page_code
    folder = run_dir(settings, "run1")
    assert (folder / "pages" / "products.page.ts").read_text() == products.code
    assert "basket-count" in (folder / "pages.json").read_text()
    assert (folder / "sc-2.spec.ts").read_text() == SCRIPTS[1].code  # specs untouched
    with pytest.raises(SelfHealingError, match="changed since"):
        apply_patches(update["pages"], patches)  # applying twice is refused
    with pytest.raises(SelfHealingError, match="without an approval"):
        make_apply_heal_node(settings)(state.model_copy(update={"patches": patches}))
