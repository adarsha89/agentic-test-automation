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
from agentic_qa.engine.config import EngineConfig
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

    def __call__(self, folder: Path, settings: EngineConfig) -> RunOutput:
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
    folder: Path, scripts: Sequence[GeneratedScript], settings: EngineConfig
) -> GateResult:
    return PASSED


@pytest.fixture
def settings(sandbox_settings: Settings) -> Iterator[Settings]:
    yield sandbox_settings
    healing = sandbox_settings.sandbox_dir.parent / "healing"
    shutil.rmtree(healing / "run1", ignore_errors=True)
    with contextlib.suppress(OSError):  # only if empty: another test may be using it
        healing.rmdir()


def _state(
    settings: EngineConfig, failing: TestOutcome, page_now: str, **diag: Any
) -> WorkflowState:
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


def test_a_renamed_test_id_is_healed_without_the_model(settings: EngineConfig) -> None:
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


def test_no_clear_winner_asks_the_model_for_one_listed_ref(settings: EngineConfig) -> None:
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


def test_without_a_model_an_unclear_element_is_not_healed(settings: EngineConfig) -> None:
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
    settings: EngineConfig, runner_kwargs: dict[str, Any], stage: str, reason: str
) -> None:
    node = make_self_healing_node(settings, run=FakeRunner(**runner_kwargs), gate=passing_gate)
    update = node(_state(settings, BADGE, PRODUCTS_V2))
    assert update["patches"] == ()
    (failure,) = update["heal_failures"]
    assert failure.stage == stage and reason in failure.reason


def test_a_failing_gate_stops_the_heal(settings: EngineConfig) -> None:
    def gate(folder: Path, scripts: Sequence[GeneratedScript], s: EngineConfig) -> GateResult:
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
def test_the_healer_rechecks_the_predicate(settings: EngineConfig, diag: dict[str, Any]) -> None:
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


def test_apply_heal_writes_the_approved_page_and_updates_state(settings: EngineConfig) -> None:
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


# ---- D85/D92: --execute runs read the page before from the snapshot store ----------------


def _execute_state(settings: EngineConfig, page_now: str) -> WorkflowState:
    failing = LOGIN_CLICK.model_copy(update={"failure_url": "http://127.0.0.1:1/login"})
    state = _state(settings, failing, page_now)
    return state.model_copy(
        update={"entry": "execution", "execution": ExecutionResult(outcomes=(failing, PASS_SC1))}
    )


def _model() -> Any:
    return fake_model(
        structured_call("ElementChoice", {"ref": "n9", "reason": "the form's only button"})
    )


def test_execute_runs_show_the_stored_page_before_to_the_model(settings: EngineConfig) -> None:
    from agentic_qa.execution.report import CapturedPage
    from agentic_qa.snapshots.store import execution_id, save

    old = (Path(__file__).parents[1] / "data" / "snapshots" / "login.md").read_text()
    aria = old.split("```yaml\n", 1)[1].rsplit("```", 1)[0]
    save(
        settings.snapshots_dir,
        execution_id("earlier"),
        [CapturedPage(test="SC-1: t", url="http://127.0.0.1:9/login", title="Login", aria=aria)],
    )
    model = _model()
    runner = FakeRunner(
        LOGIN_CLICK, counts={"page.getByRole('button', { name: 'Sign in', exact: true })": 1}
    )
    node = make_self_healing_node(
        settings, model, get_prompt("self_healing").render(), run=runner, gate=passing_gate
    )
    (patch,) = node(_execute_state(settings, LOGIN_V2))["patches"]
    shown = model.calls[0][1].content
    assert 'On the page the test was written from: button "Login"' in shown
    assert patch.confidence == pytest.approx(0.72)  # not capped: a page before was found


def test_execute_runs_without_a_stored_page_cap_the_confidence(settings: EngineConfig) -> None:
    runner = FakeRunner(
        LOGIN_CLICK, counts={"page.getByRole('button', { name: 'Sign in', exact: true })": 1}
    )
    node = make_self_healing_node(
        settings, _model(), get_prompt("self_healing").render(), run=runner, gate=passing_gate
    )
    (patch,) = node(_execute_state(settings, LOGIN_V2))["patches"]
    assert patch.confidence == 0.6  # D92
    assert "no previous snapshot of http://127.0.0.1:1/login" in patch.rationale


# ---- --repo-tests (D90/D91): heal the team repo's page object in a sandbox copy ------------

REPO_DATA = Path(__file__).parents[1] / "data" / "repo_runs"
REPO_TEST = "login-spec-shopflow-login-logs-in-with-valid-credential-9b5d8680"


class FakeRepoRunner:
    """Like FakeRunner, for a repo copy: the probe fails at the page object's click; the
    patched copy passes. Report shape as recorded (file suite > describe > spec)."""

    def __init__(self, counts: dict[str, int]) -> None:
        self.counts = counts
        self.stages: list[str] = []

    def __call__(self, folder: Path, settings: EngineConfig, suite: Any) -> RunOutput:
        stage = folder.name
        self.stages.append(stage)
        result: dict[str, Any] = {"status": "passed", "duration": 10, "attachments": []}
        if stage in {"discover", "count"}:
            wrapper = (folder / "fixtures" / "index.ts").read_text()
            rendered = [
                line.split("await ", 1)[1].rsplit(".count()", 1)[0]
                for line in wrapper.splitlines()
                if ".count()," in line
            ]
            counts = {f"c{i}": self.counts.get(r, 0) for i, r in enumerate(rendered)}
            result = {
                "status": "failed",
                "duration": 10,
                "attachments": [],
                "error": {
                    "message": "TimeoutError: locator.click: Timeout 5000ms exceeded.\n"
                    "  - waiting for getByRole('button', { name: 'Login' })"
                },
                "errorLocation": {"file": str(folder / "pages/shopflow/login.page.ts"), "line": 30},
                "annotations": [
                    {"type": ANNOTATION, "description": json.dumps({"found": [], "counts": counts})}
                ],
            }
        title = "logs in with valid credentials and lands on the products page"
        report = {
            "suites": [
                {
                    "file": "ui/shopflow/login.spec.ts",
                    "title": "ui/shopflow/login.spec.ts",
                    "suites": [
                        {
                            "title": "ShopFlow login",
                            "specs": [
                                {
                                    "title": title,
                                    "tests": [{"projectName": "chromium", "results": [result]}],
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        return RunOutput(exit_code=1, report=report, stderr_tail="", duration_ms=10)


def _repo_state(settings: EngineConfig) -> WorkflowState:
    from agentic_qa.automation_repo.suite import listed_tests, manifest, repo_run_dir, wrapper
    from agentic_qa.state import RepoSuite

    folder = repo_run_dir(settings, "run1")
    shutil.copytree(REPO_DATA / "files", folder)
    (folder / "node_modules").mkdir()
    (folder / "fixtures").mkdir()
    (folder / "fixtures" / "index.orig.ts").write_text("export { test } from '@playwright/test';\n")
    (folder / "fixtures" / "index.ts").write_text(wrapper("index.orig"))  # as make_copy does
    (folder / "error-context.md").write_text(LOGIN_V2)
    (test,) = listed_tests(json.loads((REPO_DATA / "list.json").read_text()), "chromium")
    suite = RepoSuite(
        repo_url="u", repo_commit="a" * 40, project="chromium", tests=(test,),
        manifest=manifest(folder),
    )  # fmt: skip
    failing = TestOutcome(
        test_id=REPO_TEST,
        status="failed",
        duration_ms=5400,
        error="TimeoutError: locator.click: Timeout 5000ms exceeded.\n"
        "  - waiting for getByRole('button', { name: 'Login' })",
        error_location="pages/shopflow/login.page.ts:30",
        error_context="error-context.md",
        failure_url="http://127.0.0.1:1/login",
    )
    diagnosis = FailureDiagnosis(
        test_id=REPO_TEST, category="ui_drift", root_cause="r", confidence=0.9,
        signal="element_missing",
    )  # fmt: skip
    return WorkflowState(
        run_id="run1",
        story_id="repo-tests",
        story="s",
        entry="execution",
        repo_suite=suite,
        execution=ExecutionResult(outcomes=(failing,)),
        diagnoses=(diagnosis,),
    )


def test_a_repo_page_object_is_healed_in_the_copy_and_applied(settings: EngineConfig) -> None:
    from agentic_qa.agents.self_healing import apply_repo_patches
    from agentic_qa.automation_repo.suite import manifest, repo_run_dir

    state = _repo_state(settings)
    sign_in = "page.getByRole('button', { name: 'Sign in', exact: true })"
    runner = FakeRepoRunner({sign_in: 1})
    gated: list[list[str]] = []

    def gate(folder: Path, files: Sequence[str], s: EngineConfig) -> GateResult:
        gated.append(list(files))
        return PASSED

    node = make_self_healing_node(
        settings, _model(), get_prompt("self_healing").render(), run_repo=runner, gate_repo=gate
    )
    update = node(state)
    assert update["heal_failures"] == ()
    (patch,) = update["patches"]
    assert patch.element == "LoginPage.loginButton"
    assert patch.page_path == "pages/shopflow/login.page.ts"
    assert patch.diff.splitlines()[2:] == [
        "@@ -19 +19 @@",
        "-    this.loginButton = page.getByRole('button', { name: 'Login' });",
        "+    this.loginButton = page.getByRole('button', { name: 'Sign in', exact: true });",
    ]
    assert patch.affected_specs == ("tests/ui/shopflow/login.spec.ts",)
    assert patch.rerun == {REPO_TEST: "passed"}
    assert runner.stages == ["discover", "count", "patched"]
    assert gated == [["pages/shopflow/login.page.ts"]]
    folder = repo_run_dir(settings, "run1")
    assert "'Login'" in (folder / patch.page_path).read_text()  # the copy waits for approval

    suite = apply_repo_patches(folder, state.repo_suite, update["patches"])  # type: ignore[arg-type]
    assert (folder / patch.page_path).read_text() == patch.page_code
    assert suite.healed == ("pages/shopflow/login.page.ts",)
    assert suite.manifest == manifest(folder)  # run N+1 runs exactly the approved bytes
    with pytest.raises(SelfHealingError, match="changed since"):
        apply_repo_patches(folder, suite, update["patches"])  # applied twice: refused
