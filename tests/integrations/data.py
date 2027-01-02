"""A failed run with one product bug (SC-2) and one drift (SC-1), as Step 11 sees it."""

from agentic_qa.config import PROJECT_ROOT
from agentic_qa.state import (
    ApprovalDecision,
    ExecutionResult,
    FailureDiagnosis,
    GeneratedScript,
    Scenario,
    TestOutcome,
    TestPlan,
    WorkflowState,
)

E2E_PASSWORD = "e2e-demo-password"

PLAN = TestPlan(
    story_id="KAN-7",
    scenarios=(
        Scenario(
            id="SC-1",
            title="Standard user logs in",
            kind="positive",
            criterion_ids=("AC-1",),
            steps=("log in as standard_user",),
            expected=("the products page shows",),
        ),
        Scenario(
            id="SC-2",
            title="Locked user sees an error",
            kind="negative",
            criterion_ids=("AC-2",),
            steps=("log in as locked_out_user",),
            expected=("an alert says the account is locked",),
        ),
    ),
)

FAILED = ExecutionResult(
    outcomes=(
        TestOutcome(test_id="SC-1", status="failed", duration_ms=5000, error="locator not found"),
        TestOutcome(
            test_id="SC-2",
            status="failed",
            duration_ms=900,
            error=f"expect(alert).toBeVisible() failed; typed {E2E_PASSWORD} at "
            f"{PROJECT_ROOT}/sandbox/x/sc-2.spec.ts",
            error_location="sc-2.spec.ts:9",
            trace="test-results/sc-2/trace.zip",
        ),
    ),
    exit_code=1,
)

GREEN = ExecutionResult(
    run_number=2,
    outcomes=(
        TestOutcome(test_id="SC-1", status="passed", duration_ms=800),
        TestOutcome(test_id="SC-2", status="passed", duration_ms=700),
    ),
)

BUG = FailureDiagnosis(
    test_id="SC-2",
    category="product_bug",
    root_cause="the locked user was logged in instead of seeing an error",
    confidence=0.9,
    evidence=("expect(alert).toBeVisible() failed",),
)
DRIFT = FailureDiagnosis(
    test_id="SC-1", category="ui_drift", root_cause="button renamed", confidence=0.9
)

SCRIPTS = (
    GeneratedScript(
        path="sc-1.spec.ts",
        scenario_ids=("SC-1",),
        code="test('SC-1: x', async ({ loginPage, credentials }) => {\n"
        "  await loginPage.login(credentials.standard.username, credentials.standard.password);\n"
        "});\n",
    ),
    GeneratedScript(
        path="sc-2.spec.ts",
        scenario_ids=("SC-2",),
        code="test('SC-2: y', async ({ loginPage, credentials }) => {\n"
        '  await loginPage.login("locked_out_user", credentials.locked.password);\n});\n',
    ),
)

APPROVED = ApprovalDecision(approved=True, reviewer="qa")


def state(**kw: object) -> WorkflowState:
    base: dict[str, object] = {
        "run_id": "0" * 32,
        "story_id": "KAN-7",
        "story": "As a user I can log in",
        "plan": PLAN,
        "scripts": SCRIPTS,
        "script_approval": APPROVED,
    }
    return WorkflowState.model_validate({**base, **kw})
