"""Execution node with an injected runner: no Node, no browser, no ShopFlow."""

from pathlib import Path
from typing import Any

import pytest

from agentic_qa.agents.execution import ExecutionAgentError, make_execution_node
from agentic_qa.automation.writer import run_dir, write_scripts
from agentic_qa.config import Settings
from agentic_qa.engine.config import EngineConfig
from agentic_qa.execution.runner import RunOutput
from agentic_qa.state import ApprovalDecision, ExecutionResult, GeneratedScript, WorkflowState
from tests.data.generated_specs import GOOD_SC1
from tests.fakes import recorded_report

SCRIPT = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=GOOD_SC1)
APPROVED = ApprovalDecision(approved=True, reviewer="qa")
STATE = WorkflowState(
    run_id="run-1", story_id="KAN-1", story="x", scripts=(SCRIPT,), script_approval=APPROVED
)


class FakeRunner:
    def __init__(self, out: RunOutput) -> None:
        self.out = out
        self.folders: list[Path] = []

    def __call__(self, folder: Path, settings: EngineConfig) -> RunOutput:
        self.folders.append(folder)
        return self.out


@pytest.fixture
def folder(sandbox_settings: Settings) -> Path:
    path = run_dir(sandbox_settings, "run-1")
    write_scripts(path, [SCRIPT])
    return path


def _out(report: dict[str, Any] | None, exit_code: int = 1) -> RunOutput:
    return RunOutput(exit_code=exit_code, report=report, stderr_tail="tail", duration_ms=8000)


def test_failures_are_results(folder: Path, sandbox_settings: Settings) -> None:
    runner = FakeRunner(_out(recorded_report("one-pass-one-fail", folder)))

    update = make_execution_node(sandbox_settings, run=runner)(STATE)

    result: ExecutionResult = update["execution"]
    assert runner.folders == [folder]
    assert [(o.test_id, o.status) for o in result.outcomes] == [
        ("SC-1", "passed"),
        ("SC-2", "failed"),
    ]
    assert [o.test_id for o in result.failed] == ["SC-2"]
    assert (result.run_number, result.exit_code, result.duration_ms) == (1, 1, 8000)
    assert update["events"][0].detail == "run=1 tests=2 passed=1 failed=1 exit=1"


def test_a_rerun_counts_up(folder: Path, sandbox_settings: Settings) -> None:
    runner = FakeRunner(_out(recorded_report("one-pass-one-fail", folder)))
    first = make_execution_node(sandbox_settings, run=runner)(STATE)["execution"]
    second = make_execution_node(sandbox_settings, run=runner)(
        STATE.model_copy(update={"execution": first})
    )["execution"]
    assert second.run_number == 2


def test_a_run_without_results_raises(folder: Path, sandbox_settings: Settings) -> None:
    runner = FakeRunner(_out(recorded_report("server-did-not-start", folder)))
    with pytest.raises(ExecutionAgentError, match=r"webServer was not able to start.*\(exit 1\)"):
        make_execution_node(sandbox_settings, run=runner)(STATE)


def test_no_report_raises_with_stderr(folder: Path, sandbox_settings: Settings) -> None:
    runner = FakeRunner(_out(None, exit_code=124))
    with pytest.raises(ExecutionAgentError, match=r"no report \(exit 124\): tail"):
        make_execution_node(sandbox_settings, run=runner)(STATE)


@pytest.mark.parametrize(
    "approval", [None, ApprovalDecision(approved=False, reviewer="qa")], ids=["none", "rejected"]
)
def test_never_runs_without_approval(
    folder: Path, sandbox_settings: Settings, approval: ApprovalDecision | None
) -> None:
    runner = FakeRunner(_out(None))
    with pytest.raises(ExecutionAgentError, match="without an approval"):
        make_execution_node(sandbox_settings, run=runner)(
            STATE.model_copy(update={"script_approval": approval})
        )
    assert runner.folders == []


def test_a_file_changed_after_approval_never_runs(folder: Path, sandbox_settings: Settings) -> None:
    (folder / "sc-1.spec.ts").write_text(GOOD_SC1 + "// edited after approval\n")
    runner = FakeRunner(_out(None))
    with pytest.raises(ExecutionAgentError, match="changed after approval"):
        make_execution_node(sandbox_settings, run=runner)(STATE)
    assert runner.folders == []
