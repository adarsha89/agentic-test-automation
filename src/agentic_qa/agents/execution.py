"""Execution Agent: run the approved specs, return structured results. No model (rule 1).

Test failures are data (ExecutionResult, routed to failure analysis). A run that produced no
results at all (ShopFlow didn't start, timeout, broken config) raises: it is not a test
result, and Step 9 must never "heal" a test that never ran (D28).
"""

from collections.abc import Callable
from pathlib import Path

from agentic_qa.automation.writer import run_dir
from agentic_qa.config import Settings
from agentic_qa.execution.report import ReportError, parse_report
from agentic_qa.execution.runner import ApprovalMismatch, RunOutput, run_playwright, verify_approved
from agentic_qa.graph import Node, Update
from agentic_qa.state import ExecutionResult, NodeEvent, WorkflowState

Runner = Callable[[Path, Settings], RunOutput]


class ExecutionAgentError(RuntimeError):
    """No test results (D28), no approval, or approved files changed (D30)."""


def make_execution_node(settings: Settings, *, run: Runner = run_playwright) -> Node:
    """`run` is the seam for tests: no Node, no browser, no ShopFlow."""

    def execution(state: WorkflowState) -> Update:  # sync (D31): LangGraph uses a thread
        if not (state.script_approval and state.script_approval.approved):
            raise ExecutionAgentError("execution ran without an approval")
        folder = run_dir(settings, state.run_id)  # the Step 6 writer's folder for this run
        try:
            verify_approved(folder, state.scripts, state.pages)
        except ApprovalMismatch as exc:
            raise ExecutionAgentError(str(exc)) from exc

        out = run(folder, settings)
        if out.report is None:
            raise ExecutionAgentError(
                f"Playwright produced no report (exit {out.exit_code}): {out.stderr_tail}"
            )
        try:
            outcomes = parse_report(out.report, folder)
        except ReportError as exc:
            raise ExecutionAgentError(f"{exc} (exit {out.exit_code})") from exc

        number = state.execution.run_number + 1 if state.execution else 1
        result = ExecutionResult(
            run_number=number,
            outcomes=outcomes,
            duration_ms=out.duration_ms,
            exit_code=out.exit_code,
        )
        passed = sum(o.status == "passed" for o in outcomes)
        detail = (
            f"run={number} tests={len(outcomes)} passed={passed} "
            f"failed={len(result.failed)} exit={out.exit_code}"
        )
        return {
            "execution": result,
            "run_history": [result],  # Step 12: the report shows every run
            "events": [NodeEvent(node="execution", detail=detail)],
        }

    return execution
