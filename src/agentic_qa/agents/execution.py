"""Execution Agent: run the approved specs, return structured results. No model (rule 1).

Test failures are data (ExecutionResult, routed to failure analysis). A run that produced no
results at all (ShopFlow didn't start, timeout, broken config) raises: it is not a test
result, and Step 9 must never "heal" a test that never ran (D28).
"""

from collections.abc import Callable
from pathlib import Path

from agentic_qa.automation.writer import run_dir
from agentic_qa.automation_repo.suite import SuiteError, repo_run_dir, verify_manifest
from agentic_qa.engine.config import EngineConfig
from agentic_qa.execution.repo_runner import run_repo_playwright
from agentic_qa.execution.report import ReportError, captured_pages, parse_report
from agentic_qa.execution.runner import ApprovalMismatch, RunOutput, run_playwright, verify_approved
from agentic_qa.graph import Node, Update
from agentic_qa.snapshots import store
from agentic_qa.state import ExecutionResult, NodeEvent, RepoSuite, WorkflowState

Runner = Callable[[Path, EngineConfig], RunOutput]
RepoRunner = Callable[[Path, EngineConfig, RepoSuite], RunOutput]


class ExecutionAgentError(RuntimeError):
    """No test results (D28), no approval, or approved files changed (D30)."""


def run_folder(settings: EngineConfig, state: WorkflowState) -> Path:
    """Where this run's tests are: the writer's folder, or the team repo's copy (D87)."""
    if state.repo_suite is not None:
        return repo_run_dir(settings, state.run_id)
    return run_dir(settings, state.run_id)


def make_execution_node(
    settings: EngineConfig,
    *,
    run: Runner = run_playwright,
    run_repo: RepoRunner = run_repo_playwright,
) -> Node:
    """`run` / `run_repo` are the seams for tests: no Node, no browser, no ShopFlow."""

    def execution(state: WorkflowState) -> Update:  # sync (D31): LangGraph uses a thread
        if not (state.script_approval and state.script_approval.approved):
            raise ExecutionAgentError("execution ran without an approval")
        folder = run_folder(settings, state)
        suite = state.repo_suite
        try:
            if suite is not None:
                verify_manifest(folder, suite.manifest)  # the approved copy (D89)
            else:
                verify_approved(folder, state.scripts, state.pages)
        except (ApprovalMismatch, SuiteError) as exc:
            raise ExecutionAgentError(str(exc)) from exc

        out = run(folder, settings) if suite is None else run_repo(folder, settings, suite)
        if out.report is None:
            raise ExecutionAgentError(
                f"Playwright produced no report (exit {out.exit_code}): {out.stderr_tail}"
            )
        try:
            outcomes = parse_report(out.report, folder, repo=suite)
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
        if settings.capture_snapshots:  # D85: the pages passing tests saw, by URL
            execution = store.execution_id(state.run_id)
            kept = store.save(settings.snapshots_dir, execution, captured_pages(out.report))
            detail += f" snapshots={kept}"
        return {
            "execution": result,
            "run_history": [result],  # Step 12: the report shows every run
            "events": [NodeEvent(node="execution", detail=detail)],
        }

    return execution
