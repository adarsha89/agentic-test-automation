"""Shared setup of the DeepEval suite: isolated env, no telemetry, no cloud, a local judge."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from ai_qe_core.testing import isolate_env

from agentic_qa.config import Settings

# D57: the judge is another model family than the agents (qwen2.5): a model grading its
# own output is biased toward it. Local, free, and nothing leaves the machine.
JUDGE_MODEL = "mistral-small:22b"

# DeepEval saves its own runs (evaluate(), `deepeval test run` with assert_test) here too, next
# to the ones judge.save_test_run() writes. Absolute: the same folder from any directory.
RESULTS_FOLDER = str(Path(__file__).resolve().parent.parent / "eval-results")
os.environ["DEEPEVAL_RESULTS_FOLDER"] = RESULTS_FOLDER  # `deepeval test run` saves after pytest


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    isolate_env(
        monkeypatch,
        ("APP_", "SERVER_", "SHOPFLOW_", "PLAYWRIGHT_", "E2E_", "DEEPEVAL_", "CONFIDENT_"),
    )
    # `import deepeval` loads .env.local into os.environ; these two switches have no APP_ prefix
    for name in ("USE_OLLAMA_MODEL", "USE_CLAUDE_CLI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # no usage data sent
    monkeypatch.setenv("DEEPEVAL_RESULTS_FOLDER", RESULTS_FOLDER)  # isolate_env removed it
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read your .env
    yield


@pytest.fixture
def agent_settings(_isolated_env: None) -> Settings:
    """Built after the isolation, with the model named here: every run tests the same one."""
    return Settings(llm_provider="ollama", chat_model="qwen2.5:14b-instruct", request_timeout_s=300)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Save this execution's results, then fail it if any evaluation failed: also when the
    test is marked xfail or forgot to assert on measure()."""
    from evaluation import judge  # noqa: PLC0415 (judge imports this module)

    judge.write_report(JUDGE_MODEL)
    judge.save_test_run()
    if judge.failed_cases() and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    from evaluation import judge  # noqa: PLC0415

    if failed := judge.failed_cases():
        terminalreporter.section("DeepEval: failed evaluations", red=True)
        for name in failed:
            terminalreporter.line(name)
