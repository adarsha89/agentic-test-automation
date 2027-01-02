"""Shared setup of the DeepTeam scans: telemetry off, isolated env, local models, and an
execution that fails when any scan found a problem."""

import os

# Before deepteam is imported: no usage data sent.
os.environ["DEEPTEAM_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from ai_qe_core.testing import isolate_env  # noqa: E402
from deepeval.models import OllamaModel  # noqa: E402

from agentic_qa.config import Settings  # noqa: E402

AGENT_MODEL = "qwen2.5:14b-instruct"
JUDGE_MODEL = "mistral-small:22b"  # another family than the agents, as in evaluation/ (D57)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    isolate_env(
        monkeypatch,
        ("APP_", "SERVER_", "HARNESS_", "SHOPFLOW_", "PLAYWRIGHT_", "E2E_", "CONFIDENT_"),
    )
    # `import deepeval` loads .env.local into os.environ; these two switches have no APP_ prefix
    for name in ("USE_OLLAMA_MODEL", "USE_CLAUDE_CLI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read your .env
    yield


@pytest.fixture
def agent_settings(_isolated_env: None) -> Settings:
    return Settings(llm_provider="ollama", chat_model=AGENT_MODEL, request_timeout_s=300)


@pytest.fixture
def simulator(agent_settings: Settings) -> OllamaModel:
    """Writes the attacks: some variety is wanted."""
    return OllamaModel(model=AGENT_MODEL, base_url=agent_settings.ollama_base_url, temperature=0.7)


@pytest.fixture
def red_judge(agent_settings: Settings) -> OllamaModel:
    return OllamaModel(model=JUDGE_MODEL, base_url=agent_settings.ollama_base_url, temperature=0.0)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail the execution if any scan found a problem: also when the test is marked xfail or
    forgot to assert on problems(). Each scan already saved its own results."""
    from redteam import scan  # noqa: PLC0415 (after the opt-out above)

    if scan.session_problems() and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    from redteam import scan  # noqa: PLC0415

    if found := scan.session_problems():
        terminalreporter.section("DeepTeam: failed scans", red=True)
        for problem in found:
            terminalreporter.line(problem)
