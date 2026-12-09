"""Shared setup of the DeepEval suite: isolated env, no telemetry, no cloud, a local judge."""

from collections.abc import Iterator

import pytest
from ai_qe_core.testing import isolate_env

from agentic_qa.config import Settings

# D57: the judge is another model family than the agents (qwen2.5): a model grading its
# own output is biased toward it. Local, free, and nothing leaves the machine.
JUDGE_MODEL = "mistral-small:22b"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    isolate_env(
        monkeypatch, ("APP_", "SHOPFLOW_", "PLAYWRIGHT_", "E2E_", "DEEPEVAL_", "CONFIDENT_")
    )
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # no usage data sent
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read your .env
    yield


@pytest.fixture(scope="session")
def agent_settings() -> Settings:
    return Settings(request_timeout_s=300)


@pytest.fixture(scope="session", autouse=True)
def _report() -> Iterator[None]:
    yield
    from evaluation.judge import write_report  # noqa: PLC0415 (after all tests ran)

    write_report(JUDGE_MODEL)
