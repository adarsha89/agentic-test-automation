import uuid

import pytest
from pydantic import ValidationError

from agentic_qa.config import Settings
from agentic_qa.engine.compose import render_prompt
from agentic_qa_server.schemas import WorkspaceConfig
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.config import engine_config


@pytest.mark.parametrize(
    ("env", "seconds"),
    [
        ({}, 10_800),  # Ollama is the default provider
        ({"SERVER_LLM_PROVIDER": "ollama"}, 10_800),
        ({"SERVER_LLM_PROVIDER": "anthropic"}, 3600),
        ({"SERVER_LLM_PROVIDER": "openai"}, 3600),
        ({"SERVER_LLM_PROVIDER": "ollama", "SERVER_RUN_TIMEOUT_S": ""}, 10_800),  # compose.yaml
        ({"SERVER_LLM_PROVIDER": "ollama", "SERVER_RUN_TIMEOUT_S": "600"}, 600),
        ({"SERVER_LLM_PROVIDER": "openai", "SERVER_RUN_TIMEOUT_S": "7200"}, 7200),
    ],
)
def test_a_local_model_gets_more_time(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], seconds: int
) -> None:
    for name in ("SERVER_LLM_PROVIDER", "SERVER_RUN_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SERVER_DATABASE_URL", "postgresql://x")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert ServerSettings().run_timeout_s == seconds


@pytest.mark.parametrize(("value", "limit"), [(None, "4"), ("", "4"), ("2", "2"), ("20", "20")])
def test_the_test_case_limit_reaches_the_prompt(
    monkeypatch: pytest.MonkeyPatch, value: str | None, limit: str
) -> None:
    monkeypatch.setenv("SERVER_DATABASE_URL", "postgresql://x")
    monkeypatch.delenv("SERVER_DEFAULT_SCENARIOS", raising=False)
    if value is not None:
        monkeypatch.setenv("SERVER_DEFAULT_SCENARIOS", value)
    config = engine_config(ServerSettings(), WorkspaceConfig(), {}, run_id=uuid.uuid4())
    for ollama in (True, False):
        prompt = render_prompt("test_design", {}, ollama=ollama, config=config)
        assert prompt.values["max_scenarios"] == limit


@pytest.mark.parametrize("value", ["0", "21", "many"])
def test_a_limit_outside_1_to_20_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("SERVER_DATABASE_URL", "postgresql://x")
    monkeypatch.setenv("SERVER_MAX_SCENARIOS", value)
    with pytest.raises(ValidationError, match="max_scenarios"):
        ServerSettings()


def test_the_terminal_has_its_own_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_MAX_SCENARIOS", "3")
    config = Settings()
    assert (
        render_prompt("test_design", {}, ollama=True, config=config).values["max_scenarios"] == "3"
    )
    given = render_prompt("test_design", {"max_scenarios": "5"}, ollama=True, config=config)
    assert given.values["max_scenarios"] == "5"  # --prompt-var wins


@pytest.mark.parametrize(
    ("asked", "limit", "used"),
    [(None, "", 4), (2, "", 2), (9, "", 9), (20, "", 20), (9, "6", 6), (None, "3", 3)],
)
def test_a_run_says_how_many_test_cases_up_to_the_limit(
    monkeypatch: pytest.MonkeyPatch, asked: int | None, limit: str, used: int
) -> None:
    """9 of 6: the server's limit was lowered after the run was started."""
    monkeypatch.setenv("SERVER_DATABASE_URL", "postgresql://x")
    monkeypatch.setenv("SERVER_MAX_SCENARIOS", limit)
    config = engine_config(
        ServerSettings(), WorkspaceConfig(), {}, run_id=uuid.uuid4(), max_scenarios=asked
    )
    assert config.max_scenarios == used


def test_the_writers_answer_limit_reaches_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVER_DATABASE_URL", "postgresql://x")
    config = engine_config(ServerSettings(), WorkspaceConfig(), {}, run_id=uuid.uuid4())
    assert (config.ollama_num_predict, config.ollama_write_num_predict) == (4000, 10_000)
    assert config.ollama_plan_num_predict == 8000
    assert config.ollama_num_ctx == 20_480
