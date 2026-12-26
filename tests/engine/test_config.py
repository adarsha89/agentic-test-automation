"""EngineConfig: no environment access, one folder per run, your own app as the target."""

import json

import pytest
from pydantic import HttpUrl, SecretStr, ValidationError

from agentic_qa.config import Settings
from agentic_qa.engine.compose import RunRequest, render_prompts
from agentic_qa.engine.config import (
    MODEL_AGENTS,
    SANDBOX_ROOT,
    WRITE_AGENT,
    EngineConfig,
    TargetUser,
    origin,
)
from agentic_qa.execution.repo_runner import repo_env
from agentic_qa.execution.runner import run_env, target_env

ADMIN = TargetUser(name="admin", username="ann@shop.test", password=SecretStr("pw-admin"))


def external(**extra: object) -> EngineConfig:
    values: dict[str, object] = {
        "llm_provider": "ollama",
        "chat_model": "m",
        "target_kind": "external",
        "target_base_url": HttpUrl("https://shop.test"),
        "target_users": (ADMIN,),
    }
    return EngineConfig.model_validate(values | extra)


def test_the_engine_config_never_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_CHAT_MODEL", "from-env")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")
    monkeypatch.setenv("APP_JIRA_API_TOKEN", "server-token")
    config = EngineConfig(llm_provider="ollama", chat_model="given")
    assert config.chat_model == "given"
    assert config.anthropic_api_key is None and config.jira_api_token is None
    with pytest.raises(ValidationError):
        EngineConfig()  # type: ignore[call-arg]


def test_every_folder_of_a_run_is_its_own() -> None:
    config = EngineConfig(llm_provider="ollama", chat_model="m")
    folders = [
        *("sandbox_dir", "snapshots_dir", "repo_runs_dir", "test_repo_dir", "reports_dir"),
        *("mcp_output_dir", "automation_repo_dir", "automation_index_dir"),
    ]
    one = config.in_work_dir(SANDBOX_ROOT / "work" / "a")
    two = config.in_work_dir(SANDBOX_ROOT / "work" / "b")
    for name in folders:
        assert getattr(one, name).is_relative_to(SANDBOX_ROOT / "work" / "a")
        assert not getattr(two, name).is_relative_to(SANDBOX_ROOT / "work" / "a")
    for bad in (SANDBOX_ROOT, SANDBOX_ROOT / ".." / "src"):
        with pytest.raises(ValueError, match="must be inside"):
            config.in_work_dir(bad)


def test_shopflow_stays_on_this_machine_and_your_app_may_not() -> None:
    with pytest.raises(ValidationError, match="APP_TARGET_KIND=external"):
        Settings(target_base_url=HttpUrl("https://shop.test"))
    assert external().target_start_url == "https://shop.test/login"


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        ({"target_base_url": HttpUrl("https://shop.test/app")}, "no path"),
        ({"target_base_url": HttpUrl("https://u:p@shop.test")}, "user name or password"),
        ({"target_allowed_origins": ("https://cdn.test/x",)}, "scheme://host"),
        ({"target_users": (ADMIN, ADMIN)}, "own name"),
        ({"target_start_path": "login"}, "pattern"),
    ],
)
def test_an_unusable_target_is_refused(bad: dict[str, object], why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        external(**bad)


def test_a_validation_error_never_repeats_a_secret() -> None:
    with pytest.raises(ValidationError) as exc:
        EngineConfig.model_validate(
            {"llm_provider": "ollama", "chat_model": "m", "anthropic_api_key": ["sk-leak"]}
        )
    assert "sk-leak" not in str(exc.value)


def test_origins() -> None:
    assert origin("https://Shop.test:443/a?b") == "https://shop.test"
    assert origin("http://shop.test:8080") == "http://shop.test:8080"
    config = external(target_allowed_origins=("https://login.test", "https://shop.test"))
    assert config.target_origins == ("https://shop.test", "https://login.test")
    for bad in ("file:///etc/passwd", "shop.test", "javascript:alert(1)"):
        with pytest.raises(ValueError, match="not an http"):
            origin(bad)


def test_your_app_gets_its_url_and_users_and_shopflow_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agentic_qa.execution.runner.free_port", lambda: 8123)  # no socket
    assert target_env(Settings()) == {}
    env = target_env(external(browser_proxy="http://egress:3128"))
    assert env["E2E_BASE_URL"] == "https://shop.test"
    assert env["E2E_PROXY_SERVER"] == "http://egress:3128"
    assert json.loads(env["E2E_CREDENTIALS"]) == {
        "admin": {"username": "ann@shop.test", "password": "pw-admin"}
    }
    folder = SANDBOX_ROOT / "x"
    assert "E2E_BASE_URL" not in run_env(folder, folder / "r.json", Settings())


def test_a_team_repo_gets_the_variables_it_names() -> None:
    config = external(
        repo_test_env={"LOGIN_USER": "{{user:admin}}", "LOGIN_PASSWORD": "{{secret:admin}}"}
    )
    env = repo_env("https://shop.test", config)
    assert (env["LOGIN_USER"], env["LOGIN_PASSWORD"]) == ("ann@shop.test", "pw-admin")
    assert "SHOPFLOW_PASSWORD" not in env
    for bad in ("NODE_OPTIONS", "PATH", "lower", "A=B"):
        with pytest.raises(ValueError, match="not allowed"):
            repo_env("https://shop.test", external(repo_test_env={bad: "x"}))


def test_every_secret_is_listed_for_masking() -> None:
    config = external(jira_api_token=SecretStr("jira"), automation_repo_token=SecretStr("ghs"))
    assert {"pw-admin", "jira", "ghs"} <= set(config.secret_values())


# ---- the writing subgraph's own model ----------------------------------------------------------

LOCAL = {"llm_provider": "ollama", "chat_model": "small", "explore_subgraph": True}
CLAUDE = {"write_llm_provider": "anthropic", "write_chat_model": "claude-test"}


def test_the_writer_has_the_automation_agents_model_unless_it_gets_its_own() -> None:
    same = EngineConfig.model_validate(LOCAL)
    assert same.model_for(WRITE_AGENT) == same.model_for("automation") == ("ollama", "small")
    own = EngineConfig.model_validate(LOCAL | CLAUDE | {"anthropic_api_key": "k"})
    assert own.model_for(WRITE_AGENT) == ("anthropic", "claude-test")
    assert {own.model_for(a) for a in MODEL_AGENTS} == {("ollama", "small")}
    assert own.uses_explore_subgraph and not own.uses_ollama(WRITE_AGENT)
    prompts = render_prompts(own, RunRequest(run_id="r"))
    assert prompts["automation_write"].version_id.startswith("automation_write_hosted@")
    assert prompts["automation_explore"].version_id.startswith("automation_explore_scenario@")


@pytest.mark.parametrize(
    ("values", "why"),
    [
        ({"write_llm_provider": "ollama"}, "both"),
        ({"write_chat_model": "m"}, "both"),
        (CLAUDE, "APP_WRITE_LLM_PROVIDER=anthropic requires its API key"),
        (CLAUDE | {"anthropic_api_key": "k", "explore_subgraph": False}, "subgraph's model"),
    ],
)
def test_an_unusable_write_model_is_refused(values: dict[str, object], why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        EngineConfig.model_validate(LOCAL | values)


def test_the_terminal_reads_the_write_model_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_EXPLORE_SUBGRAPH", "true")
    monkeypatch.setenv("APP_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("APP_WRITE_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("APP_WRITE_CHAT_MODEL", "coder")
    assert Settings().model_for(WRITE_AGENT) == ("ollama", "coder")
