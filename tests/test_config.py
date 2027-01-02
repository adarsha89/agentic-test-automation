from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_qa.config import MODEL_AGENTS, PROJECT_ROOT, SANDBOX_ROOT, Settings, get_settings


def test_defaults() -> None:
    s = Settings()
    assert s.llm_provider == "ollama"
    assert s.chat_model == "qwen2.5:14b-instruct"
    assert str(s.target_base_url) == "http://127.0.0.1:8000/"
    assert s.sandbox_dir == (SANDBOX_ROOT / "generated_tests").resolve()
    assert s.max_heal_rounds == 1
    assert s.graph_recursion_limit == 40


def test_empty_values_mean_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # A copied .env.example has `APP_X=` lines: env_ignore_empty turns them into defaults.
    monkeypatch.setenv("APP_TARGET_BASE_URL", "")
    assert str(Settings().target_base_url).startswith("http://")


@pytest.mark.parametrize("name", ["APP_LLM_PROVIDER", "APP_CHAT_MODEL"])
@pytest.mark.parametrize("value", [None, ""])
def test_provider_and_model_are_required_and_never_empty(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError, match=name.removeprefix("APP_").lower()):
        Settings()


def test_by_default_every_agent_uses_the_main_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    s = Settings()
    assert {s.model_for(a) for a in MODEL_AGENTS} == {("anthropic", "claude-sonnet-5-5")}
    assert not any(s.uses_ollama(a) for a in MODEL_AGENTS)


@pytest.mark.parametrize("alias", ["USE_OLLAMA_MODEL", "APP_USE_OLLAMA_MODEL"])
def test_use_ollama_model_puts_every_agent_but_automation_on_ollama(
    monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv(alias, "true")
    monkeypatch.setenv("APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA_IS_USED", "llama3.1:8b")
    s = Settings()
    assert s.model_for("automation") == ("anthropic", "claude-sonnet-5-5")
    assert not s.uses_ollama("automation")
    for agent in set(MODEL_AGENTS) - {"automation"}:
        assert s.model_for(agent) == ("ollama", "llama3.1:8b")
        assert s.uses_ollama(agent)


def test_use_ollama_model_needs_its_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_OLLAMA_MODEL", "true")
    with pytest.raises(ValidationError, match="APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA"):
        Settings()


def test_an_unknown_agent_has_no_model() -> None:
    with pytest.raises(ValueError, match="unknown agent"):
        Settings().model_for("planner")


def test_env_values_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_TARGET_BASE_URL", "http://127.0.0.1:9123")
    monkeypatch.setenv("APP_MAX_HEAL_ROUNDS", "3")
    monkeypatch.setenv("APP_CHAT_MODEL", "llama3.1:8b")
    s = Settings()
    assert s.target_base_url.port == 9123
    assert s.max_heal_rounds == 3
    assert s.chat_model == "llama3.1:8b"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://example.com",
        "http://localhost:8000",
        "https://127.0.0.1:8000",
        "http://10.0.0.5:8000",
    ],
)
def test_a_throwaway_target_must_be_loopback(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("APP_TARGET_THROWAWAY", "true")
    monkeypatch.setenv("APP_TARGET_BASE_URL", url)
    with pytest.raises(ValidationError, match="127.0.0.1"):
        Settings()


@pytest.mark.parametrize("path", ["../../etc", "/etc/generated", "sandbox/../src"])
def test_sandbox_cannot_escape(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    monkeypatch.setenv("APP_SANDBOX_DIR", path)
    with pytest.raises(ValidationError, match="APP_SANDBOX_DIR"):
        Settings()


def test_sandbox_subfolder_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    inside = SANDBOX_ROOT / "generated_tests" / "run-1"
    monkeypatch.setenv("APP_SANDBOX_DIR", str(inside))
    assert Settings().sandbox_dir == inside.resolve()


def test_sandbox_symlink_out_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # A path that *looks* inside the sandbox but resolves outside it.
    link = SANDBOX_ROOT / "escape-link-for-test"
    link.symlink_to(tmp_path, target_is_directory=True)
    try:
        monkeypatch.setenv("APP_SANDBOX_DIR", str(link))
        with pytest.raises(ValidationError, match="APP_SANDBOX_DIR"):
            Settings()
    finally:
        link.unlink()


@pytest.mark.parametrize("value", ["-1", "4", "9"])
def test_heal_rounds_bounded(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("APP_MAX_HEAL_ROUNDS", value)
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("value", ["-1", "4"])
def test_clarification_rounds_bounded(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("APP_MAX_CLARIFICATION_ROUNDS", value)
    with pytest.raises(ValidationError):
        Settings()


def test_clarification_rounds_default_and_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().max_clarification_rounds == 1
    monkeypatch.setenv("APP_MAX_CLARIFICATION_ROUNDS", "0")
    assert Settings().max_clarification_rounds == 0


def test_anthropic_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    with pytest.raises(ValidationError, match="API key"):
        Settings()


def test_anthropic_key_from_standard_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    s = Settings()
    assert s.anthropic_api_key is not None
    assert "sk-test" not in repr(s)


def test_settings_are_frozen() -> None:
    s = Settings()
    with pytest.raises(ValidationError):
        s.max_heal_rounds = 3  # type: ignore[misc]  # mypy agrees: that is the point


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


# ---- Step 7: the run's ShopFlow switches come from settings only --------------------------


@pytest.mark.parametrize("bugs", ["", "tax_rounding", "tax_rounding,stale_cart"])
def test_target_bugs_accepts_a_csv_of_names(bugs: str) -> None:
    assert Settings(target_bugs=bugs).target_bugs == bugs


@pytest.mark.parametrize("bugs", ["tax rounding", "a;rm -rf", ",a", "a,", "A"])
def test_target_bugs_rejects_anything_else(bugs: str) -> None:
    with pytest.raises(ValidationError):
        Settings(target_bugs=bugs)


def test_target_ui_variant_is_v1_or_v2() -> None:
    assert Settings().target_ui_variant == "v1"
    with pytest.raises(ValidationError):
        Settings(target_ui_variant="v3")


def test_env_local_overrides_env_and_empty_values_do_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_qa.config import ENV_FILES, PROJECT_ROOT

    assert ENV_FILES == (PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local")  # order = priority
    env, local = tmp_path / ".env", tmp_path / ".env.local"
    env.write_text("APP_JIRA_PROJECT=KAN\nAPP_CONFLUENCE_SPACES=QA\nAPP_MAX_HEALS=3\n")
    local.write_text("APP_JIRA_PROJECT=DEV\nAPP_CONFLUENCE_SPACES=\n")
    monkeypatch.setitem(Settings.model_config, "env_file", (env, local))
    s = Settings()
    assert s.jira_project == "DEV"  # .env.local wins
    assert s.confluence_spaces == "QA"  # an empty local value doesn't erase .env's
    assert s.max_heals == 3  # only in .env
    monkeypatch.setenv("APP_JIRA_PROJECT", "OPS")
    assert Settings().jira_project == "OPS"  # the real environment beats both files


def test_knowledge_is_off_by_default_and_has_no_index() -> None:
    s = Settings()
    assert s.knowledge_backend == "none"
    assert s.knowledge_chroma_dir is None
    assert s.knowledge_sources_file is None
    assert s.knowledge_embedding_id == "ollama:nomic-embed-text"
    assert s.knowledge_access_levels == ("public", "internal")


def test_the_app_map_must_exist(tmp_path: Path) -> None:
    file = tmp_path / "app_map.md"
    with pytest.raises(ValidationError, match="missing or empty"):
        Settings(target_map_file=file)
    file.write_text("\n")  # what a failed `app-knowledge map > file` leaves
    with pytest.raises(ValidationError, match="missing or empty"):
        Settings(target_map_file=file)
    file.write_text("Page cart.html: /cart")
    assert Settings(target_map_file=file).target_map_file == file.resolve()


def test_a_relative_knowledge_dir_is_from_the_project_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_KNOWLEDGE_BACKEND", "chroma")
    monkeypatch.setenv("APP_KNOWLEDGE_CHROMA_DIR", "../ai-knowledge-assistant/.chroma")
    s = Settings()
    assert s.knowledge_chroma_dir == (PROJECT_ROOT.parent / "ai-knowledge-assistant" / ".chroma")
    monkeypatch.setenv("APP_KNOWLEDGE_BACKEND", "pinecone")
    with pytest.raises(ValidationError):
        Settings()


def test_change_plan_details_limit_comes_from_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().automation_max_details == 2000
    monkeypatch.setenv("APP_AUTOMATION_MAX_DETAILS", "4000")
    assert Settings().automation_max_details == 4000
    for bad in ("199", "10001"):  # below a useful note / above state.DETAILS_CEILING
        monkeypatch.setenv("APP_AUTOMATION_MAX_DETAILS", bad)
        with pytest.raises(ValidationError, match="automation_max_details"):
            Settings()
