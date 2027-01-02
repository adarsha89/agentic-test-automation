from pathlib import Path

import pytest
from pydantic import SecretStr

from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.tools import mcp_servers as m
from tests.fakes import shop_users

TOKEN = "atl-token-123456"


def _jira() -> Settings:
    return Settings(
        jira_url="https://example.atlassian.net",
        jira_email="qa@example.com",
        jira_api_token=SecretStr(TOKEN),
        target_users=shop_users("s3cret-demo"),
        target_db_path=PROJECT_ROOT / "target_app" / ".data" / "shopflow.db",
    )


def test_the_reader_is_read_only_and_limited_to_the_project() -> None:
    env = m.jira_reader(_jira()).env or {}
    assert env["READ_ONLY_MODE"] == "true"
    assert set(env["ENABLED_TOOLS"].split(",")) == {"jira_get_issue", "jira_search"}
    assert env["JIRA_PROJECTS_FILTER"] == "KAN"
    assert env["TOOLSETS"]  # explicit, never the server's default


def test_the_writer_can_only_create_link_and_search() -> None:
    env = m.jira_writer(_jira()).env or {}
    assert set(env["ENABLED_TOOLS"].split(",")) == {
        "jira_create_issue",
        "jira_create_issue_link",
        "jira_search",
    }
    assert (
        not {"jira_transition_issue", "jira_update_issue", "jira_delete_issue"} & m.JIRA_WRITE_TOOLS
    )


def test_the_token_is_only_in_the_jira_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_SOMETHING_SECRET", "nope")
    s = _jira()
    reader, git, db = m.jira_reader(s), m.git_server(s), m.db_server(s)
    assert (reader.env or {})["JIRA_API_TOKEN"] == TOKEN
    assert TOKEN not in " ".join(reader.args)
    for params in (reader, git, db):
        env = params.env or {}
        assert not [k for k in env if k.startswith("APP_")]
        assert "s3cret-demo" not in env.values()
    assert TOKEN not in str(git.env) and TOKEN not in str(db.env)


def test_the_confluence_reader_reads_one_page_only_and_reuses_the_jira_login() -> None:
    s = Settings(
        jira_url="https://example.atlassian.net",
        jira_email="qa@example.com",
        jira_api_token=SecretStr(TOKEN),
        confluence_url="https://example.atlassian.net/wiki",
        confluence_spaces="QA,DOCS",
    )
    params = m.confluence_reader(s)
    env = params.env or {}
    assert params.args == ["--with", m.HTTPX2, m.MCP_ATLASSIAN]  # no authlib warning
    assert env["READ_ONLY_MODE"] == "true"
    assert env["ENABLED_TOOLS"] == "confluence_get_page"
    assert env["TOOLSETS"] == "confluence_pages"
    assert env["CONFLUENCE_URL"] == "https://example.atlassian.net/wiki"
    assert (env["CONFLUENCE_USERNAME"], env["CONFLUENCE_API_TOKEN"]) == ("qa@example.com", TOKEN)
    assert env["CONFLUENCE_SPACES_FILTER"] == "QA,DOCS"
    assert not [k for k in env if k.startswith(("JIRA_", "APP_"))]  # no Jira tools at all


def test_confluence_without_settings_is_a_config_error() -> None:
    with pytest.raises(m.IntegrationConfigError, match="APP_CONFLUENCE_URL"):
        m.confluence_reader(Settings(confluence_url="https://example.atlassian.net/wiki"))


def test_confluence_url_must_be_https() -> None:
    with pytest.raises(ValueError, match="APP_CONFLUENCE_URL must be https"):
        Settings(confluence_url="http://example.atlassian.net/wiki")


def test_jira_without_settings_is_a_config_error() -> None:
    with pytest.raises(m.IntegrationConfigError, match="APP_JIRA_URL"):
        m.jira_reader(Settings())


def test_jira_url_must_be_https() -> None:
    with pytest.raises(ValueError, match="https"):
        Settings(jira_url="http://example.atlassian.net")


def test_git_is_confined_to_the_test_repo_and_has_no_destructive_tools() -> None:
    s = Settings()
    params = m.git_server(s)
    assert params.args == [m.MCP_SERVER_GIT, "--repository", str(s.test_repo_dir)]
    clone = s.automation_repo_dir  # D93: --commit with an automation repo commits there
    assert m.git_server(s, clone).args == [m.MCP_SERVER_GIT, "--repository", str(clone)]
    assert not {"git_merge", "git_reset", "git_push", "git_clean"} & m.GIT_TOOLS
    assert m.GIT_REQUIRED <= m.GIT_TOOLS


def test_versions_are_pinned() -> None:
    assert m.MCP_ATLASSIAN == "mcp-atlassian==0.24.11"
    assert m.MCP_SERVER_GIT == "mcp-server-git==2026.12.5"


@pytest.mark.parametrize("path", ["/var/repo", "../outside"])
def test_the_test_repo_must_be_inside_the_sandbox(path: str) -> None:
    with pytest.raises(ValueError, match="APP_TEST_REPO_DIR must be inside"):
        Settings(test_repo_dir=Path(path))


def test_the_server_image_has_the_same_pins() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text()
    assert f"uv tool install {m.MCP_ATLASSIAN} --with {m.HTTPX2}" in dockerfile
