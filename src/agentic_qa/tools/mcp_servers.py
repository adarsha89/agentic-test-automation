"""How each Step 11 MCP server is started: pinned versions, minimal env, restriction flags.

Every server is its own process (`uvx <pkg>==<pin>` or `python -m`), never imported: the
three need different `mcp` majors (mcp-server-git: >=2.3, mcp-atlassian: <2, our client 1.30).
The env is built here, from nothing: the Jira token goes into the Jira server's env only;
no APP_* value, no model key reaches any server.
"""

import sys
from pathlib import Path

from mcp import StdioServerParameters

from agentic_qa.engine.config import PROJECT_ROOT, EngineConfig
from agentic_qa.engine.env import base_env

# At least 0.24.11: Confluence Cloud answers 410 to the v1 API that older ones use with a token.
MCP_ATLASSIAN = "mcp-atlassian==0.24.11"
# Installed next to it (uvx --with): authlib, imported by fastmcp's unused OAuth proxy, falls
# back to the deprecated httpx without it and prints an AuthlibDeprecationWarning on every
# start. authlib turns its warnings on itself (simplefilter "always"), so PYTHONWARNINGS
# can't hide it. Checked 2026-12-11: authlib 1.9.11, httpx2 2.18.1.
HTTPX2 = "httpx2==2.18.1"
ATLASSIAN_ARGS = ["--with", HTTPX2, MCP_ATLASSIAN]
MCP_SERVER_GIT = "mcp-server-git==2026.12.5"

# D61: the reader can only read; the writer can only create (and link) issues.
JIRA_READ_TOOLS = frozenset({"jira_get_issue", "jira_search"})
JIRA_WRITE_TOOLS = frozenset({"jira_create_issue", "jira_create_issue_link", "jira_search"})
# Story sources: one page by id. No search (the human names the page), no write tool listed.
CONFLUENCE_READ_TOOLS = frozenset({"confluence_get_page"})
# D62: no git_merge, git_reset, git_diff against other refs; the server has no push at all.
GIT_TOOLS = frozenset(
    {"git_status", "git_create_branch", "git_checkout", "git_add", "git_commit", "git_log"}
)
GIT_REQUIRED = frozenset({"git_create_branch", "git_checkout", "git_add", "git_commit"})
# D63: the whole tool list of our own server; it has nothing else.
DB_TOOLS = frozenset({"user_exists", "product_by_name"})


class IntegrationConfigError(RuntimeError):
    """An integration was asked for but its settings are missing."""


def _base_env() -> dict[str, str]:
    return base_env(proxy=True)


def _jira_env(s: EngineConfig) -> dict[str, str]:
    if not s.jira_configured or s.jira_api_token is None:
        raise IntegrationConfigError(
            "Jira needs APP_JIRA_URL, APP_JIRA_EMAIL and APP_JIRA_API_TOKEN in .env"
        )
    return {
        **_base_env(),
        "JIRA_URL": str(s.jira_url).rstrip("/"),
        "JIRA_USERNAME": s.jira_email,
        "JIRA_API_TOKEN": s.jira_api_token.get_secret_value(),
        "JIRA_PROJECTS_FILTER": s.jira_project,
        "TOOLSETS": "jira_issues,jira_links",  # explicit: the docs disagree on the default
    }


def _atlassian(s: EngineConfig, env: dict[str, str]) -> StdioServerParameters:
    """uvx fetches the pin; a server image has it installed (atlassian_server = its path)."""
    if s.atlassian_server:
        return StdioServerParameters(command=s.atlassian_server, args=[], env=env)
    return StdioServerParameters(command="uvx", args=list(ATLASSIAN_ARGS), env=env)


def jira_reader(s: EngineConfig) -> StdioServerParameters:
    env = {**_jira_env(s), "READ_ONLY_MODE": "true", "ENABLED_TOOLS": ",".join(JIRA_READ_TOOLS)}
    return _atlassian(s, env)


def jira_writer(s: EngineConfig) -> StdioServerParameters:
    """Started ONLY inside file_defects, after a human approved the drafts."""
    env = {**_jira_env(s), "READ_ONLY_MODE": "false", "ENABLED_TOOLS": ",".join(JIRA_WRITE_TOOLS)}
    return _atlassian(s, env)


def confluence_reader(s: EngineConfig) -> StdioServerParameters:
    """The same pinned mcp-atlassian, Confluence only (no JIRA_URL: no Jira tools), read-only.
    Checked in 0.24.8: tools mount as `confluence_<name>`; ENABLED_TOOLS, toolsets and
    READ_ONLY_MODE are enforced at listing AND call time (servers/main.py)."""
    auth = s.confluence_auth()
    if auth is None or s.confluence_url is None:
        raise IntegrationConfigError(
            "Confluence needs APP_CONFLUENCE_URL plus an Atlassian email and API token "
            "(APP_CONFLUENCE_EMAIL / APP_CONFLUENCE_API_TOKEN, or the APP_JIRA_* ones) in .env"
        )
    email, token = auth
    env = {
        **_base_env(),
        "CONFLUENCE_URL": str(s.confluence_url).rstrip("/"),
        "CONFLUENCE_USERNAME": email,
        "CONFLUENCE_API_TOKEN": token.get_secret_value(),
        "TOOLSETS": "confluence_pages",
        "READ_ONLY_MODE": "true",
        "ENABLED_TOOLS": ",".join(sorted(CONFLUENCE_READ_TOOLS)),
    }
    if s.confluence_spaces:  # the server's own filter; code checks the page's space too
        env["CONFLUENCE_SPACES_FILTER"] = s.confluence_spaces
    return _atlassian(s, env)


def git_server(s: EngineConfig, repo: Path | None = None) -> StdioServerParameters:
    """repo: the automation repo clone (D93); default the sandbox test repo (D62)."""
    return StdioServerParameters(
        command="uvx",
        args=[MCP_SERVER_GIT, "--repository", str(repo or s.test_repo_dir)],
        env=_base_env(),
    )


def db_server(s: EngineConfig) -> StdioServerParameters:
    """Our own read-only server, run by this venv's Python."""
    if s.target_db_path is None:
        raise IntegrationConfigError("--db-facts needs APP_TARGET_DB_PATH, the app's database file")
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentic_qa.tools.shopflow_db_server", str(s.target_db_path)],
        env=_base_env(),
        cwd=str(PROJECT_ROOT),
    )
