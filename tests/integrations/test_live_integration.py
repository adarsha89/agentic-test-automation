"""Step 11 against the REAL servers (-m integration). Run them yourself:

    uv run pytest -m integration tests/integrations -s

- Git: `uvx mcp-server-git==2026.12.5` on a throwaway repo inside sandbox/pytest (network
  for the first uvx download only). Checks that our mcp 1.30 client can talk to it at all.
Your values come from .env and .env.local (the local file wins):
- Jira read: needs APP_JIRA_URL / APP_JIRA_EMAIL / APP_JIRA_API_TOKEN; reads
  APP_JIRA_IT_STORY (default KAN-1) with the READ-ONLY server.
- Confluence read: needs APP_CONFLUENCE_URL (+ the Jira or Confluence email/token) and
  APP_CONFLUENCE_IT_PAGE (a page id); reads it with the READ-ONLY server.
- Jira write: only with APP_JIRA_WRITE_IT=1 as well: creates ONE real Bug in your
  project (labelled agentic-qa + a fingerprint; a second run finds it instead of creating).
"""

import hashlib
import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import dotenv_values

from agentic_qa.config import ENV_FILES, SANDBOX_ROOT, Settings
from agentic_qa.integrations.confluence import fetch_page
from agentic_qa.integrations.git import (
    _git,
    approved_files,
    commit_draft,
    commit_tests,
    commit_written,
    ensure_repo,
)
from agentic_qa.integrations.jira import fetch_story, file_defect
from agentic_qa.state import CommitDraft, CommitFile, DefectDraft
from agentic_qa.tools import mcp_servers
from agentic_qa.tools.mcp_client import ToolBoundaryError, ToolCallError, open_tools
from tests.integrations.data import GREEN, state

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.fixture
def repo() -> Iterator[Path]:
    root = SANDBOX_ROOT / "pytest" / uuid.uuid4().hex[:12]
    try:
        yield root / "test-repo"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _real_env() -> dict[str, str]:
    """Your .env + .env.local, the local file winning (the autouse fixture hides both from
    Settings()): Jira and Confluence values only."""
    merged: dict[str, str] = {}
    for path in ENV_FILES:
        merged |= {k: v for k, v in dotenv_values(path).items() if v}
    prefixes = ("APP_JIRA", "APP_CONFLUENCE")
    return {k: v for k, v in merged.items() if k.startswith(prefixes)}


def _jira_settings() -> Settings:
    env = _real_env()
    s = Settings(
        jira_url=env.get("APP_JIRA_URL"),
        jira_email=env.get("APP_JIRA_EMAIL", ""),
        jira_api_token=env.get("APP_JIRA_API_TOKEN"),
        jira_project=env.get("APP_JIRA_PROJECT", "KAN"),
    )
    if not s.jira_configured:
        pytest.skip("APP_JIRA_URL / APP_JIRA_EMAIL / APP_JIRA_API_TOKEN not in .env")
    return s


@pytest.mark.skipif(shutil.which("uvx") is None, reason="uvx not installed")
async def test_git_server_commits_on_a_branch_and_offers_no_push(repo: Path) -> None:
    settings = Settings(test_repo_dir=repo)
    ensure_repo(repo)
    s = state(execution=GREEN)
    draft = commit_draft(s)
    assert draft is not None
    async with open_tools(
        mcp_servers.git_server(settings),
        allowed=mcp_servers.GIT_TOOLS,
        required=mcp_servers.GIT_REQUIRED,
        timeout_s=120,
    ) as git:
        print("offered beyond the allow-list:", sorted(git.extra_offered))
        assert not {t for t in git.extra_offered if "push" in t}
        result = await commit_tests(git, repo, draft, approved_files(s))
        with pytest.raises(ToolBoundaryError):
            await git.call("git_reset", {"repo_path": str(repo)})
        log = await git.call("git_log", {"repo_path": str(repo), "max_count": 2})
    assert result.files == tuple(f.path for f in draft.files)
    assert "agentic-qa" in log


@pytest.mark.skipif(shutil.which("uvx") is None, reason="uvx not installed")
async def test_git_server_commits_written_files_on_the_clones_branch(repo: Path) -> None:
    """D93: the files apply_repo_changes left on a branch of the clone are committed there."""
    ensure_repo(repo)  # stands in for the clone: a repo with a base commit
    branch = "agentic-qa/kan-7-00000000"
    _git(repo, "checkout", "-q", "-b", branch)
    text = "test('a', () => {});\n"
    (repo / "tests").mkdir()
    (repo / "tests" / "a.spec.ts").write_text(text, encoding="utf-8")
    draft = CommitDraft(
        target="automation_repo",
        branch=branch,
        message="agentic-qa: KAN-7 tests (1 files)",
        files=(
            CommitFile(path="tests/a.spec.ts", sha256=hashlib.sha256(text.encode()).hexdigest()),
        ),
    )
    async with open_tools(
        mcp_servers.git_server(Settings(), repo),
        allowed=mcp_servers.GIT_TOOLS,
        required=mcp_servers.GIT_REQUIRED,
        timeout_s=120,
    ) as git:
        result = await commit_written(git, repo, draft)
        log = await git.call("git_log", {"repo_path": str(repo), "max_count": 1})
        status = await git.call("git_status", {"repo_path": str(repo)})
    assert result.files == ("tests/a.spec.ts",)
    assert "agentic-qa: KAN-7 tests" in log
    assert branch in status and "a.spec.ts" not in status


async def test_jira_story_is_read_read_only() -> None:
    settings = _jira_settings()
    key = _real_env().get("APP_JIRA_IT_STORY", "KAN-1")
    async with open_tools(
        mcp_servers.jira_reader(settings),
        allowed=mcp_servers.JIRA_READ_TOOLS,
        required=frozenset({"jira_get_issue"}),
        timeout_s=120,
    ) as reader:
        print("offered beyond the allow-list:", sorted(reader.extra_offered))
        story = await fetch_story(reader, key)
        assert story.text.strip()
        assert story.source.created and story.source.updated  # Jira always has both
        # the server's own read-only mode is the second layer: ask it directly to write
        reader.allowed = reader.allowed | {"jira_create_issue"}  # bypass OUR layer on purpose
        if "jira_create_issue" in reader.extra_offered:
            with pytest.raises(ToolCallError):
                await reader.call(
                    "jira_create_issue",
                    {"project_key": settings.jira_project, "summary": "x", "issue_type": "Bug"},
                )


async def test_jira_defect_is_filed_once() -> None:
    settings = _jira_settings()
    if os.environ.get("APP_JIRA_WRITE_IT") != "1" and _real_env().get("APP_JIRA_WRITE_IT") != "1":
        pytest.skip("APP_JIRA_WRITE_IT=1 not set: this creates a real Jira issue")
    draft = DefectDraft(
        test_id="SC-0",
        story_key=_real_env().get("APP_JIRA_IT_STORY", "KAN-1"),
        summary="[agentic-qa] integration test defect (safe to close)",
        description="Created by tests/integrations/test_live_integration.py.",
        fingerprint="aqa-0000c0de",
    )
    async with open_tools(
        mcp_servers.jira_writer(settings),
        allowed=mcp_servers.JIRA_WRITE_TOOLS,
        required=frozenset({"jira_create_issue", "jira_search"}),
        timeout_s=120,
    ) as writer:
        first = await file_defect(writer, draft, settings.jira_project)
        again = await file_defect(writer, draft, settings.jira_project)
    print("filed:", first.key, "created:", first.created)
    assert again.key == first.key and again.created is False


async def test_confluence_page_is_read_read_only() -> None:
    env = _real_env()
    s = Settings(
        jira_email=env.get("APP_JIRA_EMAIL", ""),
        jira_api_token=env.get("APP_JIRA_API_TOKEN"),
        confluence_url=env.get("APP_CONFLUENCE_URL"),
        confluence_email=env.get("APP_CONFLUENCE_EMAIL", ""),
        confluence_api_token=env.get("APP_CONFLUENCE_API_TOKEN"),
        confluence_spaces=env.get("APP_CONFLUENCE_SPACES", ""),
    )
    page = env.get("APP_CONFLUENCE_IT_PAGE")
    if s.confluence_auth() is None or not page:
        pytest.skip("APP_CONFLUENCE_URL, an Atlassian login or APP_CONFLUENCE_IT_PAGE missing")
    async with open_tools(
        mcp_servers.confluence_reader(s),
        allowed=mcp_servers.CONFLUENCE_READ_TOOLS,
        required=mcp_servers.CONFLUENCE_READ_TOOLS,
        timeout_s=120,
    ) as reader:
        print("offered beyond the allow-list:", sorted(reader.extra_offered))
        assert not reader.extra_offered  # ENABLED_TOOLS: the server lists one tool
        got = await fetch_page(
            reader, page, base_url=str(s.confluence_url), spaces=s.allowed_spaces
        )
    assert got.source.ref and got.source.title and got.text.strip()
    assert got.source.created and got.source.updated  # every page has both
