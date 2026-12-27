"""What a run starts from: story sources, an earlier run's tests, or the team repo's tests.

Every function takes an EngineConfig and raises; none reads the environment, asks a question
or prints."""

import shutil
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from agentic_qa.automation.gate import GateResult, run_gate
from agentic_qa.automation.writer import run_dir, write_scripts, write_snapshots
from agentic_qa.automation_repo import RepoError
from agentic_qa.automation_repo import checkout as checkout_repo
from agentic_qa.automation_repo.suite import (
    listed_tests,
    make_copy,
    manifest,
    repo_run_dir,
    select_tests,
)
from agentic_qa.engine.config import EngineConfig
from agentic_qa.execution.load import LoadedRun
from agentic_qa.execution.repo_runner import list_tests
from agentic_qa.integrations.confluence import fetch_page
from agentic_qa.integrations.jira import JiraError, fetch_story
from agentic_qa.integrations.sources import SourceText
from agentic_qa.state import GeneratedScript, RepoSuite
from agentic_qa.tools import mcp_servers
from agentic_qa.tools.mcp_client import open_tools

Gate = Callable[[Path, Sequence[GeneratedScript], EngineConfig], GateResult]
JiraReader = Callable[[EngineConfig, str], Awaitable[SourceText]]
Lister = Callable[[Path, EngineConfig], dict[str, Any]]
ConfluenceReader = Callable[[EngineConfig, Sequence[str]], Awaitable[list[SourceText]]]


# ---- story sources -------------------------------------------------------------------------


async def read_jira_story(config: EngineConfig, key: str) -> SourceText:
    """Step 11a: the READ-ONLY Jira server, started for this one call. The issue must be in
    the configured project: checked here too, not only by the server's filter."""
    if config.jira_project_only and key.rpartition("-")[0] != config.jira_project:
        raise JiraError(f"{key} is not in the connected Jira project {config.jira_project}")
    params = mcp_servers.jira_reader(config)
    async with open_tools(
        params,
        allowed=mcp_servers.JIRA_READ_TOOLS,
        required=frozenset({"jira_get_issue"}),
        timeout_s=config.mcp_timeout_s,
    ) as reader:
        return await fetch_story(reader, key)


async def read_confluence_pages(config: EngineConfig, refs: Sequence[str]) -> list[SourceText]:
    """The READ-ONLY Confluence server, started once for all pages of this run."""
    params = mcp_servers.confluence_reader(config)  # config error before anything starts
    out: list[SourceText] = []
    async with open_tools(
        params,
        allowed=mcp_servers.CONFLUENCE_READ_TOOLS,
        required=mcp_servers.CONFLUENCE_READ_TOOLS,
        timeout_s=config.mcp_timeout_s,
    ) as reader:
        for ref in refs:
            out.append(
                await fetch_page(
                    reader,
                    ref,
                    base_url=str(config.confluence_url),
                    spaces=config.allowed_spaces,
                )
            )
    return out


# ---- the application under test --------------------------------------------------------------


def target_problem(config: EngineConfig) -> str | None:
    """Why the Automation Agent can't explore the target app; None if it can."""
    if config.target_kind == "external":
        url = config.target_start_url
        try:
            status = httpx.get(url, timeout=10, follow_redirects=False).status_code
        except httpx.HTTPError as exc:
            return f"{url} does not answer ({type(exc).__name__}): check the application URL"
        return f"{url} answers with HTTP {status}" if status >= 500 else None
    if not config.demo_password.get_secret_value():
        return "APP_DEMO_PASSWORD is empty: set it to the ShopFlow demo password"
    url = f"{config.target_origin}/health"
    try:
        ok = httpx.get(url, timeout=3).status_code == 200
    except httpx.TransportError:
        ok = False
    return None if ok else f"ShopFlow is not running at {url}: start the target app first"


# ---- existing tests --------------------------------------------------------------------------


def prepare_execution(
    config: EngineConfig, loaded: LoadedRun, run_id: str, gate: Gate | None = run_gate
) -> str | None:
    """--execute: the selected tests into this run's own folder (the source run is never
    touched), then the same gate the Automation Agent's output passed. None = ready."""
    folder = run_dir(config, run_id)
    write_scripts(folder, loaded.scripts, loaded.pages)
    if loaded.snapshots:  # failure analysis tells ui_drift from locator_issue with them
        write_snapshots(folder, loaded.snapshots)
    if gate is None:
        return None
    result = gate(folder, loaded.scripts, config)
    return None if result.ok else f"gate: {result.stage}\n{result.errors}"


def prepare_repo_suite(
    config: EngineConfig,
    run_id: str,
    patterns: Sequence[str],
    *,
    lister: Lister = list_tests,
    linked_modules: bool = True,
) -> tuple[RepoSuite, Path]:
    """--repo-tests (D87/D88): the pinned clone copied into <repo_runs_dir>/<run_id>/, its
    tests listed by Playwright and selected. Raises RepoError / SuiteError / RuntimeError.
    linked_modules=False: an isolated runner installs node_modules itself, in its container."""
    clone = checkout_repo(config)
    folder = repo_run_dir(config, run_id)
    try:
        make_copy(clone, folder, linked_modules=linked_modules)
        listed = listed_tests(lister(folder, config), config.repo_project)
        selected = select_tests(listed, patterns)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # nothing was approved: keep no copy
        raise
    url, commit = config.automation_repo_url, config.automation_repo_commit
    if not url or not commit:  # checkout_repo already refused; for the type checker
        raise RepoError("APP_AUTOMATION_REPO_URL and APP_AUTOMATION_REPO_COMMIT are required")
    suite = RepoSuite(
        repo_url=url,
        repo_commit=commit,
        project=config.repo_project,
        tests=selected,
        manifest=manifest(folder),  # after --list: exactly what will be approved and run
    )
    return suite, clone
