"""`agentic-qa`: run the workflow from the terminal and answer the human gates by hand."""

import argparse
import asyncio
import dataclasses
import getpass
import json
import logging
import shlex
import shutil
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from ai_qe_core.prompts import PromptVariableError, RenderedPrompt
from langchain_core.globals import set_debug
from langgraph.types import Command
from pydantic import ValidationError

from agentic_qa.agents.automation import AutomationAgentError, make_automation_node
from agentic_qa.agents.evaluation import make_evaluation_node
from agentic_qa.agents.execution import ExecutionAgentError, make_execution_node, run_folder
from agentic_qa.agents.explore_cli import make_cli_explorer
from agentic_qa.agents.failure_analysis import make_failure_analysis_node
from agentic_qa.agents.integrations import (
    make_commit_tests_node,
    make_draft_commit_node,
    make_draft_defects_node,
    make_file_defects_node,
    make_seed_facts_node,
)
from agentic_qa.agents.repo_analysis import RepoAnalysisError, make_repo_analysis_node
from agentic_qa.agents.repo_write import (
    make_apply_repo_changes_node,
    make_heal_changes_node,
    make_repo_write_node,
)
from agentic_qa.agents.requirement import make_requirement_node
from agentic_qa.agents.self_healing import make_apply_heal_node, make_self_healing_node
from agentic_qa.agents.stubs import stub_nodes
from agentic_qa.agents.test_design import TestDesignAgentError, make_test_design_node
from agentic_qa.approvals import describe_approval
from agentic_qa.automation.gate import run_gate
from agentic_qa.automation.writer import run_dir, write_scripts, write_snapshots
from agentic_qa.automation_repo import RepoError
from agentic_qa.automation_repo import checkout as checkout_repo
from agentic_qa.automation_repo import open_retriever as open_repo_retriever
from agentic_qa.automation_repo import prepare as prepare_repo
from agentic_qa.automation_repo.suite import (
    SuiteError,
    listed_tests,
    make_copy,
    manifest,
    repo_run_dir,
    select_tests,
)
from agentic_qa.config import MODEL_AGENTS, PROJECT_ROOT, Settings, get_settings
from agentic_qa.execution.load import LoadedRun, LoadError, load_run
from agentic_qa.execution.repo_runner import list_tests, run_repo_playwright
from agentic_qa.execution.runner import E2E_DEMO_PASSWORD, run_playwright
from agentic_qa.graph import Entry, Workflow, build_graph, make_checkpointer, run_config
from agentic_qa.integrations.confluence import ConfluenceError, fetch_page
from agentic_qa.integrations.jira import JiraError, fetch_story
from agentic_qa.integrations.sources import (
    MAX_SOURCES,
    SourceText,
    capped,
    combine,
    make_source,
)
from agentic_qa.knowledge import KnowledgeError, make_retriever
from agentic_qa.llm import get_chat_model
from agentic_qa.observability import build_tracer, trace_metadata
from agentic_qa.prompts.registry import AGENT_PROMPTS, MODEL_AGENT, get_prompt, prompt_name
from agentic_qa.reporting.report import write_report
from agentic_qa.state import RepoSuite, WorkflowState
from agentic_qa.tools import mcp_servers
from agentic_qa.tools.mcp_client import ToolBoundaryError, ToolCallError, open_tools
from agentic_qa.tools.playwright_mcp import playwright_tools

EXIT_NEEDS_CLARIFICATION = 3  # not 0: a CI job must notice a story that was never tested
EXIT_BAD_PROMPT_VARS = 2
EXIT_NO_TEST_PLAN = 4  # D16 = A: an incomplete plan stops the run, and CI must notice
EXIT_NO_SCRIPTS = 5  # Step 6: exploration saw nothing, or the gate failed twice
EXIT_TARGET_NOT_READY = 6  # Step 6: ShopFlow not running, or APP_DEMO_PASSWORD missing
EXIT_RUN_FAILED = 7  # Step 7: the test run produced no results (not "a test failed")
EXIT_INTEGRATION = 8  # Step 11: a story source unreadable, or an integration not configured
EXIT_NO_CHANGE_PLAN = 9  # --automation-repo: no acceptable change plan after one retry
# (also: APP_KNOWLEDGE_BACKEND is on but its index can't be opened)

# Step 12 (CI): how the gates are answered without a human at the keyboard.
# ask: input() (default); scripts: approve the generated scripts, reject every other write
# (heal, defects, commit); reject: reject everything. A clarifying question always stops.
ApprovePolicy = Literal["ask", "scripts", "reject"]


class NeedsHuman(RuntimeError):
    """A question no policy may answer: the run stops (exit 3)."""


def parse_prompt_vars(items: Sequence[str]) -> dict[str, dict[str, str]]:
    """["requirement.max_criteria=12"] -> {"requirement": {"max_criteria": "12"}}."""
    out: dict[str, dict[str, str]] = {}
    for item in items:
        key, sep, value = item.partition("=")
        agent, dot, name = key.partition(".")
        if not sep or not dot or not name or agent not in AGENT_PROMPTS:
            raise PromptVariableError(
                f"--prompt-var {item!r}: use <agent>.<name>=<value>, "
                f"agent one of {sorted(AGENT_PROMPTS)}"
            )
        out.setdefault(agent, {})[name] = value
    return out


def render_for(
    agent: str,
    values: Mapping[str, str],
    *,
    interactive: bool,
    ollama: bool = False,
    app_description: str | None = None,
) -> RenderedPrompt:
    """ollama=True: the agent's model is Ollama, so it gets the Ollama prompt; a hosted model
    gets the hosted one where they differ (registry.HOSTED_PROMPTS). app_description
    (Settings.target_app_description, D94) fills target_app_description where the prompt
    declares it; --prompt-var <agent>.target_app_description wins."""
    spec = get_prompt(prompt_name(agent, ollama=ollama))
    resolved = dict(values)
    declared = {v.name for v in spec.variables}
    if app_description is not None and "target_app_description" in declared:
        resolved.setdefault("target_app_description", app_description)
    for var in spec.variables:  # ask only for REQUIRED values (no default)
        if var.name not in resolved and var.default is None:
            if not interactive:
                raise PromptVariableError(f"missing {agent}.{var.name}: pass --prompt-var")
            resolved[var.name] = input(f"{var.description} ({agent}.{var.name}): ").strip()
    return spec.render(resolved)  # resolve() validates every value


def debug_command(settings: Settings, run_id: str) -> str:
    """How to step through the run's generated tests yourself, before approving them: the
    same folder and app switches the execution step uses (runner.run_env)."""
    folder = run_dir(settings, run_id)
    shown = folder.relative_to(PROJECT_ROOT) if folder.is_relative_to(PROJECT_ROOT) else folder
    env = [f"E2E_GENERATED_DIR={shlex.quote(str(shown))}"]
    if settings.target_bugs:
        env.append(f"E2E_SHOPFLOW_BUGS={shlex.quote(settings.target_bugs)}")
    if settings.target_ui_variant != "v1":
        env.append(f"E2E_SHOPFLOW_UI_VARIANT={settings.target_ui_variant}")
    return (
        f"To debug these tests before approving, run from {PROJECT_ROOT}:\n"
        f"  {' '.join(env)} \\\n"
        "    npx playwright test --project=generated --debug"
    )


def ask_human(payload: Any, reviewer: str, settings: Settings | None = None) -> dict[str, Any]:
    if payload["kind"] == "clarify_requirement":
        print(f"Question {payload['index']}/{payload['total']}: {payload['question']}")
        return {"answer": input("Answer: ").strip(), "reviewer": reviewer}
    if payload["kind"] == "approve_repo_changes":  # the diff as a diff, not a JSON string
        print(json.dumps({k: v for k, v in payload.items() if k != "diff"}, indent=2))
        print(payload["diff"])
    else:
        print(json.dumps(payload, indent=2, default=str))
    if payload["kind"] == "approve_scripts" and settings is not None and "repo" not in payload:
        print(debug_command(settings, payload["run_id"]))
    text = describe_approval(payload, settings)  # D103: last, so long details can't hide it
    print(text.block())
    answer = input(text.prompt()).strip().lower()  # anything but "y" = reject
    return {"approved": answer == "y", "reviewer": reviewer}


# --execute: the only agents (and prompts) a run that starts at execution can reach
EXECUTE_AGENTS = ("failure_analysis", "self_healing")


def prepare_execution(
    settings: Settings, loaded: LoadedRun, run_id: str, *, gate: bool
) -> str | None:
    """--execute: the selected tests into this run's own folder (the source run is never
    touched), then the same gate the Automation Agent's output passed. None = ready."""
    folder = run_dir(settings, run_id)
    write_scripts(folder, loaded.scripts, loaded.pages)
    if loaded.snapshots:  # failure analysis tells ui_drift from locator_issue with them
        write_snapshots(folder, loaded.snapshots)
    if not gate:
        return None
    result = run_gate(folder, loaded.scripts, settings)
    return None if result.ok else f"gate: {result.stage}\n{result.errors}"


def prepare_repo_suite(
    settings: Settings, run_id: str, patterns: Sequence[str]
) -> tuple[RepoSuite, Path]:
    """--repo-tests (D87/D88): the pinned clone copied into sandbox/repo_runs/<run_id>/, its
    tests listed by Playwright and selected. Raises RepoError / SuiteError / RuntimeError."""
    clone = checkout_repo(settings)
    folder = repo_run_dir(settings, run_id)
    try:
        make_copy(clone, folder)
        listed = listed_tests(list_tests(folder, settings), settings.repo_project)
        selected = select_tests(listed, patterns)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # nothing was approved: keep no copy
        raise
    url, commit = settings.automation_repo_url, settings.automation_repo_commit
    if not url or not commit:  # checkout_repo already refused; for the type checker
        raise RepoError("APP_AUTOMATION_REPO_URL and APP_AUTOMATION_REPO_COMMIT are required")
    suite = RepoSuite(
        repo_url=url,
        repo_commit=commit,
        project=settings.repo_project,
        tests=selected,
        manifest=manifest(folder),  # after --list: exactly what will be approved and run
    )
    return suite, clone


SCRIPT_POLICY_GATES = frozenset({"approve_scripts", "approve_change_plan", "approve_repo_changes"})


def decide(
    payload: Any, reviewer: str, policy: ApprovePolicy, settings: Settings | None = None
) -> dict[str, Any]:
    if policy == "ask":
        return ask_human(payload, reviewer, settings)
    if payload["kind"] == "clarify_requirement":
        raise NeedsHuman(payload["question"])
    # "scripts" also accepts the change plan (advice to the Automation Agent, whose scripts
    # are still gated) and the repo changes (written to the clone's working tree only: the
    # person reviews, commits and pushes them)
    approved = policy == "scripts" and payload["kind"] in SCRIPT_POLICY_GATES
    print(f"{payload['kind']}: {'approved' if approved else 'rejected'} by policy {policy}")
    return {"approved": approved, "reviewer": f"policy:{policy}"}


def commit_line(state: WorkflowState, settings: Settings) -> str:
    """--commit: which repo, which branch. Nothing is ever pushed."""
    c = state.commit
    if c is None:
        return ""
    where = (
        str(settings.automation_repo_dir)
        if c.target == "automation_repo"
        else str(settings.test_repo_dir)
    )
    return f"commit: {c.branch} in {where} ({len(c.files)} files, not pushed)"


def repo_write_line(state: WorkflowState) -> str:
    """What happened to the automation repo, for the person who commits and pushes."""
    if state.repo_write is not None:
        w = state.repo_write
        if state.commit is not None and state.commit.target == "automation_repo":
            return (
                f"automation repo: {len(w.files)} files committed on branch {w.branch} "
                f"({', '.join(w.files)}). Review with `git -C automation_repo show`, "
                "then push yourself"
            )
        return (
            f"automation repo: {len(w.files)} files changed on branch {w.branch} "
            f"({', '.join(w.files)}). Review with `git -C automation_repo diff`, "
            "then commit and push yourself"
        )
    for e in reversed(state.events):
        if e.node in ("repo_write", "apply_repo_changes") and e.detail.startswith("error="):
            return f"automation repo: no changes written ({e.detail.removeprefix('error=')})"
    if state.repo_changes is not None:
        return "automation repo: changes rejected, nothing written"
    return ""


def still_blocked_message(questions: Sequence[str], rounds: int, max_rounds: int) -> str:
    """Why the run stopped with open questions. The router stops when the rounds are used
    up, so the LAST questions were never asked: say so, or it looks like a skipped gate."""
    if max_rounds == 0:
        why = "clarification is off (APP_MAX_CLARIFICATION_ROUNDS=0), so these were not asked"
    else:
        why = (
            f"all {rounds} of {max_rounds} clarification rounds were used "
            "(APP_MAX_CLARIFICATION_ROUNDS), so these new questions were not asked"
        )
    lines = "\n".join(f"  - {q}" for q in questions)
    return f"needs clarification: {why}.\n{lines}\nAdd the answers to the story and run again."


def print_results(state: WorkflowState, settings: Settings) -> None:
    """One line per test of the last run; failures with the first line of the error; then
    every heal that was tried and did not become a patch (Step 9), and why."""
    for f in state.heal_failures:
        print(f"not healed: {f.test_id} at {f.stage}: {f.reason.splitlines()[0][:200]}")
    if state.quality is not None and state.quality.counts:  # the real evaluation (Step 10)
        print(f"quality: {state.quality.summary}")
    if state.execution is None:
        return
    for o in state.execution.outcomes:
        first_line = (o.error or "").splitlines()[0] if o.error else ""
        print(f"{o.test_id} {o.status} {o.duration_ms / 1000:.1f} s {first_line}".rstrip())
    if not state.execution.failed:
        return
    folder = run_folder(settings, state)
    shown = folder.relative_to(PROJECT_ROOT) if folder.is_relative_to(PROJECT_ROOT) else folder
    print(f"artifacts: {shown}/test-results (open a trace: npx playwright show-trace <trace.zip>)")


def target_problem(settings: Settings) -> str | None:
    """Why the Automation Agent can't explore the target app; None if it can."""
    if not settings.demo_password.get_secret_value():
        return "APP_DEMO_PASSWORD is empty: set it to the ShopFlow demo password"
    url = f"{str(settings.target_base_url).rstrip('/')}/health"
    try:
        ok = httpx.get(url, timeout=3).status_code == 200
    except httpx.TransportError:
        ok = False
    return None if ok else f"ShopFlow is not running at {url}: start the target app first"


async def run_workflow(
    graph: Workflow,
    start: WorkflowState,
    run_id: str,
    reviewer: str,
    settings: Settings,
    *,
    policy: ApprovePolicy = "ask",
    callbacks: Sequence[Any] = (),
) -> WorkflowState:
    """D21: ainvoke, because the Automation Agent node is async (Playwright MCP tools).
    Step 12: `callbacks` (Langfuse) see every node and model call of the run."""
    config = run_config(run_id, settings)
    if callbacks:
        config["callbacks"] = list(callbacks)
    out = await graph.ainvoke(start, config, version="v2")
    while out.interrupts:  # one pause per question / approval gate
        answer = decide(out.interrupts[0].value, reviewer, policy, settings)
        try:
            out = await graph.ainvoke(Command(resume=answer), config, version="v2")
        except ValidationError as exc:  # rejected before it was saved: ask again
            print(f"invalid answer: {exc.errors()[0]['msg']}", file=sys.stderr)
    final: WorkflowState = out.value
    return final


async def read_jira_story(settings: Settings, key: str) -> SourceText:
    """Step 11a: the READ-ONLY Jira server, started for this one call."""
    params = mcp_servers.jira_reader(settings)
    async with open_tools(
        params,
        allowed=mcp_servers.JIRA_READ_TOOLS,
        required=frozenset({"jira_get_issue"}),
        timeout_s=settings.mcp_timeout_s,
    ) as reader:
        return await fetch_story(reader, key)


async def read_confluence_pages(settings: Settings, refs: Sequence[str]) -> list[SourceText]:
    """The READ-ONLY Confluence server, started once for all pages of this run."""
    params = mcp_servers.confluence_reader(settings)  # config error before anything starts
    out: list[SourceText] = []
    async with open_tools(
        params,
        allowed=mcp_servers.CONFLUENCE_READ_TOOLS,
        required=mcp_servers.CONFLUENCE_READ_TOOLS,
        timeout_s=settings.mcp_timeout_s,
    ) as reader:
        for ref in refs:
            out.append(
                await fetch_page(
                    reader,
                    ref,
                    base_url=str(settings.confluence_url),
                    spaces=settings.allowed_spaces,
                )
            )
    return out


async def read_remote_sources(
    settings: Settings, jira: str | None, pages: Sequence[str]
) -> list[SourceText]:
    """Jira first (it is the story id and the defects' link target), then the pages."""
    out: list[SourceText] = []
    if jira:
        out.append(await read_jira_story(settings, jira))
    if pages:
        out += await read_confluence_pages(settings, pages)
    return out


def file_source(path: Path) -> SourceText:
    """A story file. created = its birth time where the OS keeps one (macOS, BSD; not most
    Linux filesystems), updated = its last modification; both as UTC dates."""
    stat = path.stat()
    return make_source(
        "file",
        path.name,
        path.read_text(encoding="utf-8"),
        created=getattr(stat, "st_birthtime", None),
        updated=stat.st_mtime,
    )


def local_sources(args: argparse.Namespace) -> list[SourceText]:
    out = [file_source(path) for path in args.story_file]
    if args.story is not None:
        out.append(make_source("text", "inline", args.story))
    return out


def secrets_of(settings: Settings) -> list[str]:
    """Values that must never reach a trace, a report or a ticket."""
    values = [E2E_DEMO_PASSWORD, settings.demo_password.get_secret_value()]
    secrets = (settings.jira_api_token, settings.confluence_api_token, settings.langfuse_secret_key)
    for secret in secrets:
        if secret is not None:
            values.append(secret.get_secret_value())
    return [v for v in values if v]


def integration_nodes(
    settings: Settings, args: argparse.Namespace, clone: Path | None = None
) -> dict[str, Any]:
    """Step 11: only the integrations asked for; each server starts inside its node.
    clone: the automation repo this run writes to (--automation-repo / --repo-tests);
    --commit then commits there (D93), else into sandbox/test-repo (D62)."""
    nodes: dict[str, Any] = {}
    t = settings.mcp_timeout_s
    if args.db_facts:
        nodes["seed_facts"] = make_seed_facts_node(
            lambda: open_tools(
                mcp_servers.db_server(settings),
                allowed=mcp_servers.DB_TOOLS,
                required=mcp_servers.DB_TOOLS,
                timeout_s=t,
            )
        )
    if args.file_defects:
        mcp_servers.jira_writer(settings)  # fails now (exit 8) if Jira is not configured
        nodes["draft_defects"] = make_draft_defects_node(settings)
        nodes["file_defects"] = make_file_defects_node(
            settings,
            lambda: open_tools(
                mcp_servers.jira_writer(settings),
                allowed=mcp_servers.JIRA_WRITE_TOOLS,
                required=frozenset({"jira_create_issue", "jira_search"}),
                timeout_s=t,
            ),
        )
    if args.commit:
        nodes["draft_commit"] = make_draft_commit_node(
            "automation_repo" if clone is not None else "test_repo"
        )
        nodes["commit_tests"] = make_commit_tests_node(
            settings,
            lambda: open_tools(
                mcp_servers.git_server(settings, clone),
                allowed=mcp_servers.GIT_TOOLS,
                required=mcp_servers.GIT_REQUIRED,
                timeout_s=t,
            ),
            clone,
        )
    return nodes


# HTTP client loggers stay at INFO under --debug: their DEBUG output includes request details.
QUIET_LOGGERS = ("httpx", "httpcore", "anthropic", "openai", "urllib3", "mcp")


def enable_debug() -> None:
    """--debug: off by default. Prints prompts and model output to the terminal."""
    logging.basicConfig(
        level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    set_debug(True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-qa")
    parser.add_argument("--story-id", help="required unless --jira gives the key")
    # Story sources: combine any of them (at most MAX_SOURCES); each one is read by code.
    parser.add_argument("--story", help="story text")
    parser.add_argument(
        "--story-file", type=Path, action="append", default=[], help="story file (repeatable)"
    )
    parser.add_argument("--jira", metavar="KEY", help="read the story from Jira (Step 11a)")
    parser.add_argument(
        "--confluence",
        metavar="PAGE",
        action="append",
        default=[],
        help="Confluence page id or page URL, read-only (repeatable)",
    )
    parser.add_argument("--db-facts", action="store_true", help="Step 11c: seed DB facts")
    parser.add_argument("--file-defects", action="store_true", help="Step 11a: Jira bugs")
    parser.add_argument(
        "--commit",
        action="store_true",
        help="Step 11b: commit green tests: into the automation repo when the run writes to "
        "it (--automation-repo / --repo-tests), else into sandbox/test-repo",
    )
    parser.add_argument(
        "--automation-repo",
        action="store_true",
        help="clone + index APP_AUTOMATION_REPO_URL and plan reuse / extend / create first",
    )
    parser.add_argument(
        "--execute",
        metavar="RUN_ID",
        help="start at execution: re-run the tests of an earlier run (sandbox run id)",
    )
    parser.add_argument(
        "--repo-tests",
        action="store_true",
        help="start at execution: run the automation repo's own tests (a sandbox copy)",
    )
    parser.add_argument(
        "--test",
        action="append",
        default=[],
        metavar="TEST",
        help=(
            "with --execute: SC-2 or sc-2.spec.ts; with --repo-tests: a spec path, a folder/, "
            "a @tag or a title substring (repeatable; default all)"
        ),
    )
    parser.add_argument(
        "--capture-snapshots",
        action="store_true",
        help="store an ARIA snapshot of every page a passing test loads (sandbox/snapshots/)",
    )
    parser.add_argument(
        "--approve-policy",
        choices=["ask", "scripts", "reject"],
        default="ask",
        help="CI: answer the approval gates by policy instead of asking (Step 12)",
    )
    parser.add_argument("--no-report", action="store_true", help="skip report.md/.html")
    parser.add_argument("--reviewer", default=getpass.getuser())
    parser.add_argument("--stub", action="store_true", help="all agents stubbed (no model)")
    parser.add_argument("--prompt-var", action="append", default=[], metavar="AGENT.NAME=VALUE")
    parser.add_argument(
        "--no-input", action="store_true", help="never ask for prompt variables (CI)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print every LangChain step (prompts, model output, tool calls) and debug logs",
    )
    args = parser.parse_args(argv)
    if args.debug:
        enable_debug()
    count = (args.story is not None) + len(args.story_file) + bool(args.jira) + len(args.confluence)
    repo_tests = bool(args.repo_tests)
    executing = args.execute is not None or repo_tests  # both start at the execution node
    if args.test and not executing:
        parser.error("--test needs --execute <run-id> or --repo-tests")
    if args.execute is not None and repo_tests:
        parser.error("--execute and --repo-tests are two workflows: pick one")
    if executing and (count or args.automation_repo):
        parser.error(
            "--execute/--repo-tests run existing tests: no story sources, no --automation-repo"
        )
    if repo_tests and args.stub:
        parser.error("--repo-tests runs the repo's real tests: not with --stub")
    if not executing and count == 0:
        parser.error("give a story source: --story, --story-file, --jira or --confluence")
    if count > MAX_SOURCES:
        parser.error(f"at most {MAX_SOURCES} story sources per run")
    if not executing and args.jira is None and not args.story_id:
        parser.error("--story-id is required unless --jira gives the key")

    settings = get_settings()
    if args.capture_snapshots:  # the flag turns it on; APP_CAPTURE_SNAPSHOTS=true does too
        settings = settings.model_copy(update={"capture_snapshots": True})
    run_id = uuid.uuid4().hex
    loaded: LoadedRun | None = None
    suite: RepoSuite | None = None
    clone: Path | None = None
    if repo_tests:  # copied, listed and selected before any model is built
        try:
            suite, clone = prepare_repo_suite(settings, run_id, args.test)
        except RepoError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INTEGRATION
        except (SuiteError, RuntimeError, OSError) as exc:
            print(f"error: --repo-tests: {exc}", file=sys.stderr)
            return EXIT_NO_SCRIPTS
    elif executing:  # read (and checked) before any model is built
        try:
            loaded = load_run(settings, args.execute, args.test)
        except (LoadError, OSError) as exc:
            print(f"error: --execute {args.execute}: {exc}", file=sys.stderr)
            return EXIT_NO_SCRIPTS
    agents = EXECUTE_AGENTS if executing else tuple(AGENT_PROMPTS)
    story_id, story_key = args.jira or args.story_id, args.jira
    try:
        local = local_sources(args)
    except OSError as exc:
        parser.error(f"--story-file: {exc}")
    remote: list[SourceText] = []
    nodes = stub_nodes()
    versions: dict[str, str] = {}
    if not args.stub:
        interactive = sys.stdin.isatty() and not args.no_input
        try:  # validate EVERY agent's operator values BEFORE any model is built or called
            values = parse_prompt_vars(args.prompt_var)
            prompts = {
                agent: render_for(
                    agent,
                    values.get(agent, {}),
                    interactive=interactive,
                    ollama=settings.uses_ollama(MODEL_AGENT[agent]),
                    app_description=settings.target_app_description,
                )
                for agent in agents
            }
        except PromptVariableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_BAD_PROMPT_VARS
        # --execute: no exploration, no RAG. The runner starts its own ShopFlow (D29).
        if not executing and (problem := target_problem(settings)):  # before any model call
            print(f"error: {problem}", file=sys.stderr)
            return EXIT_TARGET_NOT_READY
        try:  # RAG backend opened (and checked) before any model: plug and play by settings
            retriever = None if executing else make_retriever(settings)
        except KnowledgeError as exc:
            print(f"error: knowledge base: {exc}", file=sys.stderr)
            return EXIT_INTEGRATION
        repo_node: dict[str, Any] = {}
        if clone is not None:  # --repo-tests (D91): approved heals -> a diff -> the clone
            repo_node["repo_write"] = make_heal_changes_node(settings, clone)
            repo_node["apply_repo_changes"] = make_apply_repo_changes_node(clone)
        if args.automation_repo:  # cloned, indexed and profiled before any model call
            try:
                prepared = prepare_repo(settings)
                repo_retriever = open_repo_retriever(settings)
            except RepoError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_INTEGRATION
            print(
                f"automation repo: {prepared.profile.kind}, {len(prepared.profile.files)} files "
                f"({prepared.summary})"
            )
        try:  # integrations checked (and remote sources read) before any model
            extra = integration_nodes(
                settings, args, prepared.root if args.automation_repo else clone
            )
            if args.jira or args.confluence:  # before the graph: the story is its input
                remote = asyncio.run(read_remote_sources(settings, args.jira, args.confluence))
        except (
            mcp_servers.IntegrationConfigError,
            JiraError,
            ConfluenceError,
            ToolBoundaryError,
        ) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INTEGRATION
        except ToolCallError as exc:
            print(f"error: reading a story source: {exc}", file=sys.stderr)
            return EXIT_INTEGRATION
        # One model per agent: with USE_OLLAMA_MODEL=true every agent except the Automation
        # Agent runs on Ollama. Ollama-only workarounds follow each agent's own model.
        needed = EXECUTE_AGENTS if executing else MODEL_AGENTS
        models = {agent: get_chat_model(settings, agent) for agent in needed}
        explore_on_ollama = settings.uses_ollama("automation")
        if args.automation_repo:
            repo_node["repo_analysis"] = make_repo_analysis_node(
                models["repo_analysis"],
                prompts["repo_analysis"],
                root=prepared.root,
                profile=prepared.profile,
                retriever=repo_retriever,
                top_k=settings.automation_top_k,
                max_chunks=settings.automation_max_chunks,
                max_details=settings.automation_max_details,
            )
            repo_node["repo_write"] = make_repo_write_node(
                models["repo_write"],
                prompts["repo_write"],
                root=prepared.root,
                profile=prepared.profile,
                secrets=(settings.demo_password.get_secret_value(),),
            )
            repo_node["apply_repo_changes"] = make_apply_repo_changes_node(prepared.root)
        story_nodes: dict[str, Any] = {}
        # --execute never reaches these: they stay stubs (retriever is None only then)
        if not executing and retriever is not None:
            story_nodes = dict(
                requirement=make_requirement_node(
                    models["requirement"],
                    prompts["requirement"],
                    ollama=settings.uses_ollama("requirement"),
                ),
                test_design=make_test_design_node(
                    models["test_design"],
                    prompts["test_design"],
                    retriever=retriever,
                    top_k=settings.knowledge_top_k,
                    max_chunks=settings.knowledge_max_chunks,
                ),
                automation=make_automation_node(
                    models["automation"],
                    prompts["automation_explore"],
                    prompts["automation_write"],
                    settings=settings,
                    tools_factory=lambda plan_text: playwright_tools(
                        settings, plan_text, ollama=explore_on_ollama
                    ),
                    gate=run_gate,
                    retriever=retriever,
                    ollama=explore_on_ollama,
                    explorer=(  # D97: the claude CLI explores only when the switch is on
                        make_cli_explorer(settings, prompts["automation_explore"])
                        if settings.use_claude_cli_model
                        else None
                    ),
                ),
            )
        nodes = dataclasses.replace(
            nodes,
            **story_nodes,
            execution=make_execution_node(
                settings, run=run_playwright, run_repo=run_repo_playwright
            ),
            failure_analysis=make_failure_analysis_node(
                models["failure_analysis"], prompts["failure_analysis"], settings
            ),
            self_healing=make_self_healing_node(
                settings,
                models["self_healing"],
                prompts["self_healing"],
                run=run_playwright,
                gate=run_gate,
                run_repo=run_repo_playwright,
            ),
            apply_heal=make_apply_heal_node(settings),
            evaluation=make_evaluation_node(),
            **repo_node,
            **extra,
        )
        versions = {agent: p.version_id for agent, p in prompts.items()}
    elif args.jira or args.confluence or args.automation_repo:
        print(
            "error: --jira, --confluence and --automation-repo need the real agents (not --stub)",
            file=sys.stderr,
        )
        return EXIT_INTEGRATION
    parts = [*remote, *local]
    if settings.uses_ollama("requirement"):  # Ollama only (ollama-fixes 1.12): cap each source
        parts = [capped(p) for p in parts]
    entry: Entry = "story"
    if suite is not None:  # --repo-tests: approve_scripts shows the suite (D89)
        entry = "execution"
        story_id = args.story_id or "repo-tests"
        story = f"Automation repo tests at {suite.repo_commit[:12]}: " + "; ".join(
            f"{t.file} > {t.title}" for t in suite.tests
        )
        print(f"repo tests: {len(suite.tests)} selected at {suite.repo_commit[:12]}")
        for t in suite.tests:
            print(f"  {t.test_id}  {t.file} > {t.title}")
    elif loaded is not None:  # --execute: the state starts where approve_scripts expects it
        entry = "execution"
        if problem := prepare_execution(settings, loaded, run_id, gate=not args.stub):
            print(f"no scripts: {args.execute} no longer passes the {problem}", file=sys.stderr)
            return EXIT_NO_SCRIPTS
        story_id = (
            args.story_id
            or (loaded.plan.story_id if loaded.plan else "")
            or (f"rerun-{loaded.source[:12]}")
        )
        tests = ", ".join(s.path for s in loaded.scripts)
        story = f"Re-run of run {loaded.source}: {tests}"
        print(f"execute: {len(loaded.scripts)} tests from run {loaded.source} ({tests})")
    else:
        story = combine(parts)

    graph = build_graph(
        nodes,
        checkpointer=make_checkpointer(),
        max_heal_rounds=settings.max_heal_rounds,
        max_clarification_rounds=settings.max_clarification_rounds,
        heal_min_confidence=settings.heal_min_confidence,
        entry=entry,
    )
    start = WorkflowState(
        run_id=run_id,
        story_id=story_id,
        story=story,
        story_key=story_key,
        sources=tuple(p.source for p in parts),
        prompt_versions=versions,
        entry=entry,
        plan=loaded.plan if loaded else None,
        scripts=loaded.scripts if loaded else (),
        pages=loaded.pages if loaded else (),
        repo_suite=suite,
    )
    tracer = build_tracer(settings, secrets_of(settings))
    try:
        with tracer.run(
            run_id=run_id, story_id=story_id, story=story, metadata=trace_metadata(versions)
        ) as trace:
            final = asyncio.run(
                run_workflow(
                    graph,
                    start,
                    run_id,
                    args.reviewer,
                    settings,
                    policy=args.approve_policy,
                    callbacks=trace.callbacks,
                )
            )
            trace.finish(final)
        final = final.model_copy(update={"trace_url": trace.url})
    except NeedsHuman as exc:
        print(f"needs clarification (no human to ask): {exc}", file=sys.stderr)
        return EXIT_NEEDS_CLARIFICATION
    except TestDesignAgentError as exc:
        print(f"no test plan: {exc}", file=sys.stderr)
        return EXIT_NO_TEST_PLAN
    except RepoAnalysisError as exc:
        print(f"no change plan: {exc}", file=sys.stderr)
        return EXIT_NO_CHANGE_PLAN
    except AutomationAgentError as exc:
        print(f"no scripts: {exc}", file=sys.stderr)
        return EXIT_NO_SCRIPTS
    except ExecutionAgentError as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return EXIT_RUN_FAILED
    finally:
        tracer.flush()
    print(" → ".join(e.node for e in final.events))
    print_results(final, settings)
    for d in final.filed_defects:
        print(f"defect: {d.key} {'created' if d.created else 'already filed'}")
    if line := commit_line(final, settings):
        print(line)
    if line := repo_write_line(final):
        print(line)
    if trace.url:
        print(f"trace: {trace.url}")
    if not args.no_report:
        md, _ = write_report(final, settings, run_folder(settings, final))
        shown = md.relative_to(PROJECT_ROOT) if md.is_relative_to(PROJECT_ROOT) else md
        print(f"report: {shown} (+ report.html)")
    if final.requirement is not None and final.requirement.blocking_questions and not final.plan:
        print(
            still_blocked_message(
                [q.text for q in final.requirement.blocking_questions],
                final.clarification_rounds,
                settings.max_clarification_rounds,
            ),
            file=sys.stderr,
        )
        return EXIT_NEEDS_CLARIFICATION
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
