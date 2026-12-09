"""`agentic-qa`: run the workflow from the terminal and answer the human gates by hand."""

import argparse
import asyncio
import dataclasses
import getpass
import json
import logging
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
from agentic_qa.agents.execution import ExecutionAgentError, make_execution_node
from agentic_qa.agents.failure_analysis import make_failure_analysis_node
from agentic_qa.agents.integrations import (
    draft_commit,
    make_commit_tests_node,
    make_draft_defects_node,
    make_file_defects_node,
    make_seed_facts_node,
)
from agentic_qa.agents.requirement import make_requirement_node
from agentic_qa.agents.self_healing import make_apply_heal_node, make_self_healing_node
from agentic_qa.agents.stubs import stub_nodes
from agentic_qa.agents.test_design import TestDesignAgentError, make_test_design_node
from agentic_qa.automation.gate import run_gate
from agentic_qa.automation.writer import run_dir
from agentic_qa.config import PROJECT_ROOT, Settings, get_settings
from agentic_qa.execution.runner import E2E_DEMO_PASSWORD, run_playwright
from agentic_qa.graph import Workflow, build_graph, make_checkpointer, run_config
from agentic_qa.integrations.confluence import ConfluenceError, fetch_page
from agentic_qa.integrations.jira import JiraError, fetch_story
from agentic_qa.integrations.sources import MAX_SOURCES, SourceText, combine, make_source
from agentic_qa.llm import get_chat_model
from agentic_qa.observability import build_tracer, trace_metadata
from agentic_qa.prompts.registry import AGENT_PROMPTS, get_prompt
from agentic_qa.reporting.report import write_report
from agentic_qa.state import WorkflowState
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


def render_for(agent: str, values: Mapping[str, str], *, interactive: bool) -> RenderedPrompt:
    spec = get_prompt(AGENT_PROMPTS[agent])
    resolved = dict(values)
    for var in spec.variables:  # ask only for REQUIRED values (no default)
        if var.name not in resolved and var.default is None:
            if not interactive:
                raise PromptVariableError(f"missing {agent}.{var.name}: pass --prompt-var")
            resolved[var.name] = input(f"{var.description} ({agent}.{var.name}): ").strip()
    return spec.render(resolved)  # resolve() validates every value


def ask_human(payload: Any, reviewer: str) -> dict[str, Any]:
    if payload["kind"] == "clarify_requirement":
        print(f"Question {payload['index']}/{payload['total']}: {payload['question']}")
        return {"answer": input("Answer: ").strip(), "reviewer": reviewer}
    print(json.dumps(payload, indent=2, default=str))
    answer = input("Approve? [y/N] ").strip().lower()  # anything but "y" = reject
    return {"approved": answer == "y", "reviewer": reviewer}


def decide(payload: Any, reviewer: str, policy: ApprovePolicy) -> dict[str, Any]:
    if policy == "ask":
        return ask_human(payload, reviewer)
    if payload["kind"] == "clarify_requirement":
        raise NeedsHuman(payload["question"])
    approved = policy == "scripts" and payload["kind"] == "approve_scripts"
    print(f"{payload['kind']}: {'approved' if approved else 'rejected'} by policy {policy}")
    return {"approved": approved, "reviewer": f"policy:{policy}"}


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
    folder = run_dir(settings, state.run_id)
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
        answer = decide(out.interrupts[0].value, reviewer, policy)
        try:
            out = await graph.ainvoke(Command(resume=answer), config, version="v2")
        except ValidationError as exc:  # rejected before it was saved: ask again
            print(f"invalid answer: {exc.errors()[0]['msg']}", file=sys.stderr)
    final: WorkflowState = out.value
    return final


async def read_jira_story(settings: Settings, key: str) -> str:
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
            pid, title, text = await fetch_page(
                reader, ref, base_url=str(settings.confluence_url), spaces=settings.allowed_spaces
            )
            out.append(make_source("confluence", pid, text, title))
    return out


async def read_remote_sources(
    settings: Settings, jira: str | None, pages: Sequence[str]
) -> list[SourceText]:
    """Jira first (it is the story id and the defects' link target), then the pages."""
    out: list[SourceText] = []
    if jira:
        out.append(make_source("jira", jira, await read_jira_story(settings, jira)))
    if pages:
        out += await read_confluence_pages(settings, pages)
    return out


def local_sources(args: argparse.Namespace) -> list[SourceText]:
    out = [
        make_source("file", path.name, path.read_text(encoding="utf-8")) for path in args.story_file
    ]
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


def integration_nodes(settings: Settings, args: argparse.Namespace) -> dict[str, Any]:
    """Step 11: only the integrations asked for; each server starts inside its node."""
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
        nodes["draft_commit"] = draft_commit
        nodes["commit_tests"] = make_commit_tests_node(
            settings,
            lambda: open_tools(
                mcp_servers.git_server(settings),
                allowed=mcp_servers.GIT_TOOLS,
                required=mcp_servers.GIT_REQUIRED,
                timeout_s=t,
            ),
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
    parser.add_argument("--commit", action="store_true", help="Step 11b: commit green tests")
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
    if count == 0:
        parser.error("give a story source: --story, --story-file, --jira or --confluence")
    if count > MAX_SOURCES:
        parser.error(f"at most {MAX_SOURCES} story sources per run")
    if args.jira is None and not args.story_id:
        parser.error("--story-id is required unless --jira gives the key")

    settings = get_settings()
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
                agent: render_for(agent, values.get(agent, {}), interactive=interactive)
                for agent in AGENT_PROMPTS
            }
        except PromptVariableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_BAD_PROMPT_VARS
        if problem := target_problem(settings):  # before any model call costs time or money
            print(f"error: {problem}", file=sys.stderr)
            return EXIT_TARGET_NOT_READY
        try:  # integrations checked (and remote sources read) before any model
            extra = integration_nodes(settings, args)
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
        model = get_chat_model(settings)
        nodes = dataclasses.replace(
            nodes,
            requirement=make_requirement_node(model, prompts["requirement"]),
            test_design=make_test_design_node(model, prompts["test_design"]),
            automation=make_automation_node(
                model,
                prompts["automation_explore"],
                prompts["automation_write"],
                settings=settings,
                tools_factory=lambda: playwright_tools(settings),
                gate=run_gate,
            ),
            execution=make_execution_node(settings, run=run_playwright),
            failure_analysis=make_failure_analysis_node(
                model, prompts["failure_analysis"], settings
            ),
            self_healing=make_self_healing_node(
                settings, model, prompts["self_healing"], run=run_playwright, gate=run_gate
            ),
            apply_heal=make_apply_heal_node(settings),
            evaluation=make_evaluation_node(),
            **extra,
        )
        versions = {agent: p.version_id for agent, p in prompts.items()}
    elif args.jira or args.confluence:
        print("error: --jira and --confluence need the real agents (not --stub)", file=sys.stderr)
        return EXIT_INTEGRATION
    parts = [*remote, *local]
    story = combine(parts)

    graph = build_graph(
        nodes,
        checkpointer=make_checkpointer(),
        max_heal_rounds=settings.max_heal_rounds,
        max_clarification_rounds=settings.max_clarification_rounds,
        heal_min_confidence=settings.heal_min_confidence,
    )
    run_id = uuid.uuid4().hex
    start = WorkflowState(
        run_id=run_id,
        story_id=story_id,
        story=story,
        story_key=story_key,
        sources=tuple(p.source for p in parts),
        prompt_versions=versions,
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
    if final.commit is not None:
        print(f"commit: {final.commit.branch} ({len(final.commit.files)} files)")
    if trace.url:
        print(f"trace: {trace.url}")
    if not args.no_report:
        md, _ = write_report(final, settings, run_dir(settings, run_id))
        shown = md.relative_to(PROJECT_ROOT) if md.is_relative_to(PROJECT_ROOT) else md
        print(f"report: {shown} (+ report.html)")
    if final.requirement is not None and final.requirement.blocking_questions and not final.plan:
        open_questions = "; ".join(q.text for q in final.requirement.blocking_questions)
        print(f"needs clarification: {open_questions}", file=sys.stderr)
        return EXIT_NEEDS_CLARIFICATION
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
