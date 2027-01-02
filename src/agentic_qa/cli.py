"""`agentic-qa`: run the workflow from the terminal and answer the human gates by hand."""

import argparse
import asyncio
import dataclasses
import getpass
import json
import logging
import shlex
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from ai_qe_core.prompts import PromptVariableError, RenderedPrompt
from langchain_core.globals import set_debug
from langgraph.types import Command
from pydantic import ValidationError

from agentic_qa.agents.automation import AutomationAgentError
from agentic_qa.agents.execution import ExecutionAgentError, run_folder
from agentic_qa.agents.explore_cli import make_cli_explorer
from agentic_qa.agents.repo_analysis import RepoAnalysisError
from agentic_qa.agents.test_design import TestDesignAgentError
from agentic_qa.approvals import describe_approval
from agentic_qa.automation.gate import run_gate
from agentic_qa.automation.writer import run_dir
from agentic_qa.automation_repo import open_retriever as open_repo_retriever
from agentic_qa.automation_repo import prepare as prepare_repo
from agentic_qa.config import PROJECT_ROOT, Settings, get_settings
from agentic_qa.engine.compose import (
    EXECUTE_AGENTS,
    EngineDeps,
    EngineError,
    ProblemKind,
    RunRequest,
    compose,
    find_existing,
    render_prompt,
)
from agentic_qa.engine.config import EngineConfig
from agentic_qa.engine.inputs import (
    prepare_repo_suite,
    read_confluence_pages,
    read_jira_story,
    target_problem,
)
from agentic_qa.execution.repo_runner import run_repo_playwright
from agentic_qa.execution.runner import run_playwright
from agentic_qa.execution.throwaway import debug_env
from agentic_qa.graph import Workflow, make_checkpointer, run_config
from agentic_qa.integrations.sources import MAX_SOURCES, SourceText, make_source
from agentic_qa.knowledge import make_retriever
from agentic_qa.llm import get_chat_model
from agentic_qa.observability import build_tracer, trace_metadata
from agentic_qa.prompts.registry import AGENT_PROMPTS, MODEL_AGENT, get_prompt, prompt_name
from agentic_qa.reporting.outcome import ended_status, finished_answers, write_run_report
from agentic_qa.reporting.report import write_report
from agentic_qa.state import WorkflowState
from agentic_qa.tools.playwright_mcp import playwright_tools

EXIT_NEEDS_CLARIFICATION = 3  # not 0: a CI job must notice a story that was never tested
EXIT_BAD_PROMPT_VARS = 2
EXIT_NO_TEST_PLAN = 4  # D16 = A: an incomplete plan stops the run, and CI must notice
EXIT_NO_SCRIPTS = 5  # Step 6: exploration saw nothing, or the gate failed twice
EXIT_TARGET_NOT_READY = 6  # Step 6: the app is not running, or has no test users
EXIT_RUN_FAILED = 7  # Step 7: the test run produced no results (not "a test failed")
EXIT_INTEGRATION = 8  # Step 11: a story source unreadable, or an integration not configured
CLI_PR_OFF = "The command line commits locally (--commit); it never opens a pull request."
EXIT_NO_CHANGE_PLAN = 9  # --automation-repo: no acceptable change plan after one retry
# (also: APP_KNOWLEDGE_BACKEND is on but its index can't be opened)

EXIT_OF_PROBLEM: dict[ProblemKind, int] = {
    "prompt": EXIT_BAD_PROMPT_VARS,
    "target": EXIT_TARGET_NOT_READY,
    "integration": EXIT_INTEGRATION,
    "tests": EXIT_NO_SCRIPTS,
    "gate": EXIT_NO_SCRIPTS,
}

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
    settings: EngineConfig | None = None,
) -> RenderedPrompt:
    """The agent's prompt; asks for a required value that --prompt-var did not give.
    ollama=True: the Ollama prompt; a hosted model gets the hosted one where they differ
    (registry.HOSTED_PROMPTS). settings (D94) fill the application's name and kind."""
    spec = get_prompt(prompt_name(agent, ollama=ollama))
    resolved = dict(values)
    if app_description is not None and "target_app_description" in {v.name for v in spec.variables}:
        resolved.setdefault("target_app_description", app_description)
    for var in spec.variables:  # ask only for REQUIRED values (no default)
        if var.name not in resolved and var.default is None:
            if not interactive:
                raise PromptVariableError(f"missing {agent}.{var.name}: pass --prompt-var")
            resolved[var.name] = input(f"{var.description} ({agent}.{var.name}): ").strip()
    return render_prompt(agent, resolved, ollama=ollama, config=settings)


def debug_command(settings: Settings, run_id: str) -> str:
    """How to step through the run's generated tests yourself, before approving them: the
    same folder and app switches the execution step uses (runner.run_env)."""
    folder = run_dir(settings, run_id)
    shown = folder.relative_to(PROJECT_ROOT) if folder.is_relative_to(PROJECT_ROOT) else folder
    env = [f"E2E_GENERATED_DIR={shlex.quote(str(shown))}"]
    if settings.target_throwaway:
        env += [f"{name}={shlex.quote(value)}" for name, value in debug_env(settings).items()]
    return (
        f"To debug these tests before approving, run from {PROJECT_ROOT}:\n"
        f"  {' '.join(env)} \\\n"
        "    npx playwright test --project=generated --debug"
    )


def ask_about_failures(payload: Any, reviewer: str) -> dict[str, Any]:
    """D117: approve the failing tests, try a repair, send them back, or none of these."""
    left, healable = payload["changes_left"], payload["healable"]
    choices = ["y = approve the failing tests"]
    if healable:
        choices.append(f"h = try a repair ({', '.join(healable)})")
    if left:
        choices.append(f"any other text = what to change in the tests ({left} left)")
    choices.append("empty = go on without them")
    while True:
        answer = input(f"{'; '.join(choices)}: ").strip()
        if answer.lower() == "y":
            return {"approved": True, "reviewer": reviewer}
        if healable and answer.lower() == "h":
            return {"approved": False, "try_healing": True, "reviewer": reviewer}
        if not answer:
            return {"approved": False, "reviewer": reviewer}
        if left and len(answer) > 1:  # one letter is a typing mistake, not a change request
            return {
                "approved": False,
                "change_requested": True,
                "reviewer": reviewer,
                "comment": answer,
            }


def ask_about_change_plan(payload: Any, reviewer: str) -> dict[str, Any]:
    """Approve the change plan, have it corrected, or end the run."""
    left = payload["changes_left"]
    while True:
        answer = input(
            f"y = use the change plan; any other text = what to change in it ({left} left); "
            "empty or n = reject: "
        ).strip()
        if answer.lower() in ("y", "yes"):
            return {"approved": True, "reviewer": reviewer}
        if answer.lower() in ("", "n", "no"):
            return {"approved": False, "reviewer": reviewer}
        if len(answer) > 1:  # one letter is a typing mistake, not a change request
            return {
                "approved": False,
                "change_requested": True,
                "reviewer": reviewer,
                "comment": answer,
            }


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
    if payload["kind"] == "review_failures":
        return ask_about_failures(payload, reviewer)
    if payload["kind"] == "approve_change_plan" and payload.get("changes_left"):
        return ask_about_change_plan(payload, reviewer)
    answer = input(text.prompt()).strip().lower()  # anything but "y" = reject
    return {"approved": answer == "y", "reviewer": reviewer}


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
    if payload["kind"] == "review_failures":
        # no person looked: repair what can be repaired, but never accept failing tests
        heal = bool(payload["healable"])
        print(f"review_failures: {'try a repair' if heal else 'go on'} by policy {policy}")
        return {"approved": False, "try_healing": heal, "reviewer": f"policy:{policy}"}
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


def repo_check_line(state: WorkflowState) -> str:
    """The written tests, run in the repo's own style before any commit."""
    c = state.repo_check
    if c is None:
        return ""
    if not c.ran:
        return f"automation repo check: not run ({c.detail})"
    passed = sum(o.status == "passed" for o in c.outcomes)
    note = " (not committed)" if c.failed else ""
    why = f": {c.detail}" if c.detail else ""
    return f"automation repo check: {passed}/{len(c.outcomes)} passed{note}{why}"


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


def local_deps() -> EngineDeps:
    """Everything runs on this machine. Looked up here, at call time, so tests can replace a
    name of this module."""
    return EngineDeps(
        chat_model=get_chat_model,
        run=run_playwright,
        run_repo=run_repo_playwright,
        gate=run_gate,
        browser=playwright_tools,
        cli_explorer=make_cli_explorer,
        retriever=make_retriever,
        prepare_repo=prepare_repo,
        repo_retriever=open_repo_retriever,
        prepare_repo_suite=prepare_repo_suite,
        read_jira=read_jira_story,
        read_confluence=read_confluence_pages,
        target_problem=target_problem,
    )


def prompts_of(
    args: argparse.Namespace, settings: Settings, executing: bool
) -> dict[str, RenderedPrompt]:
    """Validate EVERY agent's operator values BEFORE any model is built or called."""
    interactive = sys.stdin.isatty() and not args.no_input
    values = parse_prompt_vars(args.prompt_var)
    return {
        agent: render_for(
            agent,
            values.get(agent, {}),
            interactive=interactive,
            ollama=settings.uses_ollama(MODEL_AGENT[agent]),
            settings=settings,
        )
        for agent in (EXECUTE_AGENTS if executing else tuple(AGENT_PROMPTS))
    }


def knowledge_command(argv: list[str]) -> int:
    """agentic-qa knowledge ingest FOLDER: only new or changed files are embedded."""
    from agentic_qa.knowledge.ingest import ingest_folder

    parser = argparse.ArgumentParser(prog="agentic-qa knowledge")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="index md, txt, pdf, json, html and csv files")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument("--index", type=Path, help="default: APP_KNOWLEDGE_CHROMA_DIR")
    ingest.add_argument("--collection", help="default: APP_KNOWLEDGE_COLLECTION")
    args = parser.parse_args(argv)
    settings = get_settings()
    index = args.index or settings.knowledge_chroma_dir
    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    if index is None:
        parser.error("give --index or set APP_KNOWLEDGE_CHROMA_DIR")
    collection = args.collection or settings.knowledge_collection
    try:
        result, total = ingest_folder(args.folder, index, collection, settings)
    except Exception as exc:  # the embedding service, or a file that can't be read
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INTEGRATION
    print(f"new or changed: {', '.join(result.indexed) or '-'} ({result.chunks} chunks)")
    print(f"unchanged: {len(result.unchanged)}; removed: {', '.join(result.removed) or '-'}")
    print(f"{index} now holds {total} chunks in {collection!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["knowledge"]:
        return knowledge_command(argv[1:])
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
    deps = local_deps()
    request = RunRequest(
        run_id=run_id,
        story_id=args.story_id or "",
        jira=args.jira,
        confluence=tuple(args.confluence),
        automation_repo=args.automation_repo,
        execute=args.execute,
        repo_tests=repo_tests,
        tests=tuple(args.test),
        db_facts=args.db_facts,
        file_defects=args.file_defects,
        commit=args.commit,
        stub=args.stub,
    )
    try:
        existing = find_existing(settings, request, deps)  # before any model is built
        try:
            request = dataclasses.replace(request, sources=tuple(local_sources(args)))
        except OSError as exc:
            parser.error(f"--story-file: {exc}")
        composed = compose(
            settings,
            request,
            deps,
            run_async=asyncio.run,
            prompts=None if args.stub else prompts_of(args, settings, executing),
            existing=existing,
        )
    except PromptVariableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_PROMPT_VARS
    except EngineError as exc:
        print(f"{'no scripts' if exc.kind == 'gate' else 'error'}: {exc}", file=sys.stderr)
        return EXIT_OF_PROBLEM[exc.kind]
    for note in composed.notes:
        print(note)
    if composed.start is None:
        raise RuntimeError("a new run has no start state")
    start, graph = composed.start, composed.graph(settings, make_checkpointer())
    story_id, story, versions = start.story_id, start.story, composed.versions
    tracer = build_tracer(settings, settings.secret_values())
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
        if rejected := exc.rejected_plans():
            kept = settings.sandbox_dir.resolve() / "_failed" / run_id / "rejected-change-plan.json"
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(rejected, encoding="utf-8")
            print(f"the refused plans: {kept}", file=sys.stderr)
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
    if line := repo_check_line(final):
        print(line)
    if trace.url:
        print(f"trace: {trace.url}")
    if not args.no_report:
        folder = run_folder(settings, final)
        md, _ = write_report(final, settings, folder)
        shown = md.relative_to(PROJECT_ROOT) if md.is_relative_to(PROJECT_ROOT) else md
        print(f"report: {shown} (+ report.html)")
        answers = finished_answers(
            final,
            status=ended_status(final),
            file_bugs=args.file_defects,
            open_pull_request=False,
            pr_off=CLI_PR_OFF,
        )
        short, _ = write_run_report(answers, folder, f"Run report: {final.story_id}")
        shown = short.relative_to(PROJECT_ROOT) if short.is_relative_to(PROJECT_ROOT) else short
        print(f"run report: {shown} (+ run-report.html)")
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
