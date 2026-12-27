"""Wire one run: which agents, tools, runners and gates it uses, and the state it starts from.

    request = RunRequest(run_id=…, story_id=…, sources=…)
    composed = compose(config, request, deps)        # validates everything before a model call
    composed = compose(config, request, deps, resume=True)   # the same wiring, nothing redone

Everything that touches the outside world is a field of `EngineDeps`: the terminal passes the
local functions, the server passes ones that run in an isolated container (H5, H6). The engine
never reads the environment, asks a question or prints: problems are raised as EngineError.
"""

import dataclasses
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, Literal

from ai_qe_core.prompts import PromptVariableError, RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

from agentic_qa.agents.automation import Explored, make_automation_node
from agentic_qa.agents.evaluation import make_evaluation_node
from agentic_qa.agents.execution import make_execution_node
from agentic_qa.agents.explore_cli import make_cli_explorer
from agentic_qa.agents.failure_analysis import make_failure_analysis_node
from agentic_qa.agents.flat_writer import make_flat_writer_node
from agentic_qa.agents.integrations import (
    make_commit_tests_node,
    make_draft_commit_node,
    make_draft_defects_node,
    make_file_defects_node,
    make_file_mismatch_bugs_node,
    make_seed_facts_node,
)
from agentic_qa.agents.orchestrator_worker import make_explore_scenarios_node
from agentic_qa.agents.repo_analysis import (
    MAX_ATTEMPTS,
    OLLAMA_MAX_ATTEMPTS,
    make_repo_analysis_node,
)
from agentic_qa.agents.repo_write import (
    make_apply_repo_changes_node,
    make_check_repo_changes_node,
    make_heal_changes_node,
    make_repo_write_node,
)
from agentic_qa.agents.requirement import make_requirement_node
from agentic_qa.agents.self_healing import make_apply_heal_node, make_self_healing_node
from agentic_qa.agents.stubs import stub_nodes
from agentic_qa.agents.test_design import make_test_design_node
from agentic_qa.agents.write_orchestrator_worker import make_write_scenarios_node
from agentic_qa.automation.gate import GateResult, run_gate
from agentic_qa.automation_repo import PreparedRepo, RepoError, reopen
from agentic_qa.automation_repo import open_retriever as open_repo_retriever
from agentic_qa.automation_repo import prepare as prepare_repo
from agentic_qa.automation_repo.suite import SuiteError
from agentic_qa.engine.config import MODEL_AGENTS, WRITE_AGENT, EngineConfig
from agentic_qa.engine.inputs import (
    ConfluenceReader,
    JiraReader,
    prepare_execution,
    prepare_repo_suite,
    read_confluence_pages,
    read_jira_story,
    target_problem,
)
from agentic_qa.execution.load import LoadedRun, LoadError, load_run
from agentic_qa.execution.repo_runner import list_tests, run_repo_playwright
from agentic_qa.execution.runner import RunOutput, run_playwright
from agentic_qa.graph import AgentNodes, AsyncNode, Entry, Node, Workflow, build_graph
from agentic_qa.healing.repo import repo_gate
from agentic_qa.integrations.confluence import ConfluenceError
from agentic_qa.integrations.jira import JiraError
from agentic_qa.integrations.sources import SourceText, capped, combine
from agentic_qa.knowledge import KnowledgeError, Retriever, make_retriever
from agentic_qa.llm import for_planning, for_writing, get_chat_model
from agentic_qa.prompts.registry import AGENT_PROMPTS, MODEL_AGENT, get_prompt, prompt_name
from agentic_qa.state import GeneratedScript, RepoSuite, TestPlan, WorkflowState
from agentic_qa.tools import mcp_servers
from agentic_qa.tools.mcp_client import ToolBoundaryError, ToolCallError, open_tools
from agentic_qa.tools.playwright_mcp import playwright_tools

# A run that starts at execution can reach only these agents (and prompts).
EXECUTE_AGENTS = ("failure_analysis", "self_healing")

ProblemKind = Literal["prompt", "target", "integration", "tests", "gate"]


class EngineError(RuntimeError):
    """The run can't start as asked. `kind` picks the CLI's exit code and the app's advice."""

    def __init__(self, kind: ProblemKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunRequest:
    """What one run should do. Holds no secret: the server stores it with the run."""

    run_id: str
    story_id: str = ""
    story_key: str | None = None  # the Jira issue the story came from
    jira: str | None = None  # read before the graph starts
    confluence: tuple[str, ...] = ()
    focus: str = ""  # "What to cover": the part of the story to test; "": all of it
    sources: tuple[SourceText, ...] = ()  # typed text and files, already read
    automation_repo: bool = False  # plan against, and write to, the team's repo
    execute: str | None = None  # re-run the tests of this earlier run
    repo_tests: bool = False  # run the team repo's own tests
    tests: tuple[str, ...] = ()  # with execute / repo_tests: which ones
    db_facts: bool = False
    file_defects: bool = False
    commit: bool = False
    stub: bool = False  # no model, no browser: for checks of the workflow itself

    @property
    def starts_at_execution(self) -> bool:
        return self.execute is not None or self.repo_tests


@dataclasses.dataclass(frozen=True, kw_only=True)
class EngineDeps:
    """The outside world, one function each. The defaults run everything on this machine."""

    chat_model: Callable[[EngineConfig, str], BaseChatModel] = get_chat_model
    run: Callable[[Path, EngineConfig], RunOutput] = run_playwright
    run_repo: Callable[[Path, EngineConfig, RepoSuite], RunOutput] = run_repo_playwright
    gate: Callable[[Path, Sequence[GeneratedScript], EngineConfig], GateResult] = run_gate
    gate_repo: Callable[[Path, Sequence[str], EngineConfig], GateResult] = repo_gate
    list_repo_tests: Callable[[Path, EngineConfig], dict[str, Any]] = list_tests
    browser: Callable[..., AbstractAsyncContextManager[list[BaseTool]]] = playwright_tools
    cli_explorer: Callable[
        [EngineConfig, RenderedPrompt], Callable[[TestPlan], Awaitable[Explored]]
    ] = make_cli_explorer
    retriever: Callable[[EngineConfig], Retriever] = make_retriever
    prepare_repo: Callable[[EngineConfig], PreparedRepo] = prepare_repo
    reopen_repo: Callable[[EngineConfig], PreparedRepo] = reopen
    repo_retriever: Callable[[EngineConfig], Retriever] = open_repo_retriever
    prepare_repo_suite: Callable[[EngineConfig, str, Sequence[str]], tuple[RepoSuite, Path]] = (
        prepare_repo_suite
    )
    read_jira: JiraReader = read_jira_story
    read_confluence: ConfluenceReader = read_confluence_pages
    target_problem: Callable[[EngineConfig], str | None] = target_problem
    # server mode: replaces the local-commit nodes with commit + push + pull request
    # and opens the repository changes as a draft pull request before their review
    publish: Callable[[EngineConfig, Path], Mapping[str, Node | AsyncNode]] | None = None
    linked_modules: bool = True  # False: the runner installs the repo's node_modules itself


@dataclasses.dataclass(frozen=True, kw_only=True)
class Existing:
    """The tests of a run that starts at execution."""

    loaded: LoadedRun | None = None
    suite: RepoSuite | None = None
    clone: Path | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class Composed:
    nodes: AgentNodes
    entry: Entry
    versions: Mapping[str, str]
    start: WorkflowState | None  # None: resumed, the checkpoint has the state
    notes: tuple[str, ...] = ()  # facts worth telling the user before the run starts

    def graph(self, config: EngineConfig, checkpointer: BaseCheckpointSaver[Any]) -> Workflow:
        return build_graph(
            self.nodes,
            checkpointer=checkpointer,
            max_heal_rounds=config.max_heal_rounds,
            max_clarification_rounds=config.max_clarification_rounds,
            heal_min_confidence=config.heal_min_confidence,
            entry=self.entry,
        )


# ---- prompts ---------------------------------------------------------------------------------


def render_prompt(
    agent: str, values: Mapping[str, str], *, ollama: bool, config: EngineConfig | None = None
) -> RenderedPrompt:
    """values win over what the configuration says about the application. Raises
    PromptVariableError when a required value is missing or a value is not allowed."""
    external = config is not None and config.target_kind == "external"
    subgraph = config is not None and config.uses_explore_subgraph
    spec = get_prompt(
        prompt_name(agent, ollama=ollama, external=external, explore_subgraph=subgraph)
    )
    resolved = dict(values)
    declared = {v.name for v in spec.variables}
    if config is not None:
        for name in ("target_app_description", "target_app_name", "max_scenarios"):
            if name in declared:
                resolved.setdefault(name, str(getattr(config, name)))
    return spec.render(resolved)


def render_prompts(
    config: EngineConfig, request: RunRequest, values: Mapping[str, Mapping[str, str]] | None = None
) -> dict[str, RenderedPrompt]:
    agents = EXECUTE_AGENTS if request.starts_at_execution else tuple(AGENT_PROMPTS)
    try:
        return {
            a: render_prompt(
                a,
                (values or {}).get(a, {}),
                ollama=config.uses_ollama(MODEL_AGENT[a]),
                config=config,
            )
            for a in agents
        }
    except PromptVariableError as exc:
        raise EngineError("prompt", str(exc)) from exc


def flat_prompts(config: EngineConfig) -> tuple[RenderedPrompt, RenderedPrompt]:
    """The flat writer's own (uses_flat_tests): the test, and the names of its methods."""
    external = config.target_kind == "external"
    spec = get_prompt(f"automation_flat_test{'_external' if external else ''}")
    app = {n: getattr(config, n) for n in ("target_app_name", "target_app_description")}
    return spec.render(app), get_prompt("automation_group_methods").render()


# ---- a run that starts with existing tests -----------------------------------------------------


def find_existing(config: EngineConfig, request: RunRequest, deps: EngineDeps) -> Existing:
    """Read (and check) the tests before any model is built."""
    if request.repo_tests:
        try:
            suite, clone = deps.prepare_repo_suite(config, request.run_id, request.tests)
        except RepoError as exc:
            raise EngineError("integration", str(exc)) from exc
        except (SuiteError, RuntimeError, OSError) as exc:
            raise EngineError("tests", f"--repo-tests: {exc}") from exc
        return Existing(suite=suite, clone=clone)
    if request.execute is not None:
        try:
            return Existing(loaded=load_run(config, request.execute, request.tests))
        except (LoadError, OSError) as exc:
            raise EngineError("tests", f"--execute {request.execute}: {exc}") from exc
    return Existing()


# ---- integrations --------------------------------------------------------------------------------


def integration_nodes(
    config: EngineConfig, request: RunRequest, deps: EngineDeps, clone: Path | None
) -> dict[str, Any]:
    """Step 11: only the integrations asked for; each server starts inside its node.
    clone: the automation repo this run writes to; a commit is then made there (D93), else
    into sandbox/test-repo (D62)."""
    nodes: dict[str, Any] = {}
    t = config.mcp_timeout_s
    if request.db_facts:
        nodes["seed_facts"] = make_seed_facts_node(
            lambda: open_tools(
                mcp_servers.db_server(config),
                allowed=mcp_servers.DB_TOOLS,
                required=mcp_servers.DB_TOOLS,
                timeout_s=t,
            )
        )
    if request.file_defects:
        mcp_servers.jira_writer(config)  # fails now if Jira is not configured

        def open_jira_writer() -> Any:
            return open_tools(
                mcp_servers.jira_writer(config),
                allowed=mcp_servers.JIRA_WRITE_TOOLS,
                required=frozenset({"jira_create_issue", "jira_search"}),
                timeout_s=t,
            )

        nodes["draft_defects"] = make_draft_defects_node(config)
        nodes["file_defects"] = make_file_defects_node(config, open_jira_writer)
        # bugs approved at "Review the tests", for the mismatches the writer reported
        nodes["file_mismatch_bugs"] = make_file_mismatch_bugs_node(config, open_jira_writer)
    if request.commit and deps.publish is not None:
        if clone is None:
            raise EngineError("integration", "a pull request needs an automation repository")
        # draft pull request at the repository-changes review, then the commit nodes
        nodes |= deps.publish(config, clone)
    elif request.commit:
        nodes["draft_commit"] = make_draft_commit_node(
            "automation_repo" if clone is not None else "test_repo"
        )
        nodes["commit_tests"] = make_commit_tests_node(
            config,
            lambda: open_tools(
                mcp_servers.git_server(config, clone),
                allowed=mcp_servers.GIT_TOOLS,
                required=mcp_servers.GIT_REQUIRED,
                timeout_s=t,
            ),
            clone,
        )
    return nodes


async def read_remote_sources(
    config: EngineConfig, request: RunRequest, deps: EngineDeps
) -> list[SourceText]:
    """Jira first (it is the story id and the defects' link target), then the pages."""
    out: list[SourceText] = []
    if request.jira:
        out.append(await deps.read_jira(config, request.jira))
    if request.confluence:
        out += await deps.read_confluence(config, request.confluence)
    return out


# ---- the whole run -----------------------------------------------------------------------

RunAsync = Callable[[Coroutine[Any, Any, list[SourceText]]], list[SourceText]]


def _real_nodes(
    config: EngineConfig,
    request: RunRequest,
    deps: EngineDeps,
    prompts: Mapping[str, RenderedPrompt],
    clone: Path | None,
    run_async: RunAsync,
    resume: bool,
) -> tuple[AgentNodes, list[SourceText], list[str]]:
    executing = request.starts_at_execution
    # No exploration, no RAG for existing tests. The runner starts its own ShopFlow (D29).
    if not executing and not resume and (problem := deps.target_problem(config)):
        raise EngineError("target", problem)
    try:  # opened (and checked) before any model
        retriever = None if executing else deps.retriever(config)
    except KnowledgeError as exc:
        raise EngineError("integration", f"knowledge base: {exc}") from exc

    notes: list[str] = []
    repo: PreparedRepo | None = None
    if request.automation_repo:  # cloned, indexed and profiled before any model call
        try:
            repo = deps.reopen_repo(config) if resume else deps.prepare_repo(config)
            repo_retriever = deps.repo_retriever(config)
        except RepoError as exc:
            raise EngineError("integration", str(exc)) from exc
        clone = repo.root
        if not resume:
            kind, files = repo.profile.kind, len(repo.profile.files)
            notes.append(f"automation repo: {kind}, {files} files ({repo.summary})")

    remote: list[SourceText] = []
    try:
        extra = integration_nodes(config, request, deps, clone)
        if not resume and (request.jira or request.confluence):  # the story is the graph's input
            remote = run_async(read_remote_sources(config, request, deps))
    except (
        mcp_servers.IntegrationConfigError,
        JiraError,
        ConfluenceError,
        ToolBoundaryError,
    ) as exc:
        raise EngineError("integration", str(exc)) from exc
    except ToolCallError as exc:
        raise EngineError("integration", f"reading a story source: {exc}") from exc

    # One model per agent: with USE_OLLAMA_MODEL=true every agent except the Automation
    # Agent runs on Ollama. Ollama-only workarounds follow each agent's own model.
    models = {
        a: deps.chat_model(config, a) for a in (EXECUTE_AGENTS if executing else MODEL_AGENTS)
    }
    on_ollama = config.uses_ollama("automation")
    wired: dict[str, Any] = {}
    if clone is not None:
        wired["apply_repo_changes"] = make_apply_repo_changes_node(clone)
        wired["check_repo_changes"] = make_check_repo_changes_node(
            config, clone, deps.run_repo, deps.list_repo_tests, linked=deps.linked_modules
        )
        if repo is None:  # --repo-tests (D91): approved heals -> a diff -> the clone
            wired["repo_write"] = make_heal_changes_node(config, clone)
    if repo is not None:
        wired["repo_analysis"] = make_repo_analysis_node(
            for_planning(models["repo_analysis"], config),
            prompts["repo_analysis"],
            root=repo.root,
            profile=repo.profile,
            retriever=repo_retriever,
            top_k=config.automation_top_k,
            max_chunks=config.automation_max_chunks,
            max_details=config.automation_max_details,
            max_attempts=(
                OLLAMA_MAX_ATTEMPTS if config.uses_ollama("repo_analysis") else MAX_ATTEMPTS
            ),
        )
        wired["repo_write"] = make_repo_write_node(
            for_writing(models["repo_write"], config),
            prompts["repo_write"],
            root=repo.root,
            profile=repo.profile,
            secrets=tuple(s.get_secret_value() for s in config.typed_secrets().values()),
            # D118: a small local model ends its answer after the first of several files
            file_prompt=(
                get_prompt("repo_write_file").render({"target_app_name": config.target_app_name})
                if config.uses_ollama("repo_write")
                else None
            ),
        )
    if retriever is not None:  # --execute never reaches these: they stay stubs
        wired["requirement"] = make_requirement_node(
            models["requirement"], prompts["requirement"], ollama=config.uses_ollama("requirement")
        )
        wired["test_design"] = make_test_design_node(
            for_planning(models["test_design"], config),
            prompts["test_design"],
            retriever=retriever,
            top_k=config.knowledge_top_k,
            max_chunks=config.knowledge_max_chunks,
        )
        if config.uses_explore_subgraph:  # server runs on Ollama: explore before writing
            wired["explore_scenarios"] = make_explore_scenarios_node(
                models["automation"],
                prompts["automation_explore"],
                settings=config,
                tools_factory=lambda text: deps.browser(config, text, ollama=on_ollama),
            )
        # with the subgraph this node only writes, so it can have a model of its own
        write_model = (
            deps.chat_model(config, WRITE_AGENT)
            if config.write_llm_provider is not None
            else models["automation"]
        )
        wired["automation"] = make_automation_node(
            write_model,
            prompts["automation_explore"],
            prompts["automation_write"],
            settings=config,
            tools_factory=lambda plan_text: deps.browser(config, plan_text, ollama=on_ollama),
            gate=deps.gate,
            retriever=retriever,
            ollama=config.uses_ollama(WRITE_AGENT),
            explorer=(  # D97: the claude CLI explores only when the switch is on
                deps.cli_explorer(config, prompts["automation_explore"])
                if config.use_claude_cli_model
                else None
            ),
            explored_before=config.uses_explore_subgraph,
            # The writer checks doubtful locators in the browser (2026-12-19). Not the claude
            # CLI model: it runs its own loop and never returns a LangChain tool call (llm_cli).
            write_tools=config.max_write_tool_calls > 0 and not config.use_claude_cli_model,
        )
        if config.uses_flat_tests:  # the same worker, another way of writing
            wired["automation"] = make_flat_writer_node(
                write_model,
                *flat_prompts(config),
                settings=config,
                gate=deps.gate,
                retriever=retriever,
                ollama=config.uses_ollama(WRITE_AGENT),
            )
        if config.uses_explore_subgraph:  # one worker per test case, then one merged suite
            wired["automation"] = make_write_scenarios_node(
                wired["automation"], settings=config, gate=deps.gate
            )
    nodes = dataclasses.replace(
        stub_nodes(),
        **wired,
        execution=make_execution_node(config, run=deps.run, run_repo=deps.run_repo),
        failure_analysis=make_failure_analysis_node(
            models["failure_analysis"], prompts["failure_analysis"], config
        ),
        self_healing=make_self_healing_node(
            config,
            models["self_healing"],
            prompts["self_healing"],
            run=deps.run,
            gate=deps.gate,
            run_repo=deps.run_repo,
            gate_repo=deps.gate_repo,
        ),
        apply_heal=make_apply_heal_node(config),
        evaluation=make_evaluation_node(),
        **extra,
    )
    return nodes, remote, notes


def compose(
    config: EngineConfig,
    request: RunRequest,
    deps: EngineDeps,
    *,
    run_async: RunAsync,
    prompts: Mapping[str, RenderedPrompt] | None = None,
    existing: Existing | None = None,
    resume: bool = False,
) -> Composed:
    """run_async runs the story-source readers (asyncio.run where there is no event loop)."""
    entry: Entry = "execution" if request.starts_at_execution else "story"
    nodes, versions = stub_nodes(), dict[str, str]()
    remote, notes = list[SourceText](), list[str]()
    if resume:
        # the clone of a --repo-tests run is where the first start put it
        clone = config.automation_repo_dir if request.repo_tests else None
        existing = Existing(clone=clone)
    elif existing is None:
        existing = find_existing(config, request, deps)
    if request.stub:
        if request.jira or request.confluence or request.automation_repo:
            raise EngineError(
                "integration",
                "--jira, --confluence and --automation-repo need the real agents (not --stub)",
            )
    else:
        prompts = prompts if prompts is not None else render_prompts(config, request)
        nodes, remote, notes = _real_nodes(
            config, request, deps, prompts, existing.clone, run_async, resume
        )
        versions = {agent: p.version_id for agent, p in prompts.items()}
    if resume:
        return Composed(nodes=nodes, entry=entry, versions=versions, start=None)

    parts = [*remote, *request.sources]
    if config.uses_ollama("requirement"):  # Ollama only (ollama-fixes 1.12): cap each source
        parts = [capped(p) for p in parts]
    story_id = request.jira or request.story_id
    suite, loaded = existing.suite, existing.loaded
    if suite is not None:  # approve_scripts shows the suite (D89)
        story_id = request.story_id or "repo-tests"
        at = suite.repo_commit[:12]
        story = f"Automation repo tests at {at}: " + "; ".join(
            f"{t.file} > {t.title}" for t in suite.tests
        )
        notes.append(f"repo tests: {len(suite.tests)} selected at {at}")
        notes += [f"  {t.test_id}  {t.file} > {t.title}" for t in suite.tests]
    elif loaded is not None:  # the state starts where approve_scripts expects it
        gate = None if request.stub else deps.gate
        if problem := prepare_execution(config, loaded, request.run_id, gate):
            raise EngineError("gate", f"{request.execute} no longer passes the {problem}")
        planned = loaded.plan.story_id if loaded.plan else ""
        story_id = request.story_id or planned or f"rerun-{loaded.source[:12]}"
        tests = ", ".join(s.path for s in loaded.scripts)
        story = f"Re-run of run {loaded.source}: {tests}"
        notes.append(f"execute: {len(loaded.scripts)} tests from run {loaded.source} ({tests})")
    else:
        story = combine(parts)
    start = WorkflowState(
        run_id=request.run_id,
        story_id=story_id,
        story=story,
        focus=request.focus,
        story_key=request.story_key or request.jira,
        sources=tuple(p.source for p in parts),
        prompt_versions=versions,
        entry=entry,
        plan=loaded.plan if loaded else None,
        scripts=loaded.scripts if loaded else (),
        pages=loaded.pages if loaded else (),
        repo_suite=suite,
    )
    return Composed(nodes=nodes, entry=entry, versions=versions, start=start, notes=tuple(notes))
