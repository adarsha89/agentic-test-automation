"""One customer run of the hosted app, driven like the worker drives it (worker/runs.py):
workspace settings -> engine_config() -> compose() -> RunService, with a scripted person
answering the review screens. No API, queue or container: tests/server covers those.

    black box   screens, results, status: what the customer reads on the run page
    white box   state, updates: what the agents did to get there

Agents run on local Ollama. To measure the prompts hosted customers get (costs money):

    EVAL_AGENT_PROVIDER=anthropic EVAL_AGENT_MODEL=<model> ANTHROPIC_API_KEY=... \
        uv run --group eval pytest -m eval evaluation/test_customer_blackbox.py -s
"""

import asyncio
import dataclasses
import os
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_qa.agents.stubs import stub_nodes
from agentic_qa.automation.writer import run_dir, write_scripts, write_snapshots
from agentic_qa.engine.compose import EngineDeps, RunRequest, compose
from agentic_qa.engine.config import SANDBOX_ROOT, EngineConfig
from agentic_qa.engine.service import RunService
from agentic_qa.execution.throwaway import throwaway_app
from agentic_qa.graph import make_checkpointer
from agentic_qa.integrations.sources import SourceText, make_source
from agentic_qa.state import WorkflowState
from agentic_qa_server.schemas import Target, WorkspaceConfig
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.config import engine_config
from agentic_qa_server.worker.review import final_status, results, review
from tests.data.failures import V1_PAGES
from tests.data.healing import PAGES, SCRIPTS

PROVIDER = os.environ.get("EVAL_AGENT_PROVIDER", "ollama")
MODEL = os.environ.get("EVAL_AGENT_MODEL", "qwen2.5:14b-instruct" if PROVIDER == "ollama" else "")
KEY = os.environ.get(f"{PROVIDER.upper()}_API_KEY", "")
# Exploring and writing one test takes a local model 20-30 minutes (ServerSettings)
FULL_RUN = os.environ.get("EVAL_FULL_RUN") == "1"
WHO = "eval-customer"
MAX_SCREENS = 12  # a run that keeps asking is stopped, never answered for ever

YES: Mapping[str, Any] = {"approved": True, "reviewer": WHO}
NO: Mapping[str, Any] = {"approved": False, "reviewer": WHO}
REPAIR: Mapping[str, Any] = {**NO, "try_healing": True}

Screen = Mapping[str, Any]
Person = Callable[[Screen], Mapping[str, Any]]


@dataclasses.dataclass(frozen=True)
class CustomerRun:
    screens: tuple[Screen, ...]  # every review screen, in order, as the web app gets it
    results: Mapping[str, Any]  # the run page at the end
    status: str
    state: WorkflowState
    updates: tuple[tuple[str, Mapping[str, Any]], ...]  # (node, what it changed), in order

    def screen(self, kind: str) -> list[Screen]:
        return [s for s in self.screens if s["kind"] == kind]

    @property
    def steps(self) -> list[str]:
        return [node for node, _ in self.updates]


@dataclasses.dataclass(frozen=True)
class PlanCase:
    """A customer describes what to test; the run stops at the first look at the tests."""

    id: str
    story: str
    files: Mapping[str, str] = dataclasses.field(default_factory=dict)  # uploads: name -> text
    focus: str = ""  # "What to cover"
    answer: str = ""  # what the customer answers when asked; "" = must not be asked
    must_plan: tuple[str, ...] = ()  # texts the test cases must hold
    must_not_plan: tuple[str, ...] = ()

    @property
    def asked_for(self) -> str:
        """Everything the customer said, for the judge."""
        parts = [f"story: {self.story}", *(f"file {n}: {t}" for n, t in self.files.items())]
        parts += [f"what to cover: {self.focus}"] if self.focus else []
        parts += [f"answer to the open question: {self.answer}"] if self.answer else []
        return "\n\n".join(parts)


PLAN_CASES = (
    PlanCase(
        "clear-story",
        "A standard user logs in on the login page with a username and password and lands on the "
        'products page with the heading "Products". A locked-out user who tries to log in stays '
        'on the login page and sees the error "Epic sadface: Sorry, this user has been locked '
        'out."',
        must_plan=("Products", "this user has been locked out"),
        must_not_plan=("checkout", "cart"),
    ),
    PlanCase(
        "what-to-cover",
        "A logged-in user can add a product to the cart, and the cart badge shows the number of "
        "items. A logged-in user can log out from the menu and then sees the login page.",
        focus="Only logging out",
        must_plan=("log",),
        must_not_plan=("badge",),
    ),
    PlanCase(
        "missing-value",
        "A customer with a large order gets a discount on the item total. The cart shows the "
        "discount.",
        answer="An item total of 50.00 USD or more gets a 10 % discount. Below that there is none.",
        must_plan=("50", "10"),
    ),
    PlanCase(
        "sources-disagree",
        'Logging in with an empty username shows the error "Username is required".',
        files={"release-notes.txt": 'An empty username at login shows "Enter your username".'},
        answer='The release notes are right: the error is "Enter your username".',
        must_plan=("Enter your username",),
    ),
)


@dataclasses.dataclass(frozen=True)
class RerunCase:
    """A customer runs yesterday's green tests again, after the app changed."""

    id: str
    bugs: str = ""
    variant: str = "v1"


RERUN_CASES = (
    RerunCase("unchanged-app"),
    RerunCase("product-bug", bugs="cart_badge_off_by_one"),
    RerunCase("changed-ui", variant="v2"),
)
_DONE: dict[str, CustomerRun] = {}  # each run happens once; both suites look at it


def server_settings() -> ServerSettings:
    if PROVIDER != "ollama" and not (MODEL and KEY):
        raise ValueError(f"EVAL_AGENT_PROVIDER={PROVIDER} needs EVAL_AGENT_MODEL and its API key")
    return ServerSettings.model_validate(
        {
            "database_url": "postgresql+psycopg://not-used",
            "llm_provider": PROVIDER,
            "chat_model": MODEL,
            "ollama_base_url": "http://localhost:11434",
            # The server's 32k makes a 14B model 22 GB: on a 24 GB Mac a part runs on the CPU, and
            # one call took 5 min. Plan and rerun prompts are far below 16k; writing is not.
            **({} if FULL_RUN else {"ollama_num_ctx": 16_384}),
            **({f"{PROVIDER}_api_key": KEY} if PROVIDER != "ollama" else {}),
        }
    )


def customer_config(root: Path, run_id: str, *, variant: str = "v1") -> EngineConfig:
    """The demo shop's workspace, as the worker reads it."""
    workspace = WorkspaceConfig(
        target=Target.model_validate({"demo_variant": variant}), max_heal_rounds=3
    )
    config = engine_config(server_settings(), workspace, {}, run_id=uuid.UUID(run_id))
    return config.in_work_dir(root)


def person(*, answer: str = "", tests: Mapping[str, Any] = YES) -> Person:
    """Answers each screen the way a customer who wants a green suite would."""

    def decide(screen: Screen) -> Mapping[str, Any]:
        match screen["kind"]:
            case "clarify_requirement":
                return {"answer": answer or "Use what the story says.", "reviewer": WHO}
            case "approve_scripts":
                return tests
            case "review_failures":
                return REPAIR if screen["healable"] else NO
            case "approve_heal":
                return YES
        return NO  # nothing else is written, filed or pushed by an eval

    return decide


def drive(
    config: EngineConfig, request: RunRequest, answers: Person, *, plan_only: bool = False
) -> CustomerRun:
    composed = compose(
        config, request, EngineDeps(target_problem=lambda _c: None), run_async=asyncio.run
    )
    if plan_only:  # up to "Review the tests": no browser, no test code
        stub = stub_nodes()
        nodes = dataclasses.replace(
            composed.nodes, explore_scenarios=stub.explore_scenarios, automation=stub.automation
        )
        composed = dataclasses.replace(composed, nodes=nodes)
    screens: list[Screen] = []
    updates: list[tuple[str, Mapping[str, Any]]] = []

    async def on_step(node: str, update: Mapping[str, Any]) -> None:
        updates.append((node, update))

    async def go() -> WorkflowState:
        service = RunService(
            config, composed, make_checkpointer(), run_id=request.run_id, on_step=on_step
        )
        outcome = await service.start()
        while outcome.question is not None:
            if len(screens) == MAX_SCREENS:
                raise RuntimeError(f"still asking after {MAX_SCREENS} screens")
            screens.append(review(outcome.question, outcome.state))
            outcome = await service.resume(answers(screens[-1]))
        return outcome.state

    state = asyncio.run(go())
    return CustomerRun(tuple(screens), results(state), final_status(state), state, tuple(updates))


def _new_id() -> str:
    return uuid.uuid4().hex


def _sources(case: PlanCase) -> tuple[SourceText, ...]:
    files: Sequence[SourceText] = [make_source("file", n, t) for n, t in case.files.items()]
    return (make_source("text", "inline", case.story), *files)


def plan_run(case: PlanCase) -> CustomerRun:
    if case.id not in _DONE:
        run_id = _new_id()
        root = SANDBOX_ROOT / "work" / f"eval-{run_id}"
        request = RunRequest(
            run_id=run_id, story_id=f"run-{run_id[:8]}", sources=_sources(case), focus=case.focus
        )
        try:
            _DONE[case.id] = drive(
                customer_config(root, run_id),
                request,
                person(answer=case.answer, tests=NO),
                plan_only=True,
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return _DONE[case.id]


def rerun(case: RerunCase) -> CustomerRun:
    """Two runs in one workspace: green on the old app (it leaves the page snapshots a repair
    needs), then the same tests on the app of this case."""
    if case.id not in _DONE:
        saved, green, again = _new_id(), _new_id(), _new_id()
        root = SANDBOX_ROOT / "work" / f"eval-{again}"
        try:
            old = customer_config(root, green)
            folder = run_dir(old, saved)
            write_scripts(folder, SCRIPTS, PAGES)
            write_snapshots(folder, V1_PAGES)
            first = drive(old, RunRequest(run_id=green, execute=saved), person())
            if first.results["summary"] != "2 of 2 passed":
                raise RuntimeError(f"the tests are not green to begin with: {first.results}")
            # the hosted demo can't seed a bug from its settings: the engine's own switch
            new = customer_config(root, again, variant=case.variant).model_copy(
                update={"target_bugs": case.bugs}
            )
            _DONE[case.id] = drive(new, RunRequest(run_id=again, execute=green), person())
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return _DONE[case.id]


def full_run() -> CustomerRun:
    """Story -> plan -> browser -> test code -> approval -> real run (EVAL_FULL_RUN=1)."""
    case = PLAN_CASES[0]
    key = f"full {case.id}"
    if key not in _DONE:
        run_id = _new_id()
        root = SANDBOX_ROOT / "work" / f"eval-{run_id}"
        config = customer_config(root, run_id)
        request = RunRequest(run_id=run_id, story_id=f"run-{run_id[:8]}", sources=_sources(case))
        try:
            with throwaway_app(config) as url:  # explored here; tests get a fresh copy each run
                live = EngineConfig.model_validate({**dict(config), "target_base_url": url})
                _DONE[key] = drive(live, request, person(answer=case.answer))
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return _DONE[key]
