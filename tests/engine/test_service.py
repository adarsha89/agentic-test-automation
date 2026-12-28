"""RunService: a run stops at each gate and goes on later, in another process."""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agentic_qa.config import Settings
from agentic_qa.engine.compose import EngineDeps, EngineError, RunRequest, compose
from agentic_qa.engine.config import MODEL_AGENTS, EngineConfig
from agentic_qa.engine.service import RunService
from agentic_qa.graph import make_checkpointer
from agentic_qa.integrations.sources import make_source
from tests.fakes import fake_model

YES = {"approved": True, "reviewer": "qa"}


def request(run_id: str = "a" * 32) -> RunRequest:
    source = make_source("text", "inline", "As a user I can log in")
    return RunRequest(run_id=run_id, story_id="S1", sources=(source,), stub=True)


def service(saver: InMemorySaver, *, resume: bool = False, **kwargs: Any) -> RunService:
    config = Settings()
    r = request()
    composed = compose(config, r, EngineDeps(), run_async=asyncio.run, resume=resume)
    return RunService(config, composed, saver, run_id=r.run_id, **kwargs)


async def test_a_paused_run_goes_on_in_a_new_process() -> None:
    saver = make_checkpointer()
    steps: list[str] = []

    async def on_step(node: str, _: Mapping[str, Any]) -> None:
        steps.append(node)

    first = await service(saver, on_step=on_step).start()
    assert first.question is not None and first.question["kind"] == "approve_scripts"
    assert steps == ["requirement", "test_design", "automation"]

    later = service(saver, resume=True, on_step=on_step)  # a new object: nothing in memory
    assert (await later.current()).question == first.question
    done = await later.resume(YES)
    assert done.question is None and done.state.execution is not None
    assert steps[-3:] == ["approve_scripts", "execution", "evaluation"]
    assert [e.node for e in done.state.events] == steps  # nothing ran twice


async def test_a_new_run_must_start_and_a_resumed_one_must_not() -> None:
    with pytest.raises(ValueError, match=r"resume\(\)"):
        await service(make_checkpointer(), resume=True).start()


def test_problems_have_a_kind() -> None:
    r = RunRequest(run_id="b" * 32, execute="c" * 32, stub=True)
    with pytest.raises(EngineError) as exc:
        compose(Settings(), r, EngineDeps(), run_async=asyncio.run)
    assert exc.value.kind == "tests"
    deps = EngineDeps(target_problem=lambda _c: "the app is down")
    with pytest.raises(EngineError) as exc:
        compose(Settings(), RunRequest(run_id="d" * 32, story_id="S"), deps, run_async=asyncio.run)
    assert exc.value.kind == "target"


async def test_two_runs_at_once_share_no_file(sandbox_settings: Settings) -> None:
    """Real agents' files, two work folders, interleaved."""
    from agentic_qa.automation.writer import run_dir, write_scripts
    from agentic_qa.state import GeneratedScript
    from tests.data.generated_specs import GOOD_SC1

    async def one(name: str) -> Path:
        config = sandbox_settings.in_work_dir(sandbox_settings.sandbox_dir / name)
        folder = run_dir(config, "e" * 32)  # the same run id on purpose
        code = GOOD_SC1.replace("SC-1: ", f"SC-1: {name} ")
        script = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=code)
        await asyncio.to_thread(write_scripts, folder, [script])
        return folder

    a, b = await asyncio.gather(one("a"), one("b"))
    assert "SC-1: a " in (a / "sc-1.spec.ts").read_text()
    assert "SC-1: b " in (b / "sc-1.spec.ts").read_text()


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("own", [False, True])
def test_only_the_writer_gets_the_write_model(
    own: bool, flat: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: dict[str, Any] = {}
    seen: dict[str, Any] = {}

    def chat_model(config: EngineConfig, agent: str) -> Any:
        return built.setdefault(agent, fake_model())

    def explore(model: Any, *_: Any, **__: Any) -> Any:
        seen["explore"] = model

    def write(model: Any, *_: Any, **kwargs: Any) -> Any:
        seen["write"], seen["ollama"] = model, kwargs["ollama"]

    monkeypatch.setattr("agentic_qa.engine.compose.make_explore_scenarios_node", explore)
    writer = "make_flat_writer_node" if flat else "make_automation_node"
    monkeypatch.setattr(f"agentic_qa.engine.compose.{writer}", write)
    values: dict[str, Any] = {"llm_provider": "ollama", "chat_model": "m", "explore_subgraph": True}
    values["flat_tests"] = flat
    if own:
        values |= {"write_llm_provider": "openai", "write_chat_model": "w", "openai_api_key": "k"}
    source = make_source("text", "inline", "As a user I can log in")
    compose(
        EngineConfig.model_validate(values),
        RunRequest(run_id="f" * 32, story_id="S1", sources=(source,)),
        EngineDeps(chat_model=chat_model, target_problem=lambda _c: None),
        run_async=asyncio.run,
    )
    assert seen["explore"] is built["automation"]
    assert seen["write"] is built["automation_write" if own else "automation"]
    assert seen["ollama"] is not own
    assert set(built) == {*MODEL_AGENTS, *(("automation_write",) if own else ())}


def test_planning_and_the_repo_files_get_their_own_answer_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D124: a spec with 6 tests was cut off at the general limit three times (SHOP-15)."""
    seen: dict[str, Any] = {}
    for agent in ("requirement", "test_design", "repo_analysis", "repo_write"):

        def node(model: Any, *_: Any, agent: str = agent, **__: Any) -> Any:
            seen[agent] = model.num_predict

        monkeypatch.setattr(f"agentic_qa.engine.compose.make_{agent}_node", node)
    config = EngineConfig(
        llm_provider="ollama",
        chat_model="m",
        ollama_num_predict=4000,
        ollama_plan_num_predict=8000,
        ollama_write_num_predict=10_000,
    )
    files = SimpleNamespace(kind="playwright", files=())
    repo: Any = SimpleNamespace(root=tmp_path, profile=files, summary="")
    no_retriever: Any = None
    source = make_source("text", "inline", "As a user I can log in")
    compose(
        config,
        RunRequest(run_id="f" * 32, story_id="S1", sources=(source,), automation_repo=True),
        EngineDeps(
            target_problem=lambda _c: None,
            prepare_repo=lambda _c: repo,
            repo_retriever=lambda _c: no_retriever,
        ),
        run_async=asyncio.run,
    )
    assert seen == {
        "requirement": 4000,
        "test_design": 8000,
        "repo_analysis": 8000,
        "repo_write": 10_000,
    }


@pytest.mark.parametrize(("provider", "alone"), [("ollama", True), ("anthropic", False)])
def test_only_ollama_writes_one_test_case_at_a_time(
    monkeypatch: pytest.MonkeyPatch, provider: str, alone: bool
) -> None:
    seen: dict[str, Any] = {"wrapped": False}

    def explore(*_: Any, **__: Any) -> Any:
        seen["explored"] = True

    def write(*_: Any, **kwargs: Any) -> Any:
        seen["explored_before"] = kwargs["explored_before"]

    def wrap(*_: Any, **__: Any) -> Any:
        seen["wrapped"] = True

    monkeypatch.setattr("agentic_qa.engine.compose.make_explore_scenarios_node", explore)
    monkeypatch.setattr("agentic_qa.engine.compose.make_automation_node", write)
    monkeypatch.setattr("agentic_qa.engine.compose.make_write_scenarios_node", wrap)
    config = EngineConfig.model_validate(
        {
            "llm_provider": provider,
            "chat_model": "m",
            "anthropic_api_key": "k",
            "explore_subgraph": True,
        }
    )
    compose(
        config,
        RunRequest(
            run_id="f" * 32,
            story_id="S1",
            sources=(make_source("text", "inline", "As a user I can log in"),),
        ),
        EngineDeps(chat_model=lambda _c, _a: fake_model(), target_problem=lambda _c: None),
        run_async=asyncio.run,
    )
    assert seen == {"explored": True, "explored_before": True, "wrapped": alone}
