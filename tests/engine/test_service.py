"""RunService: a run stops at each gate and goes on later, in another process."""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agentic_qa.config import Settings
from agentic_qa.engine.compose import EngineDeps, EngineError, RunRequest, compose
from agentic_qa.engine.service import RunService
from agentic_qa.graph import make_checkpointer
from agentic_qa.integrations.sources import make_source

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
