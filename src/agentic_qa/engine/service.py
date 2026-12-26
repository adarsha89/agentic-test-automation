"""Run a composed workflow: start it, or resume it after a person answered.

    service = RunService(config, composed, checkpointer)
    outcome = await service.start()
    while outcome.question is not None:
        outcome = await service.resume(answer)     # minutes or days later, in any process

Both stop at the next human gate or at the end. With a database checkpointer nothing is kept
in memory between the two, so a paused run needs no worker (H3)."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from agentic_qa.engine.compose import Composed
from agentic_qa.engine.config import EngineConfig
from agentic_qa.graph import Workflow, run_config
from agentic_qa.state import WorkflowState

# called after every finished node with its name and the fields it changed
OnStep = Callable[[str, Mapping[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class Outcome:
    state: WorkflowState
    question: Mapping[str, Any] | None  # what a person must answer; None = the run ended
    interrupt_id: str = ""  # LangGraph's id of the paused step


class RunService:
    def __init__(
        self,
        config: EngineConfig,
        composed: Composed,
        checkpointer: BaseCheckpointSaver[Any],
        *,
        run_id: str,
        callbacks: Sequence[Any] = (),
        on_step: OnStep | None = None,
    ) -> None:
        self._composed = composed
        self._graph: Workflow = composed.graph(config, checkpointer)
        self._config = run_config(run_id, config)
        if callbacks:
            self._config["callbacks"] = list(callbacks)
        self._on_step = on_step

    async def start(self) -> Outcome:
        if self._composed.start is None:
            raise ValueError("composed with resume=True: call resume()")
        return await self._advance(self._composed.start)

    async def resume(self, answer: Mapping[str, Any] | None) -> Outcome:
        """The answer to the open question. None: go on from the last checkpoint, after the
        process that ran the workflow died between two nodes."""
        return await self._advance(None if answer is None else Command(resume=dict(answer)))

    async def current(self) -> Outcome:
        """What the checkpoint says, without running anything."""
        snapshot = await self._graph.aget_state(self._config)
        open_question = next((i for t in snapshot.tasks for i in t.interrupts), None)
        values = snapshot.values
        state = values if isinstance(values, WorkflowState) else WorkflowState(**values)
        if open_question is None:
            return Outcome(state, None)
        return Outcome(state, open_question.value, open_question.id)

    async def _advance(self, given: Any) -> Outcome:
        async for chunk in self._graph.astream(given, self._config, stream_mode="updates"):
            if self._on_step is None:
                continue
            for node, update in chunk.items():
                if node != "__interrupt__" and update:
                    await self._on_step(node, update)
        return await self.current()
