from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import pytest

from agentic_qa import observability as obs
from agentic_qa.config import Settings
from agentic_qa.state import QualityReport, WorkflowState


def test_tracing_is_off_by_default() -> None:
    tracer = obs.build_tracer(Settings(), [])
    assert isinstance(tracer, obs.NoopTracer)
    with tracer.run(run_id="r", story_id="K", story="s", metadata={}) as trace:
        assert trace.callbacks == [] and trace.url is None
        trace.finish(WorkflowState(run_id="r", story_id="K", story="s"))


def test_tracing_on_needs_both_keys() -> None:
    with pytest.raises(ValueError, match="LANGFUSE_SECRET_KEY"):
        Settings(tracing_enabled=True)


def test_the_masker_hides_every_secret() -> None:
    mask = obs.make_masker(["e2e-demo-password", "atl-token", "", "abc"])
    text = "typed e2e-demo-password with atl-token; abc stays (too short to mask safely)"
    assert mask(text) == "typed [REDACTED] with [REDACTED]; abc stays (too short to mask safely)"


class FakeRoot:
    trace_id = "t" * 32

    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kw: Any) -> None:
        self.updates.append(kw)


class FakeClient:
    def __init__(self) -> None:
        self.root = FakeRoot()
        self.started: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []

    @contextmanager
    def start_as_current_observation(self, **kw: Any) -> Iterator[FakeRoot]:
        self.started.append(kw)
        yield self.root

    def create_score(self, **kw: Any) -> None:
        self.scores.append(kw)

    def get_trace_url(self, *, trace_id: str) -> str:
        return f"https://langfuse.example/trace/{trace_id}"

    def flush(self) -> None:
        pass


def test_one_trace_per_run_with_scores_and_masked_input(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(obs, "propagate_attributes", lambda **kw: seen.update(kw) or nullcontext())
    handler = object()
    monkeypatch.setattr(obs, "CallbackHandler", lambda **_: handler)
    client = FakeClient()
    tracer = obs.LangfuseTracer(
        client,  # type: ignore[arg-type]
        public_key="pk",
        mask=obs.make_masker(["e2e-demo-password"]),
    )
    meta = obs.trace_metadata({"requirement": "requirement@v1#abc/def"})
    with tracer.run(
        run_id="r1", story_id="KAN-7", story="pw e2e-demo-password", metadata=meta
    ) as trace:
        assert trace.callbacks[0] is handler
        assert trace.url == f"https://langfuse.example/trace/{'t' * 32}"
        state = WorkflowState(
            run_id="r1",
            story_id="KAN-7",
            story="s",
            quality=QualityReport(scores={"pass_rate": 1.0}, summary="pass_rate=1.00"),
        )
        trace.finish(state)
    assert client.started[0]["input"] == "pw [REDACTED]"
    assert client.started[0]["name"] == obs.TRACE_NAME
    assert seen["session_id"] == "r1" and seen["trace_name"] == obs.TRACE_NAME
    assert seen["metadata"]["prompt.requirement"] == "requirement@v1#abc/def"
    assert client.scores == [
        {"trace_id": "t" * 32, "name": "pass_rate", "value": 1.0, "data_type": "NUMERIC"}
    ]
    assert client.root.updates[0]["output"]["quality"] == "pass_rate=1.00"
