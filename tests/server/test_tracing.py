"""Langfuse tracing of hosted runs: one switch for the whole app, one client per worker, and
every secret of every run being traced masked until its spans were flushed."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_qa.observability import LangfuseTracer, NoopTracer, RunTrace
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker import tracing
from agentic_qa_server.worker.tracing import LiveSecrets, WorkerTracer, build_worker_tracer

DB = {"database_url": "postgresql+psycopg://u:p@db/agentic_qa"}


def settings(**values: Any) -> ServerSettings:
    return ServerSettings.model_validate({**DB, **values})


def test_tracing_is_off_by_default_and_then_needs_no_client() -> None:
    tracer = build_worker_tracer(settings())
    assert isinstance(tracer._tracer, NoopTracer)


async def test_an_off_tracer_gives_no_callbacks() -> None:
    async with WorkerTracer.off().run(
        ["pw-of-run"], run_id="r", story_id="K", story="s", metadata={}
    ) as trace:
        assert trace.callbacks == [] and trace.url is None


def test_tracing_on_needs_both_keys() -> None:
    with pytest.raises(ValidationError, match="SERVER_LANGFUSE_SECRET_KEY"):
        settings(tracing_enabled=True, langfuse_public_key="pk-lf-1")


def test_one_switch_builds_one_client_for_every_run(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []

    def fake_langfuse(**kw: Any) -> object:
        made.append(kw)
        return object()

    monkeypatch.setattr(tracing, "Langfuse", fake_langfuse)
    tracer = build_worker_tracer(
        settings(
            tracing_enabled=True,
            langfuse_public_key="pk-lf-1",
            langfuse_secret_key="sk-lf-secret",
            anthropic_api_key="sk-ant-key",
        )
    )
    assert isinstance(tracer._tracer, LangfuseTracer)
    assert len(made) == 1
    assert made[0]["base_url"] == "http://host.docker.internal:3000"
    assert made[0]["environment"] == "hosted-local"
    assert made[0]["mask_otel_spans"] is not None
    # the server's own keys are masked in every trace, whatever run is going on
    assert tracer.secrets.mask("sk-lf-secret sk-ant-key") == "[REDACTED] [REDACTED]"


def test_the_secrets_of_every_run_being_traced_are_masked() -> None:
    live = LiveSecrets(["server-key"])
    a = live.hold(["pw-of-run-a", "shared-jira-token"])
    b = live.hold(["pw-of-run-b", "shared-jira-token", ""])
    text = "pw-of-run-a pw-of-run-b shared-jira-token server-key"
    assert live.mask(text) == "[REDACTED] [REDACTED] [REDACTED] [REDACTED]"
    live.release(a)  # run a ended: b still uses the shared token
    assert live.mask(text) == "pw-of-run-a [REDACTED] [REDACTED] [REDACTED]"
    live.release(b)
    assert live.mask(text) == "pw-of-run-a pw-of-run-b shared-jira-token [REDACTED]"


class FakeTracer:
    """Checks what the exporter would mask at the moment of the flush."""

    def __init__(self, secrets: LiveSecrets) -> None:
        self.secrets = secrets
        self.masked_at_flush: str | None = None
        self.started: list[dict[str, Any]] = []

    @contextmanager
    def run(
        self, *, run_id: str, story_id: str, story: str, metadata: Mapping[str, str]
    ) -> Iterator[RunTrace]:
        self.started.append({"run_id": run_id, "metadata": dict(metadata)})
        yield RunTrace(callbacks=[])

    def flush(self) -> None:
        self.masked_at_flush = self.secrets.mask("target pw-of-run")


async def test_a_runs_secrets_are_dropped_only_after_its_spans_were_flushed() -> None:
    live = LiveSecrets()
    fake = FakeTracer(live)
    tracer = WorkerTracer(fake, live)
    async with tracer.run(
        ["pw-of-run"], run_id="r1", story_id="K", story="s", metadata={"org": "o1"}
    ):
        assert live.mask("pw-of-run") == "[REDACTED]"
    assert fake.masked_at_flush == "target [REDACTED]"
    assert live.mask("pw-of-run") == "pw-of-run"
    assert fake.started == [{"run_id": "r1", "metadata": {"org": "o1"}}]


async def test_a_failing_run_is_still_flushed_and_released() -> None:
    live = LiveSecrets()
    fake = FakeTracer(live)
    with pytest.raises(RuntimeError, match="boom"):
        async with WorkerTracer(fake, live).run(
            ["pw-of-run"], run_id="r", story_id="K", story="s", metadata={}
        ):
            raise RuntimeError("boom")
    assert fake.masked_at_flush == "target [REDACTED]"
    assert live.mask("pw-of-run") == "pw-of-run"
