"""Langfuse tracing of hosted runs: one switch for the whole app (SERVER_TRACING_ENABLED).

One Langfuse client per worker process, built at start. The SDK keeps one client per public key
and masks spans when it exports them: in a background thread, in batches that can mix runs. So
the masker can't belong to one run. It hides the secrets of every run being traced right now
(plus the server's own keys), and a run's secrets are dropped only after its spans were flushed.
Masking another run's secret too is harmless; missing one is not.
"""

import asyncio
import threading
from collections import Counter
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager

from langfuse import Langfuse

from agentic_qa.observability import (
    LangfuseTracer,
    NoopTracer,
    RunTrace,
    Tracer,
    make_masker,
    make_span_masker,
)
from agentic_qa_server.settings import ServerSettings


class LiveSecrets:
    """The secrets of the runs traced now. Two runs may share a value: it is counted."""

    def __init__(self, fixed: Sequence[str] = ()) -> None:
        self._lock = threading.Lock()
        self._fixed = tuple(fixed)
        self._held: Counter[str] = Counter()
        self._mask = make_masker(self._fixed)

    def mask(self, text: str) -> str:
        return self._mask(text)  # called from the exporter's thread

    def hold(self, secrets: Sequence[str]) -> list[str]:
        values = [s for s in dict.fromkeys(secrets) if s]
        with self._lock:
            self._held.update(values)
            self._rebuild()
        return values

    def release(self, values: Sequence[str]) -> None:
        with self._lock:
            self._held.subtract(values)
            self._held = +self._held  # drops the values no run holds any more
            self._rebuild()

    def _rebuild(self) -> None:
        self._mask = make_masker([*self._fixed, *self._held])


class WorkerTracer:
    def __init__(self, tracer: Tracer, secrets: LiveSecrets) -> None:
        self._tracer, self.secrets = tracer, secrets

    @classmethod
    def off(cls) -> "WorkerTracer":
        return cls(NoopTracer(), LiveSecrets())

    @asynccontextmanager
    async def run(
        self,
        secrets: Sequence[str],
        *,
        run_id: str,
        story_id: str,
        story: str,
        metadata: Mapping[str, str],
    ) -> AsyncIterator[RunTrace]:
        held = self.secrets.hold(secrets)
        try:
            with self._tracer.run(
                run_id=run_id, story_id=story_id, story=story, metadata=metadata
            ) as trace:
                yield trace
        finally:
            try:
                # export this run's spans while its secrets are still masked
                await asyncio.to_thread(self._tracer.flush)
            finally:
                self.secrets.release(held)


def build_worker_tracer(settings: ServerSettings) -> WorkerTracer:
    if not settings.tracing_enabled:
        return WorkerTracer.off()
    if settings.langfuse_secret_key is None:  # unreachable: ServerSettings' validator
        raise RuntimeError("tracing is enabled without SERVER_LANGFUSE_SECRET_KEY")
    own = (settings.langfuse_secret_key, settings.anthropic_api_key, settings.openai_api_key)
    secrets = LiveSecrets([s.get_secret_value() for s in own if s is not None])
    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.tracing_environment,
        mask_otel_spans=make_span_masker(secrets.mask),
    )
    tracer = LangfuseTracer(client, public_key=settings.langfuse_public_key, mask=secrets.mask)
    return WorkerTracer(tracer, secrets)
