"""Langfuse tracing (Step 12): ONE trace per workflow run. Off by default (NoopTracer).

- the root observation `agentic-qa-run` (as_type="agent") holds the story id, the run id and
  every agent's prompt version; LangGraph's nodes become child spans through LangChain's
  CallbackHandler (passed in the run config), the model calls inside them generations with
  token usage
- at the end: the run's outcome + per-node usage as output/metadata, and every Step 10
  quality score as a Langfuse score on the trace
- masking at export time: the demo passwords and the Jira token never leave the process
  (mask_otel_spans runs on every span, the CallbackHandler's included)

Only the CLI and the hosted worker (agentic_qa_server/worker/tracing.py) build a client; the
agents never import this module.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch

from agentic_qa.engine.config import EngineConfig
from agentic_qa.state import WorkflowState

TRACE_NAME = "agentic-qa-run"
MAX_META = 200  # Langfuse: metadata values <= 200 chars (propagated attributes)


def make_masker(secrets: Sequence[str]) -> Callable[[str], str]:
    kept = sorted({s for s in secrets if len(s) >= 4}, key=len, reverse=True)

    def mask(text: str) -> str:
        for s in kept:
            text = text.replace(s, "[REDACTED]")
        return text

    return mask


def make_span_masker(
    mask: Callable[[str], str],
) -> Callable[..., MaskOtelSpansResult | None]:
    def mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult | None:
        patches = {}
        for key, span in params.spans.items():
            changed = {
                name: masked
                for name, value in span.attributes.items()
                if isinstance(value, str) and (masked := mask(value)) != value
            }
            if changed:
                patches[key] = OtelSpanPatch(set_attributes=changed)
        return MaskOtelSpansResult(span_patches=patches) if patches else None

    return mask_spans


def usage_by_node(state: WorkflowState) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for u in state.usage:
        row = out.setdefault(u.node, {"calls": 0, "input": 0, "output": 0, "cached": 0})
        row["calls"] += 1
        row["input"] += u.input_tokens
        row["output"] += u.output_tokens
        row["cached"] += u.cached_input_tokens or 0
    return out


@dataclass
class RunTrace:
    callbacks: list[BaseCallbackHandler] = field(default_factory=list)
    trace_id: str | None = None
    url: str | None = None
    _finish: Callable[[WorkflowState], None] | None = None

    def finish(self, state: WorkflowState) -> None:
        if self._finish:
            self._finish(state)


class Tracer(Protocol):
    def run(
        self, *, run_id: str, story_id: str, story: str, metadata: Mapping[str, str]
    ) -> AbstractContextManager[RunTrace]: ...

    def flush(self) -> None: ...


class NoopTracer:
    @contextmanager
    def run(
        self, *, run_id: str, story_id: str, story: str, metadata: Mapping[str, str]
    ) -> Iterator[RunTrace]:
        yield RunTrace()

    def flush(self) -> None:
        return None


class LangfuseTracer:
    def __init__(
        self, client: Langfuse, *, public_key: str | None, mask: Callable[[str], str]
    ) -> None:
        self._client, self._public_key, self._mask = client, public_key, mask

    @contextmanager
    def run(
        self, *, run_id: str, story_id: str, story: str, metadata: Mapping[str, str]
    ) -> Iterator[RunTrace]:
        meta = {k: v[:MAX_META] for k, v in {"story_id": story_id, **metadata}.items()}
        with (
            propagate_attributes(
                session_id=run_id, tags=["agentic-qa"], metadata=meta, trace_name=TRACE_NAME
            ),
            self._client.start_as_current_observation(
                name=TRACE_NAME, as_type="agent", input=self._mask(story)
            ) as root,
        ):

            def finish(state: WorkflowState) -> None:
                q = state.quality
                root.update(
                    output={
                        "events": [f"{e.node}: {e.detail}" for e in state.events],
                        "quality": q.summary if q else None,
                    },
                    metadata={"usage_by_node": usage_by_node(state)},
                )
                for name, value in (q.scores if q else {}).items():
                    self._client.create_score(
                        trace_id=root.trace_id, name=name, value=value, data_type="NUMERIC"
                    )

            handler = CallbackHandler(public_key=self._public_key)  # inside the root: children
            url = self._client.get_trace_url(trace_id=root.trace_id)
            yield RunTrace([handler], root.trace_id, url, finish)

    def flush(self) -> None:
        self._client.flush()


def build_tracer(s: EngineConfig, secrets: Sequence[str]) -> Tracer:
    if not s.tracing_enabled:
        return NoopTracer()
    if s.langfuse_secret_key is None:  # unreachable: Settings' validator
        raise RuntimeError("tracing is enabled without LANGFUSE_SECRET_KEY")
    mask = make_masker(secrets)
    client = Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key.get_secret_value(),
        base_url=s.langfuse_base_url,
        environment=s.tracing_environment,
        mask_otel_spans=make_span_masker(mask),
    )
    return LangfuseTracer(client, public_key=s.langfuse_public_key, mask=mask)


def trace_metadata(prompt_versions: Mapping[str, str]) -> dict[str, Any]:
    """Prompt version per agent, as trace metadata (filterable in Langfuse)."""
    return {f"prompt.{agent}": version for agent, version in prompt_versions.items()}
