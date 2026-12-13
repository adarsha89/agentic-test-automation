import json
from collections.abc import Sequence

from deepeval.metrics import BaseMetric
from deepeval.test_case import ToolCall as EvalToolCall
from deepeval.tracing import observe, update_current_span, update_retriever_span

from agentic_qa.knowledge import KnowledgeChunk, Retriever
from agentic_qa.state import ToolCall


def eval_tools(calls: Sequence[ToolCall]) -> list[EvalToolCall]:
    """Our ToolCall (args as JSON text) -> DeepEval's ToolCall."""
    return [
        EvalToolCall(name=c.name, input_parameters=json.loads(c.args), output=c.result_excerpt)
        for c in calls
    ]


class ObservedRetriever:
    """A Retriever that adds a retriever span. Pass it as `retriever=` to a node factory.

    Never wrap NO_RETRIEVER: retrieve() recognises "off" by its type."""

    def __init__(self, inner: Retriever, metrics: list[BaseMetric] | None = None) -> None:
        self._inner = inner
        self._metrics = metrics

    @observe(type="retriever", name="knowledge.search")
    def search(self, query: str, k: int) -> list[KnowledgeChunk]:
        chunks = self._inner.search(query, k)
        texts = [c.text for c in chunks]
        update_current_span(
            input=query, output=texts, retrieval_context=texts, metrics=self._metrics
        )
        update_retriever_span(top_k=k)
        return chunks
