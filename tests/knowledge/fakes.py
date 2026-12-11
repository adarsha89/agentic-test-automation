"""A scripted Retriever for agent tests: no vector DB, no embedding model."""

from collections.abc import Mapping, Sequence

from agentic_qa.knowledge import KnowledgeChunk, KnowledgeError


def chunk(
    source_id: str, text: str = "", score: float = 0.0, updated: str = "", source: str = ""
) -> KnowledgeChunk:
    return KnowledgeChunk(
        source_id=source_id,
        source_type="requirement",
        title=f"Title of {source_id}",
        text=text or f"text of {source_id}",
        score=score,
        updated=updated,
        source=source,
    )


class FakeRetriever:
    def __init__(
        self,
        answers: Mapping[str, Sequence[KnowledgeChunk]] | None = None,
        *,
        default: Sequence[KnowledgeChunk] = (),
        error: KnowledgeError | None = None,
    ) -> None:
        self.answers = dict(answers or {})
        self.default = list(default)
        self.error = error
        self.seen: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[KnowledgeChunk]:
        self.seen.append((query, k))
        if self.error is not None:
            raise self.error
        return list(self.answers.get(query, self.default))[:k]
