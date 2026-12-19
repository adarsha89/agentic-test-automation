"""RAG retrieval, plug and play: background knowledge about the application and a scenario.

Agents never call a vector DB themselves: a node gets a `Retriever` and code asks it.
`APP_KNOWLEDGE_BACKEND` picks the backend (`none` = off, the default; `chroma` = Chroma,
read-only: the AI Knowledge Assistant's index, or every index listed in
APP_KNOWLEDGE_SOURCES_FILE, local folders and Chroma servers alike). Add a backend by
implementing `Retriever.search` and one branch in `make_retriever`.
"""

from agentic_qa.engine.config import EngineConfig
from agentic_qa.knowledge.retriever import (
    NO_RETRIEVER,
    KnowledgeChunk,
    KnowledgeError,
    NoRetriever,
    Retriever,
    knowledge_message,
    plan_query,
    requirement_query,
    retrieve,
)

__all__ = [
    "NO_RETRIEVER",
    "KnowledgeChunk",
    "KnowledgeError",
    "NoRetriever",
    "Retriever",
    "knowledge_message",
    "make_retriever",
    "plan_query",
    "requirement_query",
    "retrieve",
]


def make_retriever(settings: EngineConfig) -> Retriever:
    """The configured backend. Raises KnowledgeError when it is on but not usable."""
    if settings.knowledge_backend == "none":
        return NO_RETRIEVER
    # chromadb loads only when used
    from agentic_qa.knowledge.chroma import ChromaRetriever, open_sources

    if settings.knowledge_sources_file is not None:  # several indexes, from the YAML file
        return open_sources(settings)
    return ChromaRetriever.open(settings)
