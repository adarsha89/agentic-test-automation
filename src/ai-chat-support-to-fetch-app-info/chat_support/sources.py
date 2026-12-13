"""The chat's sources: every index of knowledge_sources.yaml plus the automation repo's.

Each index is opened on its own, so one broken index is reported and the others still answer
(agentic_qa's open_sources stops at the first bad one, which is right for an agent run).
The chat ignores APP_KNOWLEDGE_BACKEND: that switch turns retrieval on for the AGENTS.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import zip_longest

from langchain_ollama import OllamaEmbeddings

from agentic_qa.automation_repo import SOURCE_NAME, RepoError, open_retriever
from agentic_qa.config import Settings
from agentic_qa.knowledge.chroma import ChromaRetriever, Embed, load_sources
from agentic_qa.knowledge.retriever import KnowledgeChunk, KnowledgeError, Retriever

log = logging.getLogger(__name__)

HITS_PER_SOURCE = 6  # 4 missed the login spec, ranked 5th (evaluation, 2026-12-12)
MAX_CHUNKS = 12  # in one answer's evidence, all sources together
EmbedFor = Callable[[str], Embed]  # embedding model name -> query embedder


@dataclass(frozen=True)
class Source:
    """One index as the sidebar shows it. `retriever` is None when it can't be used."""

    name: str
    retriever: Retriever | None = None
    chunks: int = 0
    problem: str = ""


@dataclass(frozen=True)
class Found:
    chunks: tuple[KnowledgeChunk, ...] = ()
    failed: tuple[str, ...] = ()  # names of the sources that could not be searched
    searched: int = 0  # sources that answered, with or without hits


def _opened(name: str, connect: Callable[[], ChromaRetriever]) -> Source:
    try:
        retriever = connect()
        total = retriever.collection.count()
        readable = retriever.collection.get(
            where={"access": {"$in": list(retriever.access)}}, limit=1, include=[]
        )["ids"]
    except (KnowledgeError, RepoError) as exc:  # their messages say what to do
        return Source(name, problem=str(exc).removeprefix(f"{name}: "))
    except Exception as exc:  # a corrupt index, a server that went away: not the others' problem
        log.exception("source %s can't be opened", name)
        return Source(name, problem=f"{type(exc).__name__}: {exc}")
    if not total:
        return Source(name, problem="the index is empty: ingest its documents first")
    if not readable:  # the retriever filters on `access`, so every search would find nothing
        return Source(
            name,
            problem=f"none of its {total} chunks is readable: each needs `access` metadata "
            f"with one of: {', '.join(retriever.access)}",
        )
    return Source(name, retriever, total)


def open_all(settings: Settings, embed_for: EmbedFor | None = None) -> list[Source]:
    """Every connected index, usable or not. Never raises for a bad index."""

    def ollama(model: str) -> Embed:
        return OllamaEmbeddings(
            model=model,
            base_url=settings.ollama_base_url or None,
            client_kwargs={"timeout": settings.request_timeout_s},
        ).embed_query

    embedder = embed_for or ollama
    default = settings.knowledge_embedding_model
    out: list[Source] = []
    if settings.knowledge_sources_file is not None:
        try:
            configs = load_sources(settings.knowledge_sources_file)
        except KnowledgeError as exc:
            configs = []
            out.append(Source(settings.knowledge_sources_file.name, problem=str(exc)))
        for c in configs:
            if c.name == SOURCE_NAME:
                out.append(
                    Source(
                        f"{c.name} ({settings.knowledge_sources_file.name})",
                        problem=f"the name {SOURCE_NAME!r} is reserved: rename this entry",
                    )
                )
                continue
            embed = embedder(c.embedding_model or default)
            out.append(
                _opened(c.name, lambda c=c, e=embed: ChromaRetriever.connect(c, settings, e))  # type: ignore[misc]
            )
    elif settings.knowledge_chroma_dir is not None:
        name = settings.knowledge_collection
        out.append(_opened(name, lambda: ChromaRetriever.open(settings, embedder(default))))
    if settings.automation_repo_configured:
        repo = _opened(SOURCE_NAME, lambda: open_retriever(settings, embedder(default)))
        if repo.retriever is None:
            hint = "Sync it: `uv run python -m agentic_qa.automation_repo sync`"
            repo = Source(repo.name, problem=f"{repo.problem}. {hint}")
        out.append(repo)
    return out


def search_all(
    sources: Sequence[Source], query: str, *, k: int = HITS_PER_SOURCE, limit: int = MAX_CHUNKS
) -> Found:
    """Ask every usable source and interleave by rank (every 1st hit, then every 2nd …):
    distances from different indexes are not comparable."""
    results: list[list[KnowledgeChunk]] = []
    failed: list[str] = []
    for s in sources:
        if s.retriever is None:
            failed.append(s.name)
            continue
        try:
            results.append(s.retriever.search(query, k))
        except KnowledgeError as exc:
            log.warning("source %s skipped: %s", s.name, exc)
            failed.append(s.name)
    merged: dict[str, KnowledgeChunk] = {}  # by text: the same passage may be in two indexes
    for tier in zip_longest(*results):
        for c in tier:
            if c is not None:
                merged.setdefault(c.text.strip(), c)
    return Found(tuple(merged.values())[:limit], tuple(failed), len(results))
