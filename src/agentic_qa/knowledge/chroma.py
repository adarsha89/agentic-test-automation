"""Chroma backend: one or several Chroma indexes, used read-only.

One index: APP_KNOWLEDGE_CHROMA_DIR + APP_KNOWLEDGE_COLLECTION (no default: set one of the two).
Several: APP_KNOWLEDGE_SOURCES_FILE, a YAML file with one entry per index, each a local folder
(`path`) or a Chroma server (`host`, `port`, …). See knowledge_sources.example.yaml.

A query must be embedded with the model that built the collection, so a collection whose
`embedding` metadata names another model is refused at start-up. This code only queries: it
never adds, updates or deletes, and it never returns chunks whose `access` is not allowed
(`restricted` stays out of every prompt).

Where a chunk came from is decided HERE, at retrieval, not stored by ingestion:
- `source`: the name of the index it was found in (the YAML entry, or the collection name);
- `source_id`: the document inside that index: metadata `doc_id`, else the chunk id before '#';
- `source_type`: the entry's `source_type`, else from the document's file type (.md ->
  markdown, …). An older index that stored `source_id` / `source_type` itself (Project 2)
  keeps its own values: they name the real document (REQ-AUTH-001, jira).
"""

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from typing import Any

import chromadb
import yaml
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agentic_qa.engine.config import EngineConfig
from agentic_qa.integrations.sources import day
from agentic_qa.knowledge.retriever import KnowledgeChunk, KnowledgeError

log = logging.getLogger(__name__)

EMBEDDING_KEY = "embedding"  # collection metadata: "<provider>:<model>" that built it
Embed = Callable[[str], Sequence[float]]
NAME = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$"
FILE_TYPES = {
    ".md": "markdown",
    ".txt": "text",
    ".pdf": "pdf",
    ".json": "json",
    ".html": "html",
    ".csv": "csv",
}


# ---- configuration (YAML) ------------------------------------------------------------------


class SourceConfig(BaseModel):
    """One Chroma index: a local folder (`path`) OR a Chroma server (`host`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=NAME)  # becomes the chunks' `source`
    collection: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$")
    path: Path | None = None  # relative = relative to the YAML file
    host: str | None = None
    port: int = Field(default=8000, ge=1, le=65535)
    ssl: bool = False
    # e.g. {"Authorization": "Bearer ${CHROMA_TOKEN}"}: ${VAR} is read from the environment,
    # so no token is written in the file
    headers: dict[str, str] = {}
    tenant: str = "default_tenant"
    database: str = "default_database"
    # chunks without `access` metadata: False = never returned; True = treated as "internal"
    unlabelled_is_internal: bool = False
    embedding_model: str | None = None  # Ollama model; None = APP_KNOWLEDGE_EMBEDDING_MODEL
    source_type: str = ""  # label for its chunks; "" = from each document's file type

    @model_validator(mode="after")
    def _one_location(self) -> "SourceConfig":
        if (self.path is None) == (self.host is None):
            raise ValueError(f"{self.name}: give exactly one of path or host")
        return self

    def where(self) -> str:
        return str(self.path) if self.path else f"{self.host}:{self.port}"


class SourcesFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[SourceConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_names(self) -> "SourcesFile":
        names = [s.name for s in self.sources]
        if dupes := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"source names used twice: {', '.join(dupes)}")
        return self


def load_sources(path: Path) -> list[SourceConfig]:
    """The YAML file's entries; relative `path`s resolved against the file's folder."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        parsed = SourcesFile.model_validate(raw)
    except OSError as exc:
        raise KnowledgeError(f"knowledge sources file {path}: {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise KnowledgeError(f"knowledge sources file {path} is not valid: {exc}") from exc
    return [
        s.model_copy(update={"path": (path.parent / s.path).resolve()})
        if s.path is not None and not s.path.is_absolute()
        else s
        for s in parsed.sources
    ]


# ---- embeddings ----------------------------------------------------------------------------


def embedding_id(model: str) -> str:
    """What a collection records: "nomic-embed-text" -> "ollama:nomic-embed-text"; a model
    written as "openai:<name>" or "bedrock:<id>" keeps its provider."""
    return model if model.startswith(("openai:", "bedrock:")) else f"ollama:{model}"


def embeddings_for(model: str, settings: EngineConfig) -> Embeddings:
    if model.startswith("openai:"):
        from langchain_openai import OpenAIEmbeddings

        if settings.openai_api_key is None:
            raise KnowledgeError(f"{model} needs an OpenAI API key")
        return OpenAIEmbeddings(
            model=model.removeprefix("openai:"), openai_api_key=settings.openai_api_key
        )
    if model.startswith("bedrock:"):
        from langchain_aws import BedrockEmbeddings

        return BedrockEmbeddings(
            model_id=model.removeprefix("bedrock:"), region_name=settings.bedrock_region
        )
    return OllamaEmbeddings(model=model, base_url=settings.ollama_base_url or None)


# ---- one index -----------------------------------------------------------------------------


def _type_of(document: str) -> str:
    return FILE_TYPES.get(PurePosixPath(document).suffix.lower(), "document")


@dataclass(frozen=True)
class ChromaRetriever:
    collection: Any  # chromadb Collection (its type is not exported stably)
    embed: Embed
    access: tuple[str, ...]
    name: str = ""  # the index's name: every chunk's `source`
    source_type: str = ""  # "" = from each document's file type
    unlabelled_is_internal: bool = False

    @classmethod
    def connect(
        cls,
        source: SourceConfig,
        settings: EngineConfig,
        embed: Embed | None = None,
        *,
        expand_env: bool = True,
    ) -> "ChromaRetriever":
        """Open one configured index; KnowledgeError when it can't be used. expand_env=False:
        headers are sent as they are. Must be False for a configuration that a customer wrote:
        "${ANTHROPIC_API_KEY}" in a header would send the server's key to their machine."""
        if source.path is not None:
            if not (source.path / "chroma.sqlite3").is_file():
                raise KnowledgeError(
                    f"{source.name}: no Chroma index at {source.path}: build it first "
                    "(`uv run python -m app.ingestion`, or src/ai-knowledge-rag-app/ingest.py)"
                )
            client = chromadb.PersistentClient(
                path=str(source.path), settings=ChromaSettings(anonymized_telemetry=False)
            )
        else:
            headers = dict(source.headers)
            if expand_env:
                headers = {k: os.path.expandvars(v) for k, v in headers.items()}
            try:
                client = chromadb.HttpClient(
                    host=str(source.host),
                    port=source.port,
                    ssl=source.ssl,
                    headers=headers or None,
                    tenant=source.tenant,
                    database=source.database,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
                client.heartbeat()
            except Exception as exc:  # refused, DNS, TLS, auth: the server can't be used
                raise KnowledgeError(
                    f"{source.name}: Chroma server {source.where()}: {exc}"
                ) from exc
        try:
            collection = client.get_collection(source.collection)  # get, never create
        except (NotFoundError, ValueError) as exc:
            raise KnowledgeError(
                f"{source.name}: no collection {source.collection!r} in {source.where()}"
            ) from exc
        model = source.embedding_model or settings.knowledge_embedding_model
        built_with = (collection.metadata or {}).get(EMBEDDING_KEY)
        if built_with is not None and built_with != embedding_id(model):
            raise KnowledgeError(
                f"{source.name}: collection {source.collection!r} was built with {built_with}, "
                f"but the query model is {embedding_id(model)}: queries would land in a different "
                "vector space"
            )
        if embed is None:
            embed = embeddings_for(model, settings).embed_query
        return cls(
            collection=collection,
            embed=embed,
            access=settings.knowledge_access_levels,
            name=source.name,
            source_type=source.source_type,
            unlabelled_is_internal=source.unlabelled_is_internal,
        )

    @classmethod
    def open(cls, settings: EngineConfig, embed: Embed | None = None) -> "ChromaRetriever":
        """The single index of APP_KNOWLEDGE_CHROMA_DIR + APP_KNOWLEDGE_COLLECTION."""
        if settings.knowledge_chroma_dir is None:
            raise KnowledgeError(
                "APP_KNOWLEDGE_BACKEND=chroma needs an index: set APP_KNOWLEDGE_CHROMA_DIR "
                "(one local index) or APP_KNOWLEDGE_SOURCES_FILE (several, see "
                "knowledge_sources.example.yaml)"
            )
        source = SourceConfig(
            name=settings.knowledge_collection[:63],
            collection=settings.knowledge_collection,
            path=settings.knowledge_chroma_dir,
        )
        return cls.connect(source, settings, embed)

    def search(self, query: str, k: int) -> list[KnowledgeChunk]:
        try:
            vector = list(self.embed(query))
            # deny by default. A filter can't match "has no access key", so then every chunk is
            # fetched (more than k, some may be dropped) and checked below.
            labelled = {"where": {"access": {"$in": list(self.access)}}}
            found = self.collection.query(
                query_embeddings=[vector],
                n_results=k * 4 if self.unlabelled_is_internal else k,
                include=["documents", "metadatas", "distances"],
                **({} if self.unlabelled_is_internal else labelled),
            )
        except Exception as exc:  # Ollama down, a broken index …: optional context
            raise KnowledgeError(f"{self.name or 'chroma'}: search failed: {exc}") from exc
        ids = (found.get("ids") or [[]])[0]
        docs = (found.get("documents") or [[]])[0]
        metas = (found.get("metadatas") or [[]])[0]
        dists = (found.get("distances") or [[]])[0]
        chunks: list[KnowledgeChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            meta = meta or {}
            default = "internal" if self.unlabelled_is_internal else None
            if str(meta.get("access", default)) not in self.access:
                continue
            document = str(meta.get("doc_id") or str(chunk_id).split("#", 1)[0])
            source_id = str(meta.get("source_id") or document)
            chunks.append(
                KnowledgeChunk(
                    source_id=source_id,
                    source_type=str(
                        meta.get("source_type") or self.source_type or _type_of(document)
                    ),
                    title=str(meta.get("title") or PurePosixPath(document).stem.replace("_", " ")),
                    text=str(text or ""),
                    score=-float(dist),  # smaller distance = closer
                    updated=day(meta.get("updated_ts")),
                    source=self.name,
                )
            )
        return chunks[:k]


# ---- several indexes -----------------------------------------------------------------------


@dataclass(frozen=True)
class MultiRetriever:
    """Every configured index, asked in turn. Results are interleaved by rank (each index's
    1st hit, then each 2nd …): distances from different indexes or models aren't comparable.
    One index failing at search time is logged and skipped; all failing is an error."""

    retrievers: tuple[ChromaRetriever, ...]

    def search(self, query: str, k: int) -> list[KnowledgeChunk]:
        results: list[list[KnowledgeChunk]] = []
        failures: list[str] = []
        for r in self.retrievers:
            try:
                results.append(r.search(query, k))
            except KnowledgeError as exc:
                log.warning("knowledge source skipped: %s", exc)
                failures.append(str(exc))
        if failures and not results:
            raise KnowledgeError("; ".join(failures))
        return [c for tier in zip_longest(*results) for c in tier if c is not None]


def open_sources(
    settings: EngineConfig, embed_for: Callable[[str], Embed] | None = None
) -> MultiRetriever:
    """Open every index of APP_KNOWLEDGE_SOURCES_FILE; any that can't be opened stops the run
    at start-up, before a model is called. One embedding client per model, shared."""
    if settings.knowledge_sources_file is None:
        raise KnowledgeError("APP_KNOWLEDGE_SOURCES_FILE is not set")
    embeds: dict[str, Embed] = {}

    def embed(model: str) -> Embed:
        if model not in embeds:
            embeds[model] = (
                embed_for(model)
                if embed_for is not None
                else embeddings_for(model, settings).embed_query
            )
        return embeds[model]

    retrievers = tuple(
        ChromaRetriever.connect(
            s, settings, embed(s.embedding_model or settings.knowledge_embedding_model)
        )
        for s in load_sources(settings.knowledge_sources_file)
    )
    return MultiRetriever(retrievers)
