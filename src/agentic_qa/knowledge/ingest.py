"""Ingest documents into a Chroma collection, incrementally: only new or changed files are
embedded.

    agentic-qa knowledge ingest <folder> --index <folder>     # terminal
    sync_folder(folder, collection, embeddings)               # server: one index per workspace

How "changed" is decided: every chunk stores its file's SHA-256 (`content_hash`). A file whose
hash matches the index is skipped (no embedding call); a changed file's old chunks are deleted
and its new ones added; a file that is gone has its chunks deleted.

`updated_ts` / `updated_at` = when the file's information was last updated: its modification
time, recorded when its content changes. Touching a file without changing it keeps the old
date, because an unchanged file is never re-indexed.

Where a chunk came from (source, source_id, source_type) is NOT stored: ChromaRetriever works
it out at retrieval from the index it searched, the chunk's `doc_id` and the file type.
Stored: doc_id, title, content_hash, access, updated_at / updated_ts, and the loader's position
fields (page, row, seq_num).
"""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    JSONLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_qa.engine.config import EngineConfig
from agentic_qa.knowledge.chroma import embeddings_for

ACCESS = "internal"  # only chunks whose access is in EngineConfig.knowledge_access are returned

Loader = Callable[[Path], list[Document]]

# suffix -> loader. One loader per file type.
LOADERS: dict[str, Loader] = {
    ".md": lambda p: TextLoader(str(p), encoding="utf-8").load(),
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8").load(),
    ".pdf": lambda p: PyPDFLoader(str(p)).load(),  # one document per page
    # one document per array item; items are objects, so text_content=False (JSON text)
    ".json": lambda p: JSONLoader(p, jq_schema=".[]", text_content=False).load(),
    # html.parser is in the standard library: no lxml needed
    ".html": lambda p: BSHTMLLoader(str(p), bs_kwargs={"features": "html.parser"}).load(),
    ".csv": lambda p: CSVLoader(str(p), encoding="utf-8").load(),  # one per row
}
# Never stored: worked out at retrieval. `source` is also the loaders' own key (a full,
# machine-specific path).
NOT_STORED = frozenset({"source", "source_id", "source_type"})


@dataclass(frozen=True)
class KnowledgeFile:
    path: Path
    doc_id: str  # path relative to knowledge_files/: the unit that is replaced or removed
    content_hash: str
    updated: datetime  # when the information was last updated (file modification time, UTC)


@dataclass
class Plan:
    to_index: list[KnowledgeFile]  # new or changed
    unchanged: list[str]  # doc_ids
    removed: dict[str, list[str]]  # doc_id -> chunk ids of files that are gone
    stale: dict[str, list[str]]  # doc_id -> old chunk ids of changed files


def scan(directory: Path) -> list[KnowledgeFile]:
    """Every supported file under `directory`, with its hash and last-update time."""
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in LOADERS:
            continue
        files.append(
            KnowledgeFile(
                path=path,
                doc_id=path.relative_to(directory).as_posix(),
                content_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                updated=datetime.fromtimestamp(path.stat().st_mtime, tz=UTC),
            )
        )
    return files


def indexed(collection: Any) -> dict[str, tuple[str, list[str]]]:
    """doc_id -> (content_hash, chunk ids) of what the index holds now."""
    found = collection.get(include=["metadatas"])
    out: dict[str, tuple[str, list[str]]] = {}
    for chunk_id, meta in zip(found["ids"], found["metadatas"] or [], strict=True):
        meta = meta or {}
        doc_id = str(meta.get("doc_id", ""))
        _, ids = out.setdefault(doc_id, (str(meta.get("content_hash", "")), []))
        ids.append(chunk_id)
    return out


def plan(files: list[KnowledgeFile], index: dict[str, tuple[str, list[str]]]) -> Plan:
    on_disk = {f.doc_id for f in files}
    result = Plan(to_index=[], unchanged=[], removed={}, stale={})
    for f in files:
        known = index.get(f.doc_id)
        if known is not None and known[0] == f.content_hash:
            result.unchanged.append(f.doc_id)
            continue
        result.to_index.append(f)
        if known is not None:
            result.stale[f.doc_id] = known[1]
    result.removed = {d: ids for d, (_, ids) in index.items() if d not in on_disk}
    return result


def load_files(files: list[KnowledgeFile]) -> list[Document]:
    """Load ONLY the given (new or changed) files, each document tagged with what retrieval
    and the next run need. No source fields: retrieval adds those."""
    documents: list[Document] = []
    for f in files:
        loader = LOADERS[f.path.suffix.lower()]
        for doc in loader(f.path):
            kept = {
                k: v
                for k, v in doc.metadata.items()
                if k not in NOT_STORED and isinstance(v, str | int | float)
            }
            doc.metadata = {
                **kept,
                "title": f.path.stem.replace("_", " "),
                "doc_id": f.doc_id,
                "content_hash": f.content_hash,
                "access": ACCESS,
                "updated_at": f.updated.isoformat(),
                "updated_ts": int(f.updated.timestamp()),
            }
            documents.append(doc)
    return documents


def embed_chunks(documents: list[Document], embeddings: Embeddings) -> dict[str, Any]:
    """The arguments of collection.add(): stable ids <doc_id>#<n>, numbered per file."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
    counters: dict[str, int] = {}
    ids = []
    for c in chunks:
        n = counters.get(c.metadata["doc_id"], 0)
        counters[c.metadata["doc_id"]] = n + 1
        ids.append(f"{c.metadata['doc_id']}#{n}")
    texts = [c.page_content for c in chunks]
    return {
        "ids": ids,
        "documents": texts,
        "embeddings": embeddings.embed_documents(texts) if texts else [],
        "metadatas": [c.metadata for c in chunks],
    }


@dataclass(frozen=True)
class IngestResult:
    indexed: tuple[str, ...]  # new or changed doc_ids
    unchanged: tuple[str, ...]
    removed: tuple[str, ...]
    chunks: int  # embedded now


def sync(
    files: list[KnowledgeFile],
    collection: Any,
    embeddings: Embeddings,
    documents: Mapping[str, list[Document]] | None = None,
    *,
    only: bool = False,
) -> IngestResult:
    """Make the collection hold exactly `files`. documents: already parsed (doc_id -> its
    documents), when parsing happened in a limited process of its own. only=True: `files` are
    some of the documents; the others stay.

    New chunks are embedded and built BEFORE old ones are deleted, so a failing embedding
    service leaves the index as it was."""
    known = indexed(collection)
    if only:
        wanted = {f.doc_id for f in files}
        known = {doc_id: entry for doc_id, entry in known.items() if doc_id in wanted}
    todo = plan(files, known)
    loaded = (
        [d for f in todo.to_index for d in documents[f.doc_id]]
        if documents is not None
        else load_files(todo.to_index)
    )
    ready = embed_chunks(loaded, embeddings)
    for ids in [*todo.stale.values(), *todo.removed.values()]:
        collection.delete(ids=ids)
    if ready["ids"]:
        collection.add(**ready)
    return IngestResult(
        indexed=tuple(f.doc_id for f in todo.to_index),
        unchanged=tuple(todo.unchanged),
        removed=tuple(todo.removed),
        chunks=len(ready["ids"]),
    )


def ingest_folder(
    folder: Path, index_dir: Path, collection: str, config: EngineConfig
) -> tuple[IngestResult, int]:
    """Terminal: every supported file of `folder` into a local index. (result, total chunks)"""
    client = chromadb.PersistentClient(
        path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    # "embedding" = the model the vectors come from; a query with another one is refused
    target = client.get_or_create_collection(
        collection, metadata={"embedding": config.knowledge_embedding_id}
    )
    embeddings = embeddings_for(config.knowledge_embedding_model, config)
    return sync(scan(folder), target, embeddings), target.count()
