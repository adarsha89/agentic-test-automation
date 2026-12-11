"""Index the automation repo into its OWN Chroma collection, incrementally.

Same pattern as src/ai-knowledge-rag-app/ingest.py: every chunk stores its file's SHA-256;
an unchanged file costs no embedding call, a changed file's old chunks are replaced, a file
that is gone loses its chunks. The collection's `embedding` metadata names the model that
built it, so agentic_qa.knowledge.chroma refuses to query it with another model; when the
model changes, the collection is rebuilt.

Stored per chunk: doc_id (file path), source_id (chunk id "<path>#L<a>-L<b>", what the
analysis cites), source_type (the file's kind), title, location, symbols, content_hash,
commit, access ("internal"), updated_ts (commit date).
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from agentic_qa.automation_repo.chunking import Chunk
from agentic_qa.knowledge.chroma import EMBEDDING_KEY

EmbedDocuments = Callable[[list[str]], list[list[float]]]
ACCESS = "internal"
BATCH = 64  # chunks per embedding call


@dataclass(frozen=True)
class IndexedFile:
    path: str
    content_hash: str
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class IngestSummary:
    added: int  # files new to the index
    updated: int  # files whose content changed
    removed: int  # files no longer in the repo
    unchanged: int
    chunks: int  # chunks embedded in this sync

    def __str__(self) -> str:
        return (
            f"added={self.added} updated={self.updated} removed={self.removed} "
            f"unchanged={self.unchanged} chunks_embedded={self.chunks}"
        )


def file_hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def open_collection(index_dir: Path, name: str, embedding_id: str) -> Any:
    """The collection, created when missing; rebuilt when another model built it."""
    index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    existing = {c.name for c in client.list_collections()}
    if name in existing:
        collection = client.get_collection(name)
        if (collection.metadata or {}).get(EMBEDDING_KEY) == embedding_id:
            return collection
        client.delete_collection(name)  # other vector space: every chunk must be re-embedded
    return client.create_collection(name, metadata={EMBEDDING_KEY: embedding_id})


def indexed(collection: Any) -> dict[str, tuple[str, list[str]]]:
    """path -> (content_hash, chunk ids) of what the index holds now."""
    found = collection.get(include=["metadatas"])
    out: dict[str, tuple[str, list[str]]] = {}
    for chunk_id, meta in zip(found["ids"], found["metadatas"] or [], strict=True):
        meta = meta or {}
        path = str(meta.get("doc_id", ""))
        _, ids = out.setdefault(path, (str(meta.get("content_hash", "")), []))
        ids.append(chunk_id)
    return out


def _metadata(c: Chunk, f: IndexedFile, commit: str, updated: datetime) -> dict[str, Any]:
    return {
        "doc_id": c.path,
        "source_id": c.id,
        "source_type": c.kind,
        "title": c.title[:200],
        "location": f"L{c.start}-L{c.end}",
        "symbols": ",".join(c.symbols)[:1000],
        "content_hash": f.content_hash,
        "commit": commit,
        "access": ACCESS,
        "updated_ts": int(updated.timestamp()),
        "updated_at": updated.isoformat(),
    }


def sync(
    collection: Any,
    files: Sequence[IndexedFile],
    embed_documents: EmbedDocuments,
    *,
    commit: str,
    updated: datetime,
) -> IngestSummary:
    index = indexed(collection)
    on_disk = {f.path for f in files}
    to_index = [f for f in files if index.get(f.path, ("", []))[0] != f.content_hash]
    stale = [cid for f in to_index if f.path in index for cid in index[f.path][1]]
    gone = [cid for path, (_, ids) in index.items() if path not in on_disk for cid in ids]
    if stale or gone:
        collection.delete(ids=[*stale, *gone])
    new_chunks: list[tuple[Chunk, IndexedFile]] = []
    seen: set[str] = set()
    for f in to_index:
        for c in f.chunks:
            if c.id not in seen and c.text.strip():
                seen.add(c.id)
                new_chunks.append((c, f))
    for start in range(0, len(new_chunks), BATCH):
        batch = new_chunks[start : start + BATCH]
        texts = [c.text for c, _ in batch]
        collection.add(
            ids=[c.id for c, _ in batch],
            embeddings=embed_documents(texts),
            documents=texts,
            metadatas=[_metadata(c, f, commit, updated) for c, f in batch],
        )
    return IngestSummary(
        added=sum(f.path not in index for f in to_index),
        updated=sum(f.path in index for f in to_index),
        removed=len({p for p in index if p not in on_disk}),
        unchanged=len(files) - len(to_index),
        chunks=len(new_chunks),
    )
