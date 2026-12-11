"""Ingest knowledge_files/ into Chroma, incrementally: only new or changed files are embedded.

    uv run python src/ai-knowledge-rag-app/ingest.py

How "changed" is decided: every chunk stores its file's SHA-256 (`content_hash`). A file whose
hash matches the index is skipped (no embedding call); a changed file's old chunks are deleted
and its new ones added; a file that is gone has its chunks deleted.

`updated_ts` / `updated_at` = when the file's information was last updated: its modification
time, recorded when its content changes. Touching a file without changing it keeps the old
date, because an unchanged file is never re-indexed.

Where a chunk came from (source, source_id, source_type) is NOT stored: agentic_qa's
ChromaRetriever works it out at retrieval from the index it searched (its knowledge-sources
entry), the chunk's `doc_id` and the file type. Stored: doc_id, title, content_hash, access,
updated_at / updated_ts, and the loader's position fields (page, row, seq_num).
"""

import hashlib
from collections.abc import Callable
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
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_qa.config import get_settings

HERE = Path(__file__).resolve().parent
PATH_OF_KNOWLEDGE_FILES_TO_BE_INGESTED = HERE / "knowledge_files"
CHROMA_DIR = HERE / "chroma_db"  # next to this file, whatever the working directory
COLLECTION = "shopflow_app_knowledge"
ACCESS = "internal"  # agentic_qa only returns chunks whose access is in APP_KNOWLEDGE_ACCESS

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


def ingest(documents: list[Document], collection: Any, embeddings: OllamaEmbeddings) -> int:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    if not chunks:
        return 0
    counters: dict[str, int] = {}
    ids = []
    for c in chunks:  # stable ids: <doc_id>#<n>, numbered per file
        n = counters.get(c.metadata["doc_id"], 0)
        counters[c.metadata["doc_id"]] = n + 1
        ids.append(f"{c.metadata['doc_id']}#{n}")
    texts = [c.page_content for c in chunks]
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.embed_documents(texts),
        metadatas=[c.metadata for c in chunks],
    )
    return len(chunks)


def main() -> None:
    settings = get_settings()
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=ChromaSettings(anonymized_telemetry=False)
    )
    # "embedding" = the model the vectors come from; agentic_qa refuses an index built with
    # a different one (queries would land in another vector space).
    collection = client.get_or_create_collection(
        COLLECTION, metadata={"embedding": settings.knowledge_embedding_id}
    )
    files = scan(PATH_OF_KNOWLEDGE_FILES_TO_BE_INGESTED)
    todo = plan(files, indexed(collection))

    for ids in [*todo.stale.values(), *todo.removed.values()]:
        collection.delete(ids=ids)
    added = 0
    if todo.to_index:
        embeddings = OllamaEmbeddings(
            model=settings.knowledge_embedding_model,
            base_url=settings.ollama_base_url or None,  # "" = the client's default
        )
        added = ingest(load_files(todo.to_index), collection, embeddings)

    print(f"new or changed: {[f.doc_id for f in todo.to_index] or '-'} ({added} chunks)")
    print(f"unchanged, skipped: {todo.unchanged or '-'}")
    print(f"removed: {list(todo.removed) or '-'}")
    print(f"index now holds {collection.count()} chunks in {CHROMA_DIR}")


if __name__ == "__main__":
    main()
