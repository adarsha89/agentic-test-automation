"""ChromaRetriever on a throwaway index (tmp_path) with a fake embedding: no Ollama."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

from agentic_qa.config import Settings
from agentic_qa.knowledge import KnowledgeError, make_retriever
from agentic_qa.knowledge.chroma import ChromaRetriever

WORDS = ("login", "refund", "cart")


def embed(text: str) -> Sequence[float]:
    """One dimension per keyword: close texts share keywords."""
    low = text.casefold()
    return [float(w in low) for w in WORDS] + [0.1]


def _index(path: Path, *, built_with: str = "ollama:nomic-embed-text") -> None:
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    col = client.get_or_create_collection("app_knowledge", metadata={"embedding": built_with})
    docs = {
        "REQ-AUTH-001": ("Log in with valid credentials: login shows Products", "internal"),
        "KAN-34": ("Payment provider runbook: refund keys, login to the console", "restricted"),
        "REQ-REF-001": ("Refund within 30 days", "public"),
        "TC-CART-001": ("Add to cart updates the badge", "internal"),
    }
    col.add(
        ids=list(docs),
        documents=[d for d, _ in docs.values()],
        embeddings=cast(Any, [list(embed(d)) for d, _ in docs.values()]),
        metadatas=[
            {
                "source_id": i,
                "source_type": "requirement",
                "title": i,
                "access": a,
                "updated_ts": 1765276800,
            }  # 2025-12-09 UTC, as Project 2's ingestion writes it
            for i, (_, a) in docs.items()
        ],
    )


def _settings(path: Path, **kw: object) -> Settings:
    return Settings(knowledge_backend="chroma", knowledge_chroma_dir=path, **kw)  # type: ignore[arg-type]


def test_finds_close_chunks_and_never_restricted(tmp_path: Path) -> None:
    _index(tmp_path)
    r = ChromaRetriever.open(_settings(tmp_path), embed=embed)

    found = r.search("login page", 4)

    ids = [c.source_id for c in found]
    assert ids[0] == "REQ-AUTH-001"
    assert "KAN-34" not in ids  # access filter: restricted never reaches a prompt
    assert found[0].score >= found[-1].score
    assert {c.updated for c in found} == {"2025-12-09"}  # updated_ts -> YYYY-MM-DD


def test_access_levels_are_settings(tmp_path: Path) -> None:
    _index(tmp_path)
    r = ChromaRetriever.open(_settings(tmp_path, knowledge_access="public"), embed=embed)
    assert [c.source_id for c in r.search("refund", 4)] == ["REQ-REF-001"]


def test_missing_index_collection_or_other_model_fail_at_start(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeError, match="no Chroma index"):
        make_retriever(_settings(tmp_path / "nowhere"))
    _index(tmp_path, built_with="openai:text-embedding-3-small")
    with pytest.raises(KnowledgeError, match="built with openai"):
        ChromaRetriever.open(_settings(tmp_path), embed=embed)
    with pytest.raises(KnowledgeError, match="no collection 'other'"):
        ChromaRetriever.open(_settings(tmp_path, knowledge_collection="other"), embed=embed)


def test_a_failing_embedding_becomes_a_knowledge_error(tmp_path: Path) -> None:
    _index(tmp_path)

    def down(_text: str) -> Sequence[float]:
        raise ConnectionError("ollama is not running")

    r = ChromaRetriever.open(_settings(tmp_path), embed=down)
    with pytest.raises(KnowledgeError, match="ollama is not running"):
        r.search("login", 2)


def test_off_by_default_opens_nothing() -> None:
    from agentic_qa.knowledge import NO_RETRIEVER

    assert make_retriever(Settings()) is NO_RETRIEVER


def test_chroma_without_an_index_fails_at_start() -> None:
    with pytest.raises(KnowledgeError, match="set APP_KNOWLEDGE_CHROMA_DIR"):
        make_retriever(Settings(knowledge_backend="chroma"))
