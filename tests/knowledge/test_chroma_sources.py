"""Several Chroma indexes from a YAML file; source fields worked out at retrieval."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

from agentic_qa.config import Settings
from agentic_qa.knowledge import KnowledgeError, make_retriever
from agentic_qa.knowledge.chroma import (
    ChromaRetriever,
    MultiRetriever,
    SourceConfig,
    load_sources,
    open_sources,
)
from tests.knowledge.test_chroma import embed


def _ingested(path: Path, collection: str, docs: dict[str, str]) -> None:
    """An index as src/ai-knowledge-rag-app/ingest.py writes it: NO source fields."""
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    col = client.get_or_create_collection(
        collection, metadata={"embedding": "ollama:nomic-embed-text"}
    )
    col.add(
        ids=[f"{doc_id}#0" for doc_id in docs],
        documents=list(docs.values()),
        embeddings=cast(Any, [list(embed(t)) for t in docs.values()]),
        metadatas=[
            {"doc_id": d, "access": "internal", "updated_ts": 1765276800, "content_hash": "x"}
            for d in docs
        ],
    )


def _yaml(tmp_path: Path, body: str) -> Path:
    f = tmp_path / "sources.yaml"
    f.write_text(body, encoding="utf-8")
    return f


def _settings(sources_file: Path) -> Settings:
    return Settings(knowledge_backend="chroma", knowledge_sources_file=sources_file)


def _embed_for(model: str) -> Any:
    return embed


def test_source_fields_come_from_the_index_and_the_document(tmp_path: Path) -> None:
    _ingested(tmp_path / "files", "app", {"rules/login_rules.md": "login shows Products"})
    source = SourceConfig(name="shopflow_files", collection="app", path=tmp_path / "files")
    r = ChromaRetriever.connect(source, _settings(tmp_path / "unused.yaml"), embed)

    [c] = r.search("login", 2)

    assert (c.source, c.source_id, c.source_type) == (
        "shopflow_files",  # the index it was found in
        "rules/login_rules.md",  # the document: doc_id
        "markdown",  # from the file type
    )
    assert c.title == "login rules" and c.updated == "2025-12-09"


def test_a_configured_source_type_wins_over_the_file_type(tmp_path: Path) -> None:
    _ingested(tmp_path / "files", "app", {"notes.txt": "cart badge"})
    source = SourceConfig(
        name="team", collection="app", path=tmp_path / "files", source_type="team_docs"
    )
    [c] = ChromaRetriever.connect(source, _settings(tmp_path / "u.yaml"), embed).search("cart", 1)
    assert c.source_type == "team_docs"


def test_yaml_opens_every_index_and_merges_them_by_rank(tmp_path: Path) -> None:
    _ingested(tmp_path / "a", "one", {"a.md": "login page", "a2.md": "cart page"})
    _ingested(tmp_path / "b", "two", {"b.json": "login rules"})
    f = _yaml(
        tmp_path,
        "sources:\n"
        "  - {name: first, path: a, collection: one}\n"  # relative to the YAML file
        "  - {name: second, path: b, collection: two}\n",
    )
    r = open_sources(_settings(f), _embed_for)

    found = r.search("login", 2)

    assert [(c.source, c.source_id) for c in found] == [
        ("first", "a.md"),
        ("second", "b.json"),  # each index's 1st hit, then each 2nd
        ("first", "a2.md"),
    ]


def test_make_retriever_uses_the_yaml_file_when_set(tmp_path: Path) -> None:
    f = _yaml(tmp_path, "sources:\n  - {name: gone, path: nowhere, collection: abc}\n")
    with pytest.raises(KnowledgeError, match="gone: no Chroma index"):
        make_retriever(_settings(f))  # any unusable source stops the run at start-up


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("sources: []\n", "not valid"),
        ("sources:\n  - {name: a, collection: abc}\n", "exactly one of path or host"),
        ("sources:\n  - {name: a, collection: abc, path: x, host: h}\n", "exactly one"),
        (
            "sources:\n  - {name: a, collection: abc, path: x}\n"
            "  - {name: a, collection: abd, path: y}\n",
            "used twice: a",
        ),
        ("sources:\n  - {name: a, collection: abc, path: x, colour: red}\n", "not valid"),
        ("sources: [\n", "not valid"),
    ],
)
def test_a_bad_sources_file_is_refused(tmp_path: Path, body: str, error: str) -> None:
    with pytest.raises(KnowledgeError, match=error):
        load_sources(_yaml(tmp_path, body))


def test_a_missing_sources_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeError, match="knowledge sources file"):
        load_sources(tmp_path / "missing.yaml")


def test_an_unreachable_server_fails_at_start(tmp_path: Path) -> None:
    source = SourceConfig(name="srv", collection="abc", host="127.0.0.1", port=1)
    with pytest.raises(KnowledgeError, match="srv: Chroma server 127.0.0.1:1"):
        ChromaRetriever.connect(source, _settings(tmp_path / "u.yaml"), embed)


class _Broken:
    def search(self, query: str, k: int) -> Sequence[Any]:
        raise KnowledgeError("down: search failed")


def test_one_index_failing_at_search_is_skipped_all_failing_is_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _ingested(tmp_path / "a", "one", {"a.md": "login page"})
    ok = ChromaRetriever.connect(
        SourceConfig(name="ok", collection="one", path=tmp_path / "a"),
        _settings(tmp_path / "u.yaml"),
        embed,
    )
    mixed = MultiRetriever(cast(Any, (ok, _Broken())))
    assert [c.source for c in mixed.search("login", 1)] == ["ok"]
    assert "down: search failed" in caplog.text
    with pytest.raises(KnowledgeError, match="down"):
        MultiRetriever(cast(Any, (_Broken(),))).search("login", 1)
