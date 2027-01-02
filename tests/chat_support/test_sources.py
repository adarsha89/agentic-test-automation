"""Opening and searching the chat's sources: real Chroma in tmp_path, a fake embedding."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

from agentic_qa.config import SANDBOX_ROOT, Settings
from agentic_qa.knowledge import KnowledgeError
from agentic_qa.knowledge.chroma import Embed
from chat_support.sources import Source, open_all, search_all
from tests.knowledge.fakes import FakeRetriever, chunk
from tests.knowledge.test_chroma import embed


def _index(path: Path, collection: str, docs: dict[str, str], access: str | None) -> None:
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    col = client.get_or_create_collection(
        collection, metadata={"embedding": "ollama:nomic-embed-text"}
    )
    if docs:
        meta = {"title": "t"} if access is None else {"title": "t", "access": access}
        col.add(
            ids=[f"{d}#0" for d in docs],
            documents=list(docs.values()),
            embeddings=cast(Any, [list(embed(t)) for t in docs.values()]),
            metadatas=[meta for _ in docs],
        )


def _yaml(tmp_path: Path, *entries: str) -> Path:
    f = tmp_path / "sources.yaml"
    f.write_text("sources:\n" + "".join(f"  - {{{e}}}\n" for e in entries), encoding="utf-8")
    return f


def _embed_for(_model: str) -> Embed:
    return embed


def test_one_broken_source_does_not_stop_the_others(tmp_path: Path) -> None:
    _index(tmp_path / "a", "one", {"login.md": "login page"}, "internal")
    f = _yaml(
        tmp_path, "name: good, path: a, collection: one", "name: gone, path: b, collection: two"
    )

    good, gone = open_all(Settings(knowledge_sources_file=f), _embed_for)

    assert (good.name, good.chunks, good.problem) == ("good", 1, "")
    assert gone.retriever is None
    assert gone.problem.startswith("no Chroma index")  # the sidebar adds the name itself


def test_a_source_added_to_the_yaml_file_appears_on_the_next_open(tmp_path: Path) -> None:
    _index(tmp_path / "a", "one", {"login.md": "login page"}, "internal")
    _index(tmp_path / "b", "two", {"cart.md": "cart badge"}, "public")
    first = "name: first, path: a, collection: one"
    settings = Settings(knowledge_sources_file=_yaml(tmp_path, first))
    assert [s.name for s in open_all(settings, _embed_for)] == ["first"]

    _yaml(tmp_path, first, "name: added, path: b, collection: two")
    sources = open_all(settings, _embed_for)

    assert [s.name for s in sources] == ["first", "added"]
    assert {c.source for c in search_all(sources, "cart").chunks} == {"first", "added"}


@pytest.mark.parametrize(
    ("docs", "access", "problem"),
    [
        ({}, "internal", "the index is empty"),
        ({"a.md": "login"}, None, "none of its 1 chunks is readable"),
        ({"a.md": "login"}, "restricted", "none of its 1 chunks is readable"),
    ],
)
def test_a_source_that_would_never_find_anything_says_why(
    tmp_path: Path, docs: dict[str, str], access: str | None, problem: str
) -> None:
    _index(tmp_path / "a", "one", docs, access)
    f = _yaml(tmp_path, "name: odd, path: a, collection: one")
    [s] = open_all(Settings(knowledge_sources_file=f), _embed_for)
    assert s.retriever is None
    assert problem in s.problem


def test_the_automation_repo_name_is_reserved(tmp_path: Path) -> None:
    f = _yaml(tmp_path, "name: automation_repo, path: a, collection: one")
    [s] = open_all(Settings(knowledge_sources_file=f), _embed_for)
    assert s.retriever is None
    assert "reserved" in s.problem


def test_an_invalid_yaml_file_is_one_problem_not_a_crash(tmp_path: Path) -> None:
    f = _yaml(tmp_path, "name: a, collection: one")  # neither path nor host
    [s] = open_all(Settings(knowledge_sources_file=f), _embed_for)
    assert "exactly one of path or host" in s.problem


def test_the_automation_repo_is_added_when_it_is_configured() -> None:
    settings = Settings(
        automation_repo_url="https://github.com/adarsha89/x.git",
        automation_repo_commit="a" * 40,
        automation_index_dir=SANDBOX_ROOT / "pytest" / "no-such-index",
    )
    [s] = open_all(settings, _embed_for)
    assert s.name == "automation_repo"
    assert "agentic_qa.automation_repo sync" in s.problem  # tells you how to build it


def test_a_single_index_works_without_a_yaml_file(tmp_path: Path) -> None:
    _index(tmp_path, "app_knowledge", {"login.md": "login page"}, "internal")
    [s] = open_all(Settings(knowledge_chroma_dir=tmp_path), _embed_for)
    assert (s.name, s.chunks) == ("app_knowledge", 1)


def test_nothing_connected_is_an_empty_list() -> None:
    assert open_all(Settings(), _embed_for) == []


def test_results_are_interleaved_without_duplicates_and_capped() -> None:
    a = FakeRetriever(default=[chunk("a1"), chunk("a2"), chunk("a3")])
    b = FakeRetriever(default=[chunk("b1"), chunk("copy", "text of a1"), chunk("b3")])

    found = search_all([Source("a", a), Source("b", b)], "login", k=3, limit=4)

    assert [c.source_id for c in found.chunks] == ["a1", "b1", "a2", "a3"]
    assert (found.failed, found.searched) == ((), 2)
    assert a.seen == [("login", 3)]


def test_a_failing_search_is_reported_and_the_rest_still_answers() -> None:
    down = FakeRetriever(error=KnowledgeError("ollama down"))
    ok = FakeRetriever(default=[chunk("b1")])
    found = search_all([Source("down", down), Source("ok", ok), Source("closed")], "login")
    assert [c.source_id for c in found.chunks] == ["b1"]
    assert found.failed == ("down", "closed")
    assert found.searched == 1


def test_embedding_failure_is_a_failed_source(tmp_path: Path) -> None:
    _index(tmp_path, "app_knowledge", {"login.md": "login page"}, "internal")

    def down(_text: str) -> Sequence[float]:
        raise ConnectionError("refused")

    sources = open_all(Settings(knowledge_chroma_dir=tmp_path), lambda _m: down)
    assert search_all(sources, "login").failed == ("app_knowledge",)
