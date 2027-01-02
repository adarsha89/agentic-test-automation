"""prepare(): clone + profile + incremental index; open_retriever(): search it read-only.
Local repos and a fake embedder: no network, no Ollama."""

from collections.abc import Callable
from pathlib import Path

import pytest

from agentic_qa.automation_repo import RepoError, open_retriever, prepare
from agentic_qa.automation_repo.ingest import open_collection
from agentic_qa.config import PROJECT_ROOT, Settings
from tests.automation_repo.conftest import (
    CountingEmbedder,
    Origin,
    fake_embed,
    fake_embed_documents,
    git,
    settings_for,
)


def _prepare(settings: Settings, origin: Origin, embed: Callable[[list[str]], list[list[float]]]):  # type: ignore[no-untyped-def]
    return prepare(settings, embed, allowed_prefixes=(origin.url,))


def test_prepare_clones_profiles_and_indexes(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    settings = settings_for(origin, workdir)
    embed = CountingEmbedder()

    prepared = _prepare(settings, origin, embed)

    assert prepared.root == settings.automation_repo_dir
    assert prepared.profile.kind == "has_tests" and len(prepared.profile.files) == 10
    s = prepared.summary
    assert (s.added, s.updated, s.removed, s.unchanged) == (10, 0, 0, 0)
    assert s.chunks == len(embed.texts) > 0
    assert not any("do-not-read" in t for t in embed.texts)  # .env never read


def test_a_second_sync_embeds_nothing_and_a_change_replaces_only_that_file(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    _prepare(settings_for(origin, workdir), origin, fake_embed_documents)

    again = CountingEmbedder()
    same = _prepare(settings_for(origin, workdir), origin, again)
    assert (same.summary.unchanged, same.summary.chunks, again.texts) == (10, 0, [])

    origin.commit_change("utils/url.ts", "export const changed = true;\n")
    (origin.path / "data" / "users.json").unlink()
    git(origin.path, "add", "-A")
    git(origin.path, "commit", "-q", "-m", "remove data")
    new = git(origin.path, "rev-parse", "HEAD")
    changed = CountingEmbedder()
    result = _prepare(settings_for(origin, workdir, automation_repo_commit=new), origin, changed)
    s = result.summary
    assert (s.added, s.updated, s.removed, s.unchanged) == (0, 1, 1, 8)
    assert changed.texts == [
        "// origin-with_tests/utils/url.ts:L1-L2 (helper)\n// utils/url.ts\n"
        "export const changed = true;\n"
    ]
    collection = open_collection(
        workdir / "index", "automation_repo", Settings().knowledge_embedding_id
    )
    paths = {m["doc_id"] for m in collection.get(include=["metadatas"])["metadatas"]}
    assert "data/users.json" not in paths and "utils/url.ts" in paths


def test_another_embedding_model_rebuilds_the_collection(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("framework_only")
    _prepare(settings_for(origin, workdir), origin, fake_embed_documents)
    embed = CountingEmbedder()
    other = settings_for(origin, workdir, knowledge_embedding_model="mxbai-embed-large")
    result = _prepare(other, origin, embed)
    assert result.summary.added == 6 and embed.texts  # everything re-embedded


def test_the_index_is_searched_read_only_with_chunk_ids_and_kinds(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("with_tests")
    settings = settings_for(origin, workdir)
    _prepare(settings, origin, fake_embed_documents)
    collection = open_collection(
        workdir / "index", "automation_repo", settings.knowledge_embedding_id
    )
    [stored] = collection.get(ids=["pages/login.page.ts#L1-L17"])["documents"]

    found = open_retriever(settings, fake_embed).search(stored, k=3)

    assert found[0].source_id == "pages/login.page.ts#L1-L17"  # the exact chunk is closest
    assert (found[0].source_type, found[0].source) == ("page_object", "automation_repo")
    assert found[0].updated  # the commit date


def test_the_index_is_made_with_the_configured_embedding_model(
    make_origin: Callable[[str], Origin], workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It was always Ollama, which the server on AWS doesn't have (2027-01-02)."""
    asked: list[str] = []

    class Hosted:
        embed_documents = staticmethod(fake_embed_documents)

    def embeddings(model: str, _: object) -> Hosted:
        asked.append(model)
        return Hosted()

    monkeypatch.setattr("agentic_qa.automation_repo.embeddings_for", embeddings)
    origin = make_origin("framework_only")
    name = "bedrock:amazon.titan-embed-text-v2:0"
    settings = settings_for(origin, workdir, knowledge_embedding_model=name)
    assert prepare(settings, allowed_prefixes=(origin.url,)).summary.added == 6
    assert asked == [name]


def test_prepare_says_what_is_missing(workdir: Path) -> None:
    with pytest.raises(RepoError, match="APP_AUTOMATION_REPO_URL"):
        prepare(Settings(automation_index_dir=workdir / "index"))


def test_a_failed_clone_is_a_repo_error(workdir: Path) -> None:
    settings = Settings(
        automation_repo_url="https://github.com/adarsha89/x.git",
        automation_repo_commit="b" * 40,
        automation_repo_dir=workdir / "clone",
        automation_index_dir=workdir / "index",
    )
    with pytest.raises(RepoError, match="automation repo: repository not allow-listed"):
        prepare(settings, fake_embed_documents, allowed_prefixes=("file://nothing",))


def test_an_index_failure_is_a_repo_error(
    make_origin: Callable[[str], Origin], workdir: Path
) -> None:
    origin = make_origin("framework_only")

    def broken(texts: list[str]) -> list[list[float]]:
        raise ConnectionError("ollama is not running")

    with pytest.raises(RepoError, match="index: ollama is not running"):
        _prepare(settings_for(origin, workdir), origin, broken)


def test_settings_need_a_pinned_commit_and_keep_paths_inside_the_project() -> None:
    with pytest.raises(ValueError, match="APP_AUTOMATION_REPO_COMMIT"):
        Settings(automation_repo_url="https://github.com/adarsha89/x.git")
    with pytest.raises(ValueError, match="APP_AUTOMATION_INDEX_DIR"):
        Settings(automation_index_dir=PROJECT_ROOT.parent / "index")
    with pytest.raises(ValueError, match="APP_AUTOMATION_REPO_DIR"):
        Settings(automation_repo_dir=PROJECT_ROOT.parent / "clone")
    assert not Settings().automation_repo_configured
