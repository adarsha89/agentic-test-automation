"""The team's automation repo: clone (pinned), ingest into its own collection, profile.

    prepare(settings)  -> PreparedRepo(root, profile, summary)   # before any model call
    open_retriever(settings) -> Retriever over that collection    # for repo_analysis

Off unless APP_AUTOMATION_REPO_URL (+ _COMMIT) is set and the CLI gets --automation-repo.
"""

from dataclasses import dataclass
from pathlib import Path

from agentic_qa.automation_repo.checkout import (
    CheckoutError,
    commit_date,
    ensure_checkout,
    globs,
    list_files,
)
from agentic_qa.automation_repo.chunking import analyze, chunks
from agentic_qa.automation_repo.ingest import (
    EmbedDocuments,
    IndexedFile,
    IngestSummary,
    file_hash,
    open_collection,
    sync,
)
from agentic_qa.automation_repo.inventory import build_profile
from agentic_qa.engine.config import EngineConfig
from agentic_qa.knowledge.chroma import ChromaRetriever, Embed, SourceConfig, embeddings_for
from agentic_qa.knowledge.retriever import KnowledgeError
from agentic_qa.state import RepoProfile

__all__ = [
    "CheckoutError",
    "PreparedRepo",
    "RepoError",
    "checkout",
    "open_retriever",
    "prepare",
]

SOURCE_NAME = "automation_repo"


class RepoError(RuntimeError):
    """The automation repo can't be prepared: not configured, clone failed, index failed."""


@dataclass(frozen=True)
class PreparedRepo:
    root: Path
    profile: RepoProfile
    summary: IngestSummary


def _embedder(settings: EngineConfig) -> EmbedDocuments:
    """The same model as the search (open_retriever). It was always Ollama's, which AWS doesn't
    have (2027-01-02)."""
    return embeddings_for(settings.knowledge_embedding_model, settings).embed_documents


def _prefixes(settings: EngineConfig, given: tuple[str, ...] | None) -> tuple[str, ...]:
    return given if given is not None else globs(settings.automation_repo_allowed_prefixes)


def _token(settings: EngineConfig) -> str | None:
    secret = settings.automation_repo_token
    return secret.get_secret_value() if secret else None


def checkout(settings: EngineConfig, *, allowed_prefixes: tuple[str, ...] | None = None) -> Path:
    """--repo-tests: the clone at the pinned commit; no index, no model (D87)."""
    url, commit = settings.automation_repo_url, settings.automation_repo_commit
    if not url or not commit:
        raise RepoError("--repo-tests needs APP_AUTOMATION_REPO_URL and APP_AUTOMATION_REPO_COMMIT")
    try:
        return ensure_checkout(
            url,
            commit,
            settings.automation_repo_dir,
            allowed_prefixes=_prefixes(settings, allowed_prefixes),
            token=_token(settings),
        )
    except CheckoutError as exc:
        raise RepoError(f"automation repo: {exc}") from exc


def prepare(
    settings: EngineConfig,
    embed_documents: EmbedDocuments | None = None,
    *,
    allowed_prefixes: tuple[str, ...] | None = None,
) -> PreparedRepo:
    """Clone or update the repo at the pinned commit, profile it, sync its index."""
    url, commit = settings.automation_repo_url, settings.automation_repo_commit
    if not url or not commit:
        raise RepoError(
            "--automation-repo needs APP_AUTOMATION_REPO_URL and APP_AUTOMATION_REPO_COMMIT"
        )
    try:
        root = ensure_checkout(
            url,
            commit,
            settings.automation_repo_dir,
            allowed_prefixes=_prefixes(settings, allowed_prefixes),
            token=_token(settings),
        )
        paths = list_files(
            root, globs(settings.automation_repo_include), globs(settings.automation_repo_exclude)
        )
        updated = commit_date(root, commit)
    except CheckoutError as exc:
        raise RepoError(f"automation repo: {exc}") from exc
    infos, files = [], []
    name = url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    for path in paths:
        raw = (root / path).read_bytes()
        info = analyze(path, raw)
        infos.append(info)
        files.append(IndexedFile(path, file_hash(raw), tuple(chunks(info, name))))
    profile = build_profile(url, commit, infos)
    try:
        collection = open_collection(
            settings.automation_index_dir,
            settings.automation_repo_collection,
            settings.knowledge_embedding_id,
        )
        summary = sync(
            collection,
            files,
            embed_documents or _embedder(settings),
            commit=commit,
            updated=updated,
        )
    except Exception as exc:  # Ollama down, a broken index: say what failed, before any model
        raise RepoError(f"automation repo index: {exc}") from exc
    return PreparedRepo(root=root, profile=profile, summary=summary)


def reopen(settings: EngineConfig) -> PreparedRepo:
    """A resumed run: the clone as the run left it. No checkout (it would drop the branch the
    run works on) and no embedding."""
    url, commit = settings.automation_repo_url, settings.automation_repo_commit
    root = settings.automation_repo_dir
    if not url or not commit or not (root / ".git").exists():
        raise RepoError("the run's copy of the automation repo is gone: start a new run")
    include = globs(settings.automation_repo_include)
    exclude = globs(settings.automation_repo_exclude)
    try:
        paths = list_files(root, include, exclude)
    except CheckoutError as exc:
        raise RepoError(f"automation repo: {exc}") from exc
    infos = [analyze(p, (root / p).read_bytes()) for p in paths]
    profile = build_profile(url, commit, infos)
    return PreparedRepo(root, profile, IngestSummary(0, 0, 0, len(paths), 0))


def open_retriever(settings: EngineConfig, embed: Embed | None = None) -> ChromaRetriever:
    """Read-only search over the repo's collection (the same code as APP_KNOWLEDGE_*)."""
    source = SourceConfig(
        name=SOURCE_NAME,
        collection=settings.automation_repo_collection,
        path=settings.automation_index_dir,
    )
    try:
        return ChromaRetriever.connect(source, settings, embed)
    except KnowledgeError as exc:
        raise RepoError(str(exc)) from exc
