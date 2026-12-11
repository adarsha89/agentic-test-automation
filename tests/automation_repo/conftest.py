"""A real git repo made from tests/data/automation_repos/<name>, cloned through a local path
(no network). The allow-list is passed in for tests, as in the Knowledge Assistant."""

import hashlib
import shutil
import subprocess
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from agentic_qa.config import SANDBOX_ROOT, Settings

DATA = Path(__file__).parents[1] / "data" / "automation_repos"
DIMENSIONS = 16


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(  # noqa: S603 (fixed argv, a test repo in sandbox/)
        ["git", "-C", str(repo), *args],  # noqa: S607 (git from PATH)
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


@dataclass(frozen=True)
class Origin:
    path: Path  # the "remote": a local repo
    url: str  # what Settings.automation_repo_url gets
    commit: str

    def commit_change(self, relative: str, text: str) -> str:
        (self.path / relative).write_text(text, encoding="utf-8")
        git(self.path, "add", "-A")
        git(self.path, "commit", "-q", "-m", f"change {relative}")
        return git(self.path, "rev-parse", "HEAD")


def fake_embed(text: str) -> list[float]:
    """Deterministic, no Ollama: similar texts don't land close, but every text has a vector."""
    digest = hashlib.sha256(text.encode()).digest()
    return [b / 255 for b in digest[:DIMENSIONS]]


def fake_embed_documents(texts: Sequence[str]) -> list[list[float]]:
    return [fake_embed(t) for t in texts]


class CountingEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return fake_embed_documents(texts)


@pytest.fixture
def workdir() -> Iterator[Path]:
    """Inside sandbox/ (the index dir must be) and inside the project (the clone must be)."""
    root = SANDBOX_ROOT / "pytest" / f"repo-{uuid.uuid4().hex[:12]}"
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def make_origin(workdir: Path) -> Callable[[str], Origin]:
    def make(name: str) -> Origin:
        path = workdir / f"origin-{name}"
        shutil.copytree(DATA / name, path)
        # files that must never be read: a secret and a dependency folder
        (path / ".env").write_text("API_TOKEN=do-not-read\n", encoding="utf-8")
        (path / "node_modules" / "lib").mkdir(parents=True)
        (path / "node_modules" / "lib" / "index.ts").write_text("export const x = 1;\n")
        git(path, "init", "-q", "-b", "main")
        git(path, "config", "user.name", "test")
        git(path, "config", "user.email", "test@localhost")
        git(path, "add", "-A", "-f")  # -f: .env and node_modules are tracked ON PURPOSE here
        git(path, "commit", "-q", "-m", "initial")
        return Origin(path, str(path), git(path, "rev-parse", "HEAD"))

    return make


def settings_for(origin: Origin, workdir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "automation_repo_url": origin.url,
        "automation_repo_commit": origin.commit,
        "automation_repo_dir": workdir / "clone",
        "automation_index_dir": workdir / "index",
        **overrides,
    }
    return Settings(**values)  # type: ignore[arg-type]
