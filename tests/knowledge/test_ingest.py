"""One ingestion for the terminal and the server: only changed files are embedded."""

from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from agentic_qa.cli import main
from agentic_qa.config import Settings
from agentic_qa.knowledge import ingest


class Fake(Embeddings):
    def __init__(self) -> None:
        self.seen: list[str] = []
        self.down = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.down:
            raise ConnectionError("the embedding service is down")
        self.seen += texts
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Fake:
    embeddings = Fake()
    monkeypatch.setattr(ingest, "embeddings_for", lambda *_: embeddings)
    return embeddings


def test_only_what_changed_is_embedded(tmp_path: Path, fake: Fake) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "cart.md").write_text("A cart holds 10 items.")
    (docs / "login.txt").write_text("Three wrong passwords lock the account.")

    def run() -> tuple[ingest.IngestResult, int]:
        return ingest.ingest_folder(docs, tmp_path / "index", "rules", Settings())

    first, total = run()
    assert first.indexed == ("cart.md", "login.txt") and total == 2
    assert run()[0].unchanged == ("cart.md", "login.txt")

    (docs / "cart.md").write_text("A cart holds 20 items.")
    (docs / "login.txt").unlink()
    fake.down = True
    with pytest.raises(ConnectionError):  # nothing was deleted before the new text was ready
        run()
    fake.down, fake.seen = False, []
    result, total = run()
    assert fake.seen == ["A cart holds 20 items."]
    assert result.removed == ("login.txt",) and total == 1


def test_the_command(tmp_path: Path, fake: Fake, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a.md").write_text("x")
    args = ["knowledge", "ingest", str(tmp_path), "--index", str(tmp_path / "i")]
    assert main([*args, "--collection", "rules"]) == 0
    assert "now holds 1 chunks in 'rules'" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["knowledge", "ingest", str(tmp_path / "nope")])
