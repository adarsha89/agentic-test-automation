"""Open one uploaded file in a process of its own: no secrets, limited memory and time (H: a
PDF or JSON parser is the first thing hostile input reaches).

    python -m agentic_qa_server.worker.parse <file>     # JSON on stdout
"""

import json
import logging
import os
import resource
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_TEXT = 5_000_000
TIMEOUT_S = 120
SRC = Path(__file__).parents[2]  # in the image our packages are not installed
log = logging.getLogger("parse")


class ParseError(ValueError):
    """Why the file can't be used, in words for its owner."""


@dataclass(frozen=True)
class Parsed:
    text: str
    metadata: dict[str, Any]


def check_type(path: Path) -> None:
    """The content must be what the file name says."""
    with path.open("rb") as file:
        head = file.read(1024)
    if path.suffix.lower() == ".pdf":
        if not head.startswith(b"%PDF-"):
            raise ParseError("this is not a PDF file")
        return
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ParseError("save the file as UTF-8 text and upload it again") from exc
    if "\x00" in text:
        raise ParseError("this is not a text file")
    if path.suffix.lower() == ".json" and not isinstance(json.loads(text), list):
        raise ParseError("a JSON file must be a list of objects")


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    if sys.platform == "linux":  # macOS does not enforce it
        resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))


def parse_file(path: Path) -> list[Parsed]:
    """Worker side: the file's documents (one per page, row or item). Raises ParseError."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": "/nonexistent", "PYTHONPATH": str(SRC)}
    argv = [sys.executable, "-m", "agentic_qa_server.worker.parse", str(path)]
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv)
            argv, env=env, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise ParseError("the file takes too long to read") from exc
    try:
        answer = json.loads(done.stdout)
    except ValueError as exc:
        log.error("parser exit %s: %s", done.returncode, done.stderr.strip()[-200:])
        raise ParseError("the file could not be read: it may be too large. Try again") from exc
    if "error" in answer:
        raise ParseError(str(answer["error"])[:300])
    return [Parsed(d["text"], d["metadata"]) for d in answer["documents"]]


def main() -> None:
    _limits()
    path = Path(sys.argv[1])
    try:
        check_type(path)
        from agentic_qa.knowledge.ingest import KnowledgeFile, load_files

        file = KnowledgeFile(path, path.name, "", datetime.now(UTC))
        documents = [
            {"text": d.page_content, "metadata": d.metadata}
            for d in load_files([file])
            if d.page_content.strip()
        ]
        if not documents:
            raise ParseError("the file has no text (a scanned PDF has only pictures)")
        if sum(len(d["text"]) for d in documents) > MAX_TEXT:
            raise ParseError("the file has too much text: split it")
        print(json.dumps({"documents": documents}))
    except ParseError as exc:
        print(json.dumps({"error": str(exc)}))
    except Exception as exc:  # any parser's own error
        print(json.dumps({"error": f"the file can't be read ({type(exc).__name__})"}))


if __name__ == "__main__":
    main()
