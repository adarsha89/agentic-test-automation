"""The answer's shape, and the check that its citations are real. No model in here."""

from pathlib import Path

from pydantic import BaseModel, Field

PREFIX = "/target_app/"
MOUNTED = ("src/", "tests/")


class Citation(BaseModel):
    path: str = Field(description="File path starting with /target_app/")
    quote: str = Field(min_length=8, description="One line of code, copied exactly")


class KnowledgeAnswer(BaseModel):
    """The final answer to the user's question."""

    answer: str = Field(description="The answer in plain Markdown")
    citations: list[Citation] = Field(description="The code that proves the answer")
    gaps: list[str] = Field(default_factory=list, description="What could not be found or confirmed")


def _squash(text: str) -> str:
    return " ".join(text.split())


def locate(citation: Citation, target: Path) -> int | str:
    """The line where the quote starts, or the problem. The model isn't asked for the line:
    models miscount, and code can look it up."""
    relative = citation.path.removeprefix(PREFIX)
    if relative == citation.path or not relative.startswith(MOUNTED) or ".." in relative:
        return f"{citation.path}: not a target_app source path"
    file = target / relative
    if not file.is_file():
        return f"{citation.path}: no such file"
    lines = file.read_text("utf-8").splitlines()
    quoted = [_squash(line) for line in citation.quote.strip().splitlines()]
    for number in range(1, len(lines) - len(quoted) + 2):
        window = [_squash(line) for line in lines[number - 1 : number - 1 + len(quoted)]]
        if all(part in line for part, line in zip(quoted, window, strict=True)):
            return number
    return f"{citation.path}: not in the file: {citation.quote.strip()!r}"


def problems(answer: KnowledgeAnswer, target: Path) -> list[str]:
    if not answer.citations:
        return [] if answer.gaps else ["the answer cites nothing and reports no gap"]
    return [found for c in answer.citations if isinstance(found := locate(c, target), str)]
