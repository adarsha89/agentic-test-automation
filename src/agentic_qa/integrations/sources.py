"""One story from several sources: Jira, Confluence pages, files and typed text.

Code reads every source and builds the story text; the Requirement Agent only reads it.
One source: its text as before. Several: one <source kind=… ref=…> block each, so the
model can tell them apart, quote them, and ask when they disagree (requirement_analysis v2).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_qa.state import SourceKind, StorySource

MAX_SOURCES = 4
MAX_SOURCE_CHARS = 8000  # per source: 4 sources stay well inside APP_OLLAMA_NUM_CTX
CUT_NOTE = "[... cut: the source is longer than {n} characters]"
_UNSAFE_REF = re.compile(r"[^A-Za-z0-9._-]")  # a ref goes into an attribute


@dataclass(frozen=True)
class SourceText:
    source: StorySource
    text: str


def make_source(kind: SourceKind, ref: str, text: str, title: str = "") -> SourceText:
    text = text.strip()
    truncated = len(text) > MAX_SOURCE_CHARS
    if truncated:
        text = text[:MAX_SOURCE_CHARS].rstrip() + "\n" + CUT_NOTE.format(n=MAX_SOURCE_CHARS)
    source = StorySource(
        kind=kind,
        ref=_UNSAFE_REF.sub("_", ref)[:80] or "-",
        title=" ".join(title.split())[:200],
        chars=len(text),
        truncated=truncated,
    )
    return SourceText(source, text)


def _block(s: SourceText) -> str:
    body = s.text.replace("</source>", "")  # the text can't close its own block
    title = f"Title: {s.source.title}\n" if s.source.title else ""
    return f'<source kind="{s.source.kind}" ref="{s.source.ref}">\n{title}{body}\n</source>'


def combine(parts: Sequence[SourceText]) -> str:
    if not parts:
        raise ValueError("a story needs at least one source")
    if len(parts) == 1:
        only = parts[0]
        return f"{only.source.title}\n\n{only.text}" if only.source.title else only.text
    return "\n\n".join(_block(p) for p in parts)
