"""One story from several sources: Jira, Confluence pages, files and typed text.

Code reads every source and builds the story text; the Requirement Agent only reads it.
One source: its text as before. Several: one <source kind=… ref=…> block each, so the
model can tell them apart, quote them, and ask when they disagree (requirement_analysis v2).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from agentic_qa.state import SourceKind, StorySource

MAX_SOURCES = 4
# Ollama only (ollama-fixes 1.12): per source, so 4 sources stay well inside
# APP_OLLAMA_NUM_CTX. Applied by `capped` when the Requirement Agent's model is Ollama.
MAX_SOURCE_CHARS = 8000
CUT_NOTE = "[... cut: the source is longer than {n} characters]"
_UNSAFE_REF = re.compile(r"[^A-Za-z0-9._-]")  # a ref goes into an attribute
_DAY = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})")


@dataclass(frozen=True)
class SourceText:
    source: StorySource
    text: str


def day(value: object) -> str:
    """YYYY-MM-DD from what sources give: "2026-12-09 18:49:54 IST" (mcp-atlassian),
    "2026-12-09T13:20:12Z", or a Unix timestamp (a file's stat, Chroma's updated_ts, as UTC).
    Anything else -> "" (unknown), never an error: a date is context, not a requirement."""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int | float):
        try:
            return datetime.fromtimestamp(value, tz=UTC).date().isoformat()
        except (OverflowError, OSError, ValueError):
            return ""
    if isinstance(value, str) and (m := _DAY.match(value.strip())):
        try:
            return datetime(int(m[1]), int(m[2]), int(m[3])).date().isoformat()
        except ValueError:
            return ""
    return ""


def make_source(
    kind: SourceKind,
    ref: str,
    text: str,
    title: str = "",
    *,
    created: object = None,
    updated: object = None,
) -> SourceText:
    """The whole text: no cap here (see `capped`, Ollama only)."""
    text = text.strip()
    source = StorySource(
        kind=kind,
        ref=_UNSAFE_REF.sub("_", ref)[:80] or "-",
        title=" ".join(title.split())[:200],
        chars=len(text),
        created=day(created),
        updated=day(updated),
    )
    return SourceText(source, text)


def capped(s: SourceText, limit: int = MAX_SOURCE_CHARS) -> SourceText:
    """The source cut to `limit` characters, with a note saying so. Ollama only: the CLI
    calls it when the Requirement Agent's model is Ollama, never for a hosted model."""
    if len(s.text) <= limit:
        return s
    text = s.text[:limit].rstrip() + "\n" + CUT_NOTE.format(n=limit)
    return SourceText(s.source.model_copy(update={"chars": len(text), "truncated": True}), text)


def _block(s: SourceText) -> str:
    body = s.text.replace("</source>", "")  # the text can't close its own block
    title = f"Title: {s.source.title}\n" if s.source.title else ""
    dates = "".join(
        f' {name}="{value}"'
        for name, value in (("created", s.source.created), ("updated", s.source.updated))
        if value
    )
    return f'<source kind="{s.source.kind}" ref="{s.source.ref}"{dates}>\n{title}{body}\n</source>'


def combine(parts: Sequence[SourceText]) -> str:
    if not parts:
        raise ValueError("a story needs at least one source")
    if len(parts) == 1:  # nothing to compare: dates matter only between sources (in <source>)
        only = parts[0]
        return f"{only.source.title}\n\n{only.text}" if only.source.title else only.text
    return "\n\n".join(_block(p) for p in parts)
