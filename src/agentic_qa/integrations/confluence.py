"""Confluence pages as story sources (read-only).

Code resolves the page id (a numeric id, or a page URL on the configured site), calls ONE
tool (`confluence_get_page`), and checks the page's space against APP_CONFLUENCE_SPACES.
The page text is untrusted data: it reaches the Requirement Agent only inside a <source>
block, and that agent has no tools.
"""

import re
from collections.abc import Collection, Mapping
from typing import Any
from urllib.parse import parse_qs, urlsplit

from agentic_qa.integrations.sources import SourceText, make_source
from agentic_qa.tools.mcp_client import ToolCaller, loads

PAGE_ID = re.compile(r"^[0-9]{1,20}$")
_PAGE_PATH = re.compile(r"/pages/(?:edit-v2/)?([0-9]{1,20})(?:/|$)")


class ConfluenceError(RuntimeError):
    pass


def page_id(ref: str, base_url: str) -> str:
    """A page id, or the id from a page URL on the configured Confluence site."""
    ref = ref.strip()
    if PAGE_ID.fullmatch(ref):
        return ref
    url, site = urlsplit(ref), urlsplit(base_url)
    if url.scheme != "https" or url.hostname != site.hostname:
        raise ConfluenceError(f"{ref!r}: give a page id or a page URL on {site.hostname}")
    if match := _PAGE_PATH.search(url.path):
        return match.group(1)
    ids = parse_qs(url.query).get("pageId", [])
    if len(ids) == 1 and PAGE_ID.fullmatch(ids[0]):
        return ids[0]
    raise ConfluenceError(f"{ref!r}: no page id in this URL (tiny links are not accepted)")


def page_from_answer(pid: str, answer: str, spaces: Collection[str]) -> tuple[str, str]:
    """(title, markdown) from mcp-atlassian's get_page answer with include_metadata=true:
    {"metadata": {"id", "title", "space": {"key"}, "content": {"value", "format"}, ...}}."""
    data = loads(answer)
    if not isinstance(data, Mapping) or not data:
        raise ConfluenceError(f"page {pid}: the server's answer is not a page")
    if "error" in data:
        raise ConfluenceError(f"page {pid}: {str(data['error'])[:300]}")
    meta: Any = data.get("metadata", data)
    if not isinstance(meta, Mapping):
        raise ConfluenceError(f"page {pid}: no page metadata")
    space = meta.get("space")
    key = str(space.get("key", "")) if isinstance(space, Mapping) else ""
    if spaces and key not in spaces:
        raise ConfluenceError(f"page {pid} is in space {key or '?'}, not in {sorted(spaces)}")
    content = meta.get("content")
    text = str(content.get("value", "")) if isinstance(content, Mapping) else ""
    if not text.strip():
        raise ConfluenceError(f"page {pid} has no text")
    return str(meta.get("title", "")).strip(), text.strip()


def page_dates(answer: str) -> tuple[str, str]:
    """(created, updated) from the page metadata ("2026-12-09 18:50:12 IST"); "" if absent.
    `updated` falls back to `version_date`, the time of the page's latest version."""
    data = loads(answer)
    meta: Any = data.get("metadata", data) if isinstance(data, Mapping) else None
    if not isinstance(meta, Mapping):
        return "", ""
    created = str(meta.get("created") or "")
    updated = str(meta.get("updated") or meta.get("version_date") or "")
    return created, updated


async def fetch_page(
    reader: ToolCaller, ref: str, *, base_url: str, spaces: Collection[str] = ()
) -> SourceText:
    """The page as a story source: ref = page id, its title, markdown and created/updated."""
    pid = page_id(ref, base_url)
    answer = await reader.call(
        "confluence_get_page",
        {"page_id": pid, "include_metadata": True, "convert_to_markdown": True},
    )
    title, text = page_from_answer(pid, answer, spaces)
    created, updated = page_dates(answer)
    return make_source("confluence", pid, text, title, created=created, updated=updated)
