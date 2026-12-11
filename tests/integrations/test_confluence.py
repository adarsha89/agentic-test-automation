import json

import pytest

from agentic_qa.integrations.confluence import (
    ConfluenceError,
    fetch_page,
    page_from_answer,
    page_id,
)
from agentic_qa.tools.mcp_client import ToolBoundaryError
from agentic_qa.tools.mcp_servers import CONFLUENCE_READ_TOOLS
from tests.integrations.fakes import FakeCaller

SITE = "https://example.atlassian.net/wiki"
# mcp-atlassian 0.24.8 get_page(include_metadata=True): {"metadata": to_simplified_dict()}
PAGE = {
    "metadata": {
        "id": "123",
        "title": "Login spec",
        "space": {"key": "QA", "name": "QA"},
        "content": {"value": "# Login\nLocked users see an error.", "format": "view"},
    }
}


async def test_one_page_is_read_by_id_with_the_read_tool_only() -> None:
    reader = FakeCaller(CONFLUENCE_READ_TOOLS, confluence_get_page=[PAGE])
    got = await fetch_page(reader, f"{SITE}/spaces/QA/pages/123/Login+spec", base_url=SITE)
    assert (got.source.ref, got.source.title, got.text) == (
        "123",
        "Login spec",
        "# Login\nLocked users see an error.",
    )
    assert (got.source.kind, got.source.created, got.source.updated) == ("confluence", "", "")
    assert reader.calls == [
        (
            "confluence_get_page",
            {"page_id": "123", "include_metadata": True, "convert_to_markdown": True},
        )
    ]


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("123", "123"),
        (f"{SITE}/spaces/QA/pages/456/Title", "456"),
        (f"{SITE}/spaces/QA/pages/edit-v2/789", "789"),
        (f"{SITE}/pages/viewpage.action?pageId=42", "42"),
    ],
)
def test_page_ids_and_urls_on_the_site(ref: str, expected: str) -> None:
    assert page_id(ref, SITE) == expected


@pytest.mark.parametrize(
    "ref",
    [
        "https://evil.example.com/wiki/spaces/QA/pages/1/x",  # another host
        "http://example.atlassian.net/wiki/spaces/QA/pages/1/x",  # not https
        f"{SITE}/x/AbCd",  # tiny link: not resolved by us
        "12a",
        "../123",
    ],
)
async def test_other_references_are_refused_before_any_call(ref: str) -> None:
    reader = FakeCaller(CONFLUENCE_READ_TOOLS, confluence_get_page=[PAGE])
    with pytest.raises(ConfluenceError):
        await fetch_page(reader, ref, base_url=SITE)
    assert reader.calls == []


def test_a_page_outside_the_allowed_spaces_is_refused() -> None:
    with pytest.raises(ConfluenceError, match="space QA"):
        page_from_answer("123", json.dumps(PAGE), {"DEV"})
    assert page_from_answer("123", json.dumps(PAGE), {"QA"})[0] == "Login spec"


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        json.dumps({"error": "Failed to retrieve page by ID '9'"}),
        json.dumps({"metadata": {"title": "Empty", "space": {"key": "QA"}}}),
    ],
)
def test_unusable_answers_fail(answer: str) -> None:
    with pytest.raises(ConfluenceError):
        page_from_answer("9", answer, ())


async def test_the_reader_cannot_write() -> None:
    reader = FakeCaller(CONFLUENCE_READ_TOOLS)
    with pytest.raises(ToolBoundaryError):
        await reader.call("confluence_update_page", {"page_id": "123"})


async def test_the_page_dates_come_from_its_metadata() -> None:
    # recorded from mcp-atlassian 0.24.8 (page 753668, 2026-12-10)
    dated = {"metadata": {**PAGE["metadata"], "created": "2026-12-09 18:50:12 IST",
                          "updated": "2026-12-10 09:01:00 IST"}}  # fmt: skip
    reader = FakeCaller(CONFLUENCE_READ_TOOLS, confluence_get_page=[dated])
    got = await fetch_page(reader, "123", base_url=SITE)
    assert (got.source.created, got.source.updated) == ("2026-12-09", "2026-12-10")


async def test_updated_falls_back_to_the_latest_version_date() -> None:
    dated = {"metadata": {**PAGE["metadata"], "version_date": "2026-12-09T13:20:12.272Z"}}
    reader = FakeCaller(CONFLUENCE_READ_TOOLS, confluence_get_page=[dated])
    got = await fetch_page(reader, "123", base_url=SITE)
    assert (got.source.created, got.source.updated) == ("", "2026-12-09")
