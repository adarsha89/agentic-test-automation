import json

import pytest

from agentic_qa.config import PROJECT_ROOT
from agentic_qa.integrations.jira import (
    JiraError,
    defect_drafts,
    fetch_story,
    file_defect,
    first_key,
    story_from_issue,
)
from agentic_qa.state import DefectDraft
from agentic_qa.tools.mcp_client import ToolBoundaryError
from agentic_qa.tools.mcp_servers import JIRA_READ_TOOLS, JIRA_WRITE_TOOLS
from tests.integrations.data import BUG, DRIFT, E2E_PASSWORD, FAILED, PLAN
from tests.integrations.fakes import FakeCaller

READER_ANSWER = {"key": "KAN-7", "summary": "Login", "description": "As a user I can log in"}


async def test_the_story_is_read_with_a_read_tool_only() -> None:
    reader = FakeCaller(JIRA_READ_TOOLS, jira_get_issue=[READER_ANSWER])
    story = await fetch_story(reader, "KAN-7")
    assert story.text == "Login\n\nAs a user I can log in"
    assert (story.source.kind, story.source.ref) == ("jira", "KAN-7")
    assert (story.source.created, story.source.updated) == ("", "")  # the answer had none
    assert reader.calls == [
        (
            "jira_get_issue",
            {
                "issue_key": "KAN-7",
                "fields": "summary,description,created,updated",
                "comment_limit": 0,
            },
        )
    ]


async def test_the_issue_dates_are_kept() -> None:
    # mcp-atlassian 0.24.8 answer shape (SHOP-6, 2026-12-10)
    dated = {
        **READER_ANSWER,
        "created": "2026-12-09 18:49:54 IST",
        "updated": "2026-12-10 08:00:00 IST",
    }
    reader = FakeCaller(JIRA_READ_TOOLS, jira_get_issue=[dated])
    story = await fetch_story(reader, "KAN-7")
    assert (story.source.created, story.source.updated) == ("2026-12-09", "2026-12-10")


def test_raw_jira_shape_and_adf_are_understood() -> None:
    raw = {"key": "KAN-7", "fields": {"summary": "S", "description": {"text": "D"}}}
    assert story_from_issue("KAN-7", json.dumps(raw)) == "S\n\nD"


@pytest.mark.parametrize("answer", ["not json", "{}", json.dumps({"description": "no summary"})])
def test_unusable_answers_fail(answer: str) -> None:
    with pytest.raises(JiraError):
        story_from_issue("KAN-7", answer)


@pytest.mark.parametrize("key", ["kan-7", "KAN 7", "KAN-7; drop", "../KAN-7"])
async def test_only_issue_keys_are_sent(key: str) -> None:
    reader = FakeCaller(JIRA_READ_TOOLS, jira_get_issue=[READER_ANSWER])
    with pytest.raises(JiraError, match="not an issue key"):
        await fetch_story(reader, key)
    assert reader.calls == []


async def test_the_reader_cannot_write() -> None:
    reader = FakeCaller(JIRA_READ_TOOLS)
    with pytest.raises(ToolBoundaryError):
        await reader.call("jira_create_issue", {"summary": "x"})


def _drafts() -> tuple[DefectDraft, ...]:
    return defect_drafts(
        (DRIFT, BUG),
        FAILED,
        PLAN,
        story_id="KAN-7",
        run_id="r1",
        secrets=[E2E_PASSWORD, "s3cret-demo"],
        roots=[PROJECT_ROOT],
    )


def test_only_product_bugs_become_drafts_redacted() -> None:
    [draft] = _drafts()
    assert draft.test_id == "SC-2" and draft.story_key == "KAN-7"
    assert draft.summary == "[agentic-qa] KAN-7 SC-2: Locked user sees an error"
    assert E2E_PASSWORD not in draft.description and "[REDACTED]" in draft.description
    assert str(PROJECT_ROOT) not in draft.description and "<root>/sandbox" in draft.description
    assert "Location: sc-2.spec.ts:9" in draft.description
    assert "Trace (in the run folder): test-results/sc-2/trace.zip" in draft.description


def test_same_failure_same_fingerprint() -> None:
    assert _drafts()[0].fingerprint == _drafts()[0].fingerprint
    other = defect_drafts((BUG,), FAILED, PLAN, story_id="KAN-8", run_id="r2", secrets=[], roots=[])
    assert other[0].fingerprint != _drafts()[0].fingerprint  # another story


def test_a_story_id_that_is_not_a_key_gets_no_link() -> None:
    [d] = defect_drafts((BUG,), FAILED, PLAN, story_id="local", run_id="r", secrets=[], roots=[])
    assert d.story_key is None


async def test_a_new_defect_is_created_labelled_and_linked() -> None:
    [draft] = _drafts()
    writer = FakeCaller(
        JIRA_WRITE_TOOLS,
        jira_search=[{"total": 0, "issues": []}],
        jira_create_issue=[{"message": "Issue created successfully", "issue": {"key": "KAN-41"}}],
        jira_create_issue_link=[{"success": True}],
    )
    filed = await file_defect(writer, draft, "KAN")
    assert (filed.key, filed.created, filed.linked_to) == ("KAN-41", True, "KAN-7")
    assert writer.names() == ["jira_search", "jira_create_issue", "jira_create_issue_link"]
    create = writer.calls[1][1]
    assert create["project_key"] == "KAN" and create["issue_type"] == "Bug"
    assert json.loads(create["additional_fields"]) == {"labels": ["agentic-qa", draft.fingerprint]}
    assert f'labels = "{draft.fingerprint}"' in writer.calls[0][1]["jql"]


async def test_an_existing_defect_is_not_filed_again() -> None:
    [draft] = _drafts()
    writer = FakeCaller(JIRA_WRITE_TOOLS, jira_search=[{"issues": [{"key": "KAN-40"}]}])
    filed = await file_defect(writer, draft, "KAN")
    assert (filed.key, filed.created) == ("KAN-40", False)
    assert writer.names() == ["jira_search"]


async def test_no_key_in_the_answer_fails() -> None:
    [draft] = _drafts()
    writer = FakeCaller(
        JIRA_WRITE_TOOLS, jira_search=[{"issues": []}], jira_create_issue=["Issue created"]
    )
    with pytest.raises(JiraError, match="no issue key"):
        await file_defect(writer, draft, "KAN")


def test_first_key_finds_nested_keys_only() -> None:
    assert first_key({"issue": {"fields": {}, "key": "KAN-9"}}) == "KAN-9"
    assert first_key({"key": "not-a-key", "x": ["KAN-3"]}) == "KAN-3"
    assert first_key({"total": 0}) is None
