"""Jira (Step 11a, D60/D61): read a story; draft, approve, then file product-bug defects.

- `fetch_story` uses the READ-ONLY server. The story text is untrusted (the Requirement Agent
  puts it in a <story> block, as for --story).
- `defect_drafts` is pure: code turns each product_bug diagnosis into a DefectDraft. No model
  writes ticket text, so a story or page can't make the workflow file anything.
- `file_defects` uses the WRITER server, started only after approval. It searches for the
  fingerprint label first: the same failure is never filed twice.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentic_qa.integrations.sources import SourceText, make_source
from agentic_qa.state import (
    DefectDraft,
    ExecutionResult,
    FailureDiagnosis,
    FiledDefect,
    TestPlan,
)
from agentic_qa.tools.mcp_client import ToolCaller, loads

ISSUE_KEY = re.compile(r"^[A-Z][A-Z0-9]{1,9}-\d+$")
MAX_STORY_CHARS = 8000
LINK_TYPE = "Relates"  # Jira Cloud's default link type name


class JiraError(RuntimeError):
    pass


# ---- read -------------------------------------------------------------------------------


def _field(issue: Mapping[str, Any], name: str) -> str:
    """mcp-atlassian's simplified dict has top-level fields; raw Jira nests them in fields."""
    value = issue.get(name)
    if value is None and isinstance(issue.get("fields"), Mapping):
        value = issue["fields"].get(name)
    if isinstance(value, Mapping):  # ADF or {"name": ...}
        value = value.get("text") or value.get("name") or json.dumps(value)
    return str(value or "").strip()


def story_from_issue(key: str, answer: str) -> str:
    issue = loads(answer)
    if not isinstance(issue, Mapping) or not issue:
        raise JiraError(f"{key}: the server's answer is not an issue")
    summary, description = _field(issue, "summary"), _field(issue, "description")
    if not summary:
        raise JiraError(f"{key}: no summary")
    return f"{summary}\n\n{description}".strip()[:MAX_STORY_CHARS]


def issue_dates(answer: str) -> tuple[str, str]:
    """(created, updated) as the server gives them ("2026-12-09 18:49:54 IST"); "" if absent."""
    issue = loads(answer)
    if not isinstance(issue, Mapping):
        return "", ""
    return _field(issue, "created"), _field(issue, "updated")


async def fetch_story(reader: ToolCaller, key: str) -> SourceText:
    """The issue as a story source: summary + description, with its created/updated dates."""
    if not ISSUE_KEY.fullmatch(key):
        raise JiraError(f"{key!r} is not an issue key like KAN-7")
    answer = await reader.call(
        "jira_get_issue",
        {"issue_key": key, "fields": "summary,description,created,updated", "comment_limit": 0},
    )
    created, updated = issue_dates(answer)
    return make_source("jira", key, story_from_issue(key, answer), created=created, updated=updated)


# ---- draft (pure) -----------------------------------------------------------------------


def redact(text: str, secrets: Iterable[str], roots: Iterable[Path]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    for root in roots:
        text = text.replace(str(root), "<root>")
    return text


def fingerprint(story: str, test_id: str, location: str | None, category: str) -> str:
    raw = "|".join((story, test_id, location or "", category))
    return "aqa-" + hashlib.sha256(raw.encode()).hexdigest()[:8]


def defect_drafts(
    diagnoses: Sequence[FailureDiagnosis],
    execution: ExecutionResult | None,
    plan: TestPlan | None,
    *,
    story_id: str,
    run_id: str,
    secrets: Sequence[str],
    roots: Sequence[Path],
) -> tuple[DefectDraft, ...]:
    outcomes = {o.test_id: o for o in execution.outcomes} if execution else {}
    scenarios = {s.id: s for s in plan.scenarios} if plan else {}
    story_key = story_id if ISSUE_KEY.fullmatch(story_id) else None
    drafts: list[DefectDraft] = []
    for d in diagnoses:
        if d.category != "product_bug":
            continue
        o = outcomes.get(d.test_id)
        s = scenarios.get(d.test_id)
        error = (o.error or "").splitlines()[0] if o and o.error else ""
        lines = [
            f"Found by agentic-qa run {run_id}, test {d.test_id}.",
            "",
            f"Root cause (confidence {d.confidence:.2f}): {d.root_cause}",
        ]
        if s is not None:
            lines += ["", f"Scenario: {s.title}"] + [f"- step: {x}" for x in s.steps]
            lines += [f"- expected: {x}" for x in s.expected]
        if error:
            lines += ["", f"Error: {error}"]
        if o and o.error_location:
            lines.append(f"Location: {o.error_location}")
        if d.evidence:
            lines += ["", "Evidence:"] + [f"- {e}" for e in d.evidence]
        if o and o.trace:
            lines += ["", f"Trace (in the run folder): {o.trace}"]
        description = redact("\n".join(lines), secrets, roots)[:4000]
        title = (s.title if s else d.test_id)[:80]
        drafts.append(
            DefectDraft(
                test_id=d.test_id,
                story_key=story_key,
                summary=redact(f"[agentic-qa] {story_id} {d.test_id}: {title}", secrets, roots)[
                    :120
                ],
                description=description,
                fingerprint=fingerprint(story_id, d.test_id, o.error_location if o else None, "pb"),
            )
        )
    return tuple(drafts)


# ---- write (after approval) -------------------------------------------------------------


def first_key(answer: Any) -> str | None:
    """The first Jira issue key anywhere in a tool's JSON answer (shapes differ by tool)."""
    if isinstance(answer, str):
        return answer if ISSUE_KEY.fullmatch(answer) else None
    if isinstance(answer, Mapping):
        if isinstance(answer.get("key"), str) and ISSUE_KEY.fullmatch(answer["key"]):
            return str(answer["key"])
        answer = list(answer.values())
    if isinstance(answer, list):
        for item in answer:
            if found := first_key(item):
                return found
    return None


async def file_defect(writer: ToolCaller, draft: DefectDraft, project: str) -> FiledDefect:
    found = await writer.call(
        "jira_search",
        {"jql": f'project = {project} AND labels = "{draft.fingerprint}"', "limit": 1},
    )
    if key := first_key(loads(found)):
        return FiledDefect(fingerprint=draft.fingerprint, key=key, created=False)
    created = await writer.call(
        "jira_create_issue",
        {
            "project_key": project,
            "summary": draft.summary,
            "issue_type": "Bug",
            "description": draft.description,
            "additional_fields": json.dumps({"labels": ["agentic-qa", draft.fingerprint]}),
        },
    )
    key = first_key(loads(created))
    if key is None:
        raise JiraError(f"jira_create_issue returned no issue key: {created[:200]}")
    linked = None
    if draft.story_key:
        await writer.call(
            "jira_create_issue_link",
            {
                "link_type": LINK_TYPE,
                "inward_issue_key": key,
                "outward_issue_key": draft.story_key,
            },
        )
        linked = draft.story_key
    return FiledDefect(fingerprint=draft.fingerprint, key=key, created=True, linked_to=linked)
