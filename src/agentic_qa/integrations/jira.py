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
    ExpectationMismatch,
    FailureDiagnosis,
    FiledDefect,
    MismatchBug,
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
    mismatches: Sequence[ExpectationMismatch] = (),
) -> tuple[DefectDraft, ...]:
    """One draft per product_bug diagnosis; failures whose scenarios showed the same
    mismatch (the same value on the page) are one bug (same_cause)."""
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
    return same_cause(drafts, mismatches, scenarios={k: v.title for k, v in scenarios.items()})


def cause_of(observed: str) -> str:
    """Two mismatches with this same text are one cause (the page showed one wrong value)."""
    return " ".join(observed.lower().split()).rstrip(" .")


def same_cause(
    drafts: Sequence[DefectDraft],
    mismatches: Sequence[ExpectationMismatch],
    *,
    scenarios: Mapping[str, str],
) -> tuple[DefectDraft, ...]:
    """Merge the drafts whose scenarios showed the same mismatch into the first of them: one
    bug, however many tests fail because of it."""
    cause = {m.scenario_id: cause_of(m.observed) for m in mismatches}
    groups: dict[str, list[DefectDraft]] = {}
    for d in drafts:
        groups.setdefault(cause.get(d.test_id, f"\0{d.test_id}"), []).append(d)
    out: list[DefectDraft] = []
    for group in groups.values():
        first = group[0]
        if len(group) == 1:
            out.append(first)
            continue
        ids = tuple(d.test_id for d in group)
        also = "\n".join(f"- {i}: {scenarios.get(i, i)}" for i in ids[1:])
        note = f"\n\nThe same cause also fails:\n{also}"
        summary = first.summary.replace(f" {first.test_id}:", f" {', '.join(ids)}:", 1)
        out.append(
            first.model_copy(
                update={
                    "scenario_ids": ids,
                    "summary": summary[:120],
                    "description": (first.description[: 4000 - len(note)] + note)[:4000],
                }
            )
        )
    return tuple(out)


def mismatch_drafts(
    bugs: Sequence[MismatchBug],
    mismatches: Sequence[ExpectationMismatch],
    filed: Sequence[FiledDefect],
    *,
    story_id: str,
    run_id: str,
    reviewer: str,
) -> tuple[DefectDraft, ...]:
    """The bugs a reviewer approved at "Review the tests", as the reviewer wrote them, each
    for the scenarios of one cause. Only scenarios the writer reported and that have no bug
    yet; code adds the story, where it came from, and what each scenario expects."""
    seen = {m.scenario_id: m for m in mismatches}
    done = {i for f in filed for i in f.test_ids}
    story_key = story_id if ISSUE_KEY.fullmatch(story_id) else None
    drafts: list[DefectDraft] = []
    for bug in bugs:
        ids = tuple(i for i in bug.scenario_ids if i in seen and i not in done)
        if not ids:
            continue
        # no scenario ids in the bug's text: what the story expects, once each
        expects = "\n".join(f"- {e}" for e in dict.fromkeys(seen[i].expected for i in ids))
        origin = (
            f'\n\n---\nStory: {story_id}\nFiled from "Review the tests" by {reviewer}'
            f" (agentic-qa run {run_id}).\nThe story expects:\n{expects}\n"
            f"The app shows: {seen[ids[0]].observed}"
        )[:1500]
        drafts.append(
            DefectDraft(
                test_id=ids[0],
                story_key=story_key,
                summary=bug.summary.strip()[:120],
                description=(bug.description.strip()[: 4000 - len(origin)] + origin)[:4000],
                fingerprint=fingerprint(story_id, ",".join(ids), "expectation-mismatch", "pb"),
                scenario_ids=ids,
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
