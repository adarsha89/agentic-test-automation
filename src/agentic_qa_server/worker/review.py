"""What a person sees at each gate, built from the saved state: the full content, not names.

The approval is bound to the SHA-256 of exactly this. The worker builds it again before it
applies an answer; if one byte differs, the answer is not used."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from agentic_qa.reporting.outcome import ended_status
from agentic_qa.state import WorkflowState


def review(question: Mapping[str, Any], state: WorkflowState) -> dict[str, Any]:
    out: dict[str, Any] = {k: v for k, v in question.items() if k != "run_id"}
    kind = question["kind"]
    if kind == "clarify_requirement":
        out["story"] = state.story
    elif kind == "approve_scripts":
        titles = {s.id: s for s in state.plan.scenarios} if state.plan else {}
        out["files"] = [
            {
                "path": s.path,
                "code": s.code,
                "scenarios": [
                    titles[i].model_dump(mode="json") if i in titles else {"id": i}
                    for i in s.scenario_ids
                ],
            }
            for s in state.scripts
        ] + [{"path": p.path, "code": p.code, "scenarios": []} for p in state.pages]
        if state.repo_suite is not None:  # the customer's own files: which bytes will run
            out["manifest"] = dict(state.repo_suite.manifest)
    elif kind == "approve_pull_request" and state.repo_changes is not None:
        out["diff"] = state.repo_changes.diff
    return out


def content_hash(content: Mapping[str, Any]) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def question_id(interrupt_id: str, digest: str) -> str:
    """Two questions asked by one step share LangGraph's id: the content tells them apart."""
    return f"{interrupt_id[:40]}-{digest[:16]}"


def results(state: WorkflowState) -> dict[str, Any]:
    """The run page: plan, tests, diagnoses, heals, what was filed and opened."""
    run = state.execution
    outcomes = [o.model_dump(mode="json") for o in run.outcomes] if run else []
    passed = sum(o["status"] == "passed" for o in outcomes)
    return {
        "summary": f"{passed} of {len(outcomes)} passed" if outcomes else "",
        "sources": [s.model_dump(mode="json") for s in state.sources],
        "scenarios": [s.model_dump(mode="json") for s in state.plan.scenarios]
        if state.plan
        else [],
        "tests": [
            {"path": s.path, "scenarios": list(s.scenario_ids), "code": s.code}
            for s in state.scripts
        ],
        "outcomes": outcomes,
        "run_number": run.run_number if run else 0,
        "diagnoses": [d.model_dump(mode="json") for d in state.diagnoses],
        "heals": [
            {"test_id": p.test_id, "old": p.old_locator, "new": p.new_locator}
            for p in state.patches
        ],
        "heal_approved": bool(state.heal_approval and state.heal_approval.approved),
        "repo_check": state.repo_check.model_dump(mode="json") if state.repo_check else None,
        "defects": [d.model_dump(mode="json") for d in state.filed_defects],
        "pull_request": state.commit.url if state.commit else "",
        "questions": [q.text for q in state.requirement.blocking_questions]
        if state.requirement
        else [],
    }


def final_status(state: WorkflowState) -> str:
    """Same cases as the terminal's exit codes."""
    return ended_status(state)
