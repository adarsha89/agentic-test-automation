"""LangGraph wiring: 7 agent nodes (+ apply_heal), the optional repo analysis, the Step 11
integration nodes, the human gates (clarify, approve change plan / scripts / heal / repo
changes / defects / commit), routers, checkpointer.

Two entry points (build_graph(entry=...)):
- "story": the full workflow, from the story to the tests (START -> requirement).
- "execution": run tests that already exist (agentic-qa --execute <run-id>). The state
  starts with scripts + pages; START -> approve_scripts, so a human still approves the exact
  bytes before execution (D30), and everything after execution is the same workflow."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from agentic_qa.analysis.facts import error_summary
from agentic_qa.automation.tags import story_tag
from agentic_qa.engine.config import EngineConfig
from agentic_qa.integrations.git import (
    asks_about_failing_tests,
    failures_accepted,
    known_bug_failures,
)
from agentic_qa.integrations.jira import ISSUE_KEY, mismatch_drafts
from agentic_qa.state import (
    MAX_CHANGE_PLAN_CHANGES,
    MAX_FAILURE_CHANGES,
    MAX_SCRIPT_CHANGES,
    STATE_TYPES,
    ApprovalDecision,
    Clarification,
    ClarificationAnswer,
    NodeEvent,
    WorkflowState,
)

Update = dict[str, Any]  # a node returns ONLY the fields it changes
Workflow = CompiledStateGraph[WorkflowState, None, WorkflowState, WorkflowState]
Entry = Literal["story", "execution"]
ENTRY_NODE: dict[Entry, str] = {"story": "requirement", "execution": "approve_scripts"}


class Node(Protocol):
    # A Protocol, not Callable[[WorkflowState], Update]: LangGraph's own node type names
    # the parameter `state`, and mypy only matches a callable whose parameter has that name.
    def __call__(self, state: WorkflowState) -> Update: ...


class AsyncNode(Protocol):
    # Step 6 (D21): a node that awaits async tools (Playwright MCP). The graph must then run
    # with ainvoke; sync nodes in the same graph keep working (LangGraph runs them in a thread).
    def __call__(self, state: WorkflowState) -> Awaitable[Update]: ...


@dataclass(frozen=True, kw_only=True)
class AgentNodes:
    """The 7 agents. Steps 3–10 swap one stub at a time for the real agent."""

    requirement: Node
    test_design: Node
    automation: Node | AsyncNode
    execution: Node
    failure_analysis: Node
    self_healing: Node
    evaluation: Node
    # Exploration subgraph (agents/orchestrator_worker.py): one worker per planned scenario
    # drafts a test case in the real app, before the automation node writes the code. Default:
    # skip = off; the automation node then explores by itself.
    explore_scenarios: Node | AsyncNode = field(default_factory=lambda: skip)
    # Automation repo analysis (--automation-repo). Default: skip = off; the router then goes
    # on to automation, never reaching approve_change_plan.
    repo_analysis: Node | AsyncNode = field(default_factory=lambda: skip)
    # After a green run: the change plan's files in the repo's style (repo_write), and after
    # approval written to the clone's working tree (apply_repo_changes). Committed only by
    # --commit, after its own approval (D93).
    repo_write: Node | AsyncNode = field(default_factory=lambda: skip)
    apply_repo_changes: Node = field(default_factory=lambda: skip)
    # The written files' tests, run once in the repo's own style before any commit.
    check_repo_changes: Node = field(default_factory=lambda: skip)
    # Step 9: writes the approved patches (code). Default: keeps the state as it is (stubs).
    apply_heal: Node = field(default_factory=lambda: keep_pages)
    # Step 11 (code only, agents/integrations.py). Default: skip = the integration is off;
    # the routers then never reach its approval gate.
    seed_facts: Node | AsyncNode = field(default_factory=lambda: skip)
    draft_defects: Node = field(default_factory=lambda: skip)
    # bugs approved at "Review the tests" (2026-12-18). Default: filing is off, so they are
    # dropped and the tests are reviewed again
    file_mismatch_bugs: Node | AsyncNode = field(default_factory=lambda: drop_mismatch_bugs)
    file_defects: Node | AsyncNode = field(default_factory=lambda: skip)
    draft_commit: Node = field(default_factory=lambda: skip)
    commit_tests: Node | AsyncNode = field(default_factory=lambda: skip)
    # Server mode with a pull request: the repository changes are pushed and opened as a
    # draft pull request before their review (open_pull_request); the decision marks it ready
    # for review or closes it (settle_pull_request). Default: skip = no pull request yet.
    open_pull_request: Node | AsyncNode = field(default_factory=lambda: skip)
    settle_pull_request: Node | AsyncNode = field(default_factory=lambda: skip)


def keep_pages(state: WorkflowState) -> Update:
    """apply_heal of the stubbed workflow: nothing on disk to change."""
    return {"events": [NodeEvent(node="apply_heal", detail="stub")]}


def skip(state: WorkflowState) -> Update:
    """An integration that is turned off: changes nothing."""
    return {}


def drop_mismatch_bugs(state: WorkflowState) -> Update:
    """file_mismatch_bugs when this run files no bugs (the API refuses such a decision first)."""
    return {
        "mismatch_bugs": (),
        "events": [
            NodeEvent(node="file_mismatch_bugs", detail="error=filing bugs is off for this run")
        ],
    }


# ---- human gates (graph-owned: no agent can skip them) -----------------------------------


def clarify_requirement(state: WorkflowState) -> Update:
    if state.requirement is None:
        raise RuntimeError("clarify_requirement ran without a requirement")
    questions = [q.text for q in state.requirement.blocking_questions]
    answered: list[Clarification] = []
    for i, question in enumerate(questions, start=1):
        # One interrupt per question. On each resume the node restarts from the top and the
        # earlier interrupt() calls return their saved answers (matched by position).
        # All validation is in response_schema: a bad answer is rejected BEFORE it is saved.
        # Never raise after interrupt() returned: the saved bad value would be replayed on
        # every later resume and the run would be stuck.
        reply = interrupt(
            {
                "kind": "clarify_requirement",
                "run_id": state.run_id,
                "question": question,
                "index": i,
                "total": len(questions),
            },
            response_schema=ClarificationAnswer,
        )
        answered.append(
            Clarification(question=question, answer=reply.answer, reviewer=reply.reviewer)
        )
    return {
        "clarifications": state.clarifications + tuple(answered),
        "clarification_rounds": state.clarification_rounds + 1,
        "events": [NodeEvent(node="clarify_requirement", detail=f"answers={len(answered)}")],
    }


def approve_change_plan(state: WorkflowState) -> Update:
    # interrupt() FIRST (see approve_scripts): nothing above it may have side effects
    plan = state.change_plan
    changes_left = MAX_CHANGE_PLAN_CHANGES - len(state.change_plan_requests)
    decision = interrupt(
        {
            "kind": "approve_change_plan",
            "run_id": state.run_id,
            "repo": f"{plan.repo_url} @ {plan.repo_commit[:12]} ({plan.repo_kind})" if plan else "",
            "items": [i.model_dump() for i in plan.items] if plan else [],
            "conventions": plan.conventions if plan else "",
            # code, not the model: every test added or ported carries it (automation.tags)
            "story_tag": story_tag(plan.story_id) if plan else "",
            "not_covered": _not_covered(state),
            # what the files are for: the plan can't be judged without the test cases
            "scenarios": [
                s.model_dump(include={"id", "title", "steps", "expected"})
                for s in (state.plan.scenarios if state.plan else ())
            ],
            "changes_left": changes_left,
            "change_requests": list(state.change_plan_requests),
            "change_problem": state.change_plan_problem,
        },
        response_schema=ApprovalDecision,
    )
    if decision.change_requested:
        if changes_left > 0:
            requests = (*state.change_plan_requests, decision.comment.strip())
            return {
                "change_plan_approval": decision,
                "change_plan_requests": requests,
                "events": [
                    NodeEvent(
                        node="approve_change_plan", detail=f"changes_requested={len(requests)}"
                    )
                ],
            }
        # none left (the API refuses it first): a rejection, never a third correction
        decision = decision.model_copy(update={"change_requested": False})
    return {
        "change_plan_approval": decision,
        "events": [NodeEvent(node="approve_change_plan", detail=f"approved={decision.approved}")],
    }


def approve_scripts(state: WorkflowState) -> Update:
    # interrupt() FIRST: on resume LangGraph re-runs this node from the top, so any side
    # effect above this line would happen twice.
    suite = state.repo_suite
    payload: dict[str, Any] = {
        "kind": "approve_scripts",
        "run_id": state.run_id,
        "scripts": [s.path for s in state.scripts],
        # the human approves the page objects too: they are code that runs (D48)
        "pages": [p.path for p in state.pages],
        # a reviewer may send the tests back with a comment, MAX_SCRIPT_CHANGES times in all;
        # never when there is no test plan to write from (entry "execution")
        # (those sent after a failed run count apart: review_failures)
        "changes_left": MAX_SCRIPT_CHANGES - _script_changes(state) if _can_rewrite(state) else 0,
        "rerun": state.entry == "execution",  # the page says how to change a test instead
        "change_requests": list(state.script_change_requests),
        # the writer saw a page contradict the plan: the tests still check the plan's value
        "mismatches": [m.model_dump() for m in state.expectation_mismatches],
        # test cases whose steps skip a page: the test may look for something that is not there
        "step_problems": [
            {"scenario_id": c.scenario_id, "problems": list(c.step_problems)}
            for c in state.test_cases
            if c.step_problems
        ],
        # exploring ended early: what these tests leave out
        "not_reached": [
            {"scenario_id": c.scenario_id, "steps": list(c.not_reached)}
            for c in state.test_cases
            if c.not_reached
        ],
        # checks in the test cases that match nothing exploring captured
        "unproven_checks": [
            {"scenario_id": c.scenario_id, "steps": list(c.unproven_checks)}
            for c in state.test_cases
            if c.unproven_checks
        ],
        # what exploring did on the way and the test case doesn't: the test may miss it too
        "left_out": [
            {"scenario_id": c.scenario_id, "steps": list(c.left_out)}
            for c in state.test_cases
            if c.left_out
        ],
        # planned tests that could not be written: the others go on without them
        "dropped_tests": [d.model_dump() for d in state.dropped_tests],
        "not_covered": _not_covered(state),
        # the bugs filed for the mismatches from this screen, and Jira's answer when filing failed
        "filed_bugs": [
            {"scenario_ids": list(f.test_ids), "key": f.key, "created": f.created}
            for f in state.filed_defects
            if f.test_ids
        ],
        "bug_error": _bug_error(state),
        # a bug filed here is linked to this Jira story ("Relates"); None: not from Jira
        "story_key": _story_key(state),
    }
    if suite is not None:  # --repo-tests (D89): the team repo's code runs in a sandbox copy
        payload |= {
            "repo": f"{suite.repo_url} @ {suite.repo_commit[:12]} (project {suite.project})",
            "repo_tests": [f"{t.file} > {t.title}" for t in suite.tests],
            "repo_files": len(suite.manifest),
        }
    decision = interrupt(
        payload,
        response_schema=ApprovalDecision,  # resume value is validated; returns the model
    )
    if decision.file_bugs:  # file them, then this question again (after_script_approval)
        drafts = mismatch_drafts(
            decision.file_bugs,
            state.expectation_mismatches,
            state.filed_defects,
            story_id=state.story_key or state.story_id,
            run_id=state.run_id,
            reviewer=decision.reviewer,
        )
        return {
            "script_approval": None,
            "mismatch_bugs": drafts,
            "events": [NodeEvent(node="approve_scripts", detail=f"file_bugs={len(drafts)}")],
        }
    if decision.change_requested:
        if payload["changes_left"] > 0:
            requests = (*state.script_change_requests, decision.comment.strip())
            return {
                "script_approval": decision,
                "script_change_requests": requests,
                "events": [
                    NodeEvent(node="approve_scripts", detail=f"changes_requested={len(requests)}")
                ],
            }
        # none left (the API refuses it first): a rejection, never a third rewrite
        decision = decision.model_copy(update={"change_requested": False})
    return {
        "script_approval": decision,
        "events": [NodeEvent(node="approve_scripts", detail=f"approved={decision.approved}")],
    }


def _not_covered(state: WorkflowState) -> list[str]:
    """The story's criteria that "What to cover" left out."""
    return [c.text for c in state.requirement.not_covered] if state.requirement else []


def _story_key(state: WorkflowState) -> str | None:
    key = state.story_key or state.story_id
    return key if ISSUE_KEY.fullmatch(key) else None


def _bug_error(state: WorkflowState) -> str:
    """What went wrong the last time bugs were filed from "Review the tests" ("" if nothing)."""
    last = next((e for e in reversed(state.events) if e.node == "file_mismatch_bugs"), None)
    if last is None or " error=" not in f" {last.detail}":
        return ""
    return f" {last.detail}".split(" error=", 1)[1]


def _can_rewrite(state: WorkflowState) -> bool:
    """Only a run that writes tests can write them again. One that starts at execution has the
    earlier run's plan, but no Automation Agent: its stub replaced the test with a placeholder
    (2026-12-24)."""
    return state.entry == "story" and state.plan is not None


def _script_changes(state: WorkflowState) -> int:
    """How many change requests "Review the tests" sent (the rest came after a failed run)."""
    return len(state.script_change_requests) - len(state.failure_change_requests)


MAX_FAILURE_TEXT = 3_000  # the failures written into one change request, all together


def failure_request(state: WorkflowState, comment: str) -> str:
    """A change request from "Review the failed run", for the writer and the next review:
    which tests failed and why (the error, the analysis), then what the reviewer asks."""
    run = state.execution
    failed = run.failed if run else ()
    diagnosed = {d.test_id: d for d in state.diagnoses}
    lines = []
    for o in failed:
        line = f"- {o.test_id}: {error_summary(o.error) or o.status}"
        if d := diagnosed.get(o.test_id):
            line += f" (analysis: {d.category}: {d.root_cause})"
        lines.append(line)
    listed = "\n".join(lines)
    if len(listed) > MAX_FAILURE_TEXT:
        listed = listed[:MAX_FAILURE_TEXT] + " … (cut)"
    total = len(run.outcomes) if run else 0
    return (
        f"After run {run.run_number if run else '?'} failed ({len(failed)} of {total} tests):\n"
        f"{listed}\nThe reviewer asks: {comment.strip()}"
    )


def healable_tests(
    state: WorkflowState, max_heal_rounds: int, heal_min_confidence: float = 0.7
) -> list[str]:
    """The failed tests a repair may be tried for; none once the rounds are used."""
    if state.heal_rounds >= max_heal_rounds:
        return []
    # D40: healable category, not blocked, grounded, confident enough (code decides)
    return [d.test_id for d in state.diagnoses if d.may_heal(heal_min_confidence)]


def make_review_failures(max_heal_rounds: int, heal_min_confidence: float = 0.7) -> Node:
    def node(state: WorkflowState) -> Update:
        healable = healable_tests(state, max_heal_rounds, heal_min_confidence)
        return review_failures(state, healable)

    return node


def review_failures(state: WorkflowState, healable: Sequence[str]) -> Update:
    """D117: asked after every failure analysis, before any repair. The reviewer
    - approves the tests although they fail: they go on to the repository steps, or
    - lets the healer look for a repair (`healable`: only when it may), or
    - sends the tests back to be rewritten as the comment says, at most MAX_FAILURE_CHANGES
      times, or
    - neither (terminal and policies only): report and bugs follow, the tests stay out.
    Not asked: a green run, or one that fails only because of bugs approved before it."""
    run = state.execution
    left = MAX_FAILURE_CHANGES - len(state.failure_change_requests) if _can_rewrite(state) else 0
    if run is None or not run.failed:
        return {"failure_review": None}  # not asked: an earlier answer never applies again
    if known := known_bug_failures(state):  # only bugs filed at "Review the tests" fail
        listed = ",".join(f"{i}={k}" for i, k in sorted(known.items()))
        return {
            "failure_review": None,
            "events": [NodeEvent(node="review_failures", detail=f"known_bugs={listed}")],
        }
    diagnosed = {d.test_id: d for d in state.diagnoses}
    payload: dict[str, Any] = {
        "kind": "review_failures",
        "run_id": state.run_id,
        "run_number": run.run_number,
        "passed": len(run.outcomes) - len(run.failed),
        "total": len(run.outcomes),
        "failures": [
            {
                "test_id": o.test_id,
                "title": o.title,
                "status": o.status,
                "error": error_summary(o.error),
                "diagnosis": d.category if (d := diagnosed.get(o.test_id)) else "",
                "root_cause": d.root_cause if d else "",
                "suggested_fix": d.suggested_fix if d else "",
            }
            for o in run.failed
        ],
        "healable": list(healable),
        # why the last repair found nothing for a test
        "heal_failures": [f.model_dump() for f in state.heal_failures],
        "repair_tried": state.heal_rounds > 0,
        "changes_left": max(left, 0),
        "change_requests": list(state.failure_change_requests),
        # False: no repository plan, so the approval is only recorded
        "to_repository": state.change_plan is not None,
    }
    decision = interrupt(payload, response_schema=ApprovalDecision)
    if decision.try_healing and healable:
        return {
            "failure_review": decision,
            "events": [NodeEvent(node="review_failures", detail="try_healing")],
        }
    if decision.change_requested and left > 0:
        request = failure_request(state, decision.comment)
        return {
            "failure_review": decision,
            "script_change_requests": (*state.script_change_requests, request),
            "failure_change_requests": (*state.failure_change_requests, request),
            # the next run is of new tests: no diagnosis, repair or round carries over
            "diagnoses": (),
            "patches": (),
            "assertion_patches": (),
            "heal_failures": (),
            "heal_approval": None,
            "heal_rounds": 0,
            "events": [
                NodeEvent(
                    node="review_failures",
                    detail=f"changes_requested={len(state.failure_change_requests) + 1}",
                )
            ],
        }
    if not decision.approved:  # also an answer that was not offered (a stale page)
        return {
            "failure_review": ApprovalDecision(approved=False, reviewer=decision.reviewer),
            "events": [NodeEvent(node="review_failures", detail="continue")],
        }
    failed = ",".join(o.test_id for o in run.failed)
    return {
        "failure_review": decision,
        "events": [NodeEvent(node="review_failures", detail=f"approved_failing={failed}")],
    }


def approve_heal(state: WorkflowState) -> Update:
    decision = interrupt(
        {
            "kind": "approve_heal",
            "run_id": state.run_id,
            "patches": [p.model_dump() for p in state.patches],
            "assertion_patches": [
                p.model_dump(exclude={"old_code", "new_code"}) for p in state.assertion_patches
            ],
        },
        response_schema=ApprovalDecision,
    )
    return {
        "heal_approval": decision,
        "events": [NodeEvent(node="approve_heal", detail=f"approved={decision.approved}")],
    }


def approve_defects(state: WorkflowState) -> Update:
    # Step 11a: the human sees every draft in full; file_defects sends exactly these.
    decision = interrupt(
        {
            "kind": "approve_defects",
            "run_id": state.run_id,
            "defects": [d.model_dump() for d in state.defect_drafts],
        },
        response_schema=ApprovalDecision,
    )
    return {
        "defect_approval": decision,
        "events": [NodeEvent(node="approve_defects", detail=f"approved={decision.approved}")],
    }


def approve_failing_tests(state: WorkflowState) -> Update:
    """D116: every failure has its bug now. Approved: the tests are right and the app is not,
    so they go on to the repository steps although they fail. Rejected: they stay out."""
    run, keys = state.execution, known_bug_failures(state)
    causes = {d.test_id: d.root_cause for d in state.diagnoses}
    outcomes = run.outcomes if run else ()
    failed = run.failed if run else ()
    decision = interrupt(
        {
            "kind": "approve_failing_tests",
            "run_id": state.run_id,
            "run_number": run.run_number if run else 0,
            "passed": len(outcomes) - len(failed),
            "total": len(outcomes),
            "failing_tests": [
                {
                    "test_id": o.test_id,
                    "title": o.title,
                    "error": error_summary(o.error),
                    "root_cause": causes.get(o.test_id, ""),
                    "bug": keys.get(o.test_id, ""),
                }
                for o in failed
            ],
            # False: no repository plan, so the approval is only recorded
            "to_repository": state.change_plan is not None,
        },
        response_schema=ApprovalDecision,
    )
    return {
        "failing_tests_approval": decision,
        "events": [NodeEvent(node="approve_failing_tests", detail=f"approved={decision.approved}")],
    }


def approve_repo_changes(state: WorkflowState) -> Update:
    # interrupt() FIRST: the diff and every file's sha256; apply_repo_changes re-checks them
    changes, pr = state.repo_changes, state.pull_request
    payload: dict[str, Any] = {
        "kind": "approve_repo_changes",
        "run_id": state.run_id,
        "branch": changes.branch if changes else "",
        "files": [
            {"path": f.path, "action": f.action, "added": f.added, "removed": f.removed}
            for f in (changes.files if changes else ())
        ],
        "notes": changes.notes if changes else "",
        "diff": changes.diff if changes else "",
        # tests that fail only because of filed bugs: scenario -> key
        "known_bugs": known_bug_failures(state),
        # D117: tests approved at "Review the failed run" although they fail
        "failing_tests": [o.test_id for o in state.execution.failed]
        if state.execution and failures_accepted(state)
        else [],
    }
    if pr is not None and changes is not None and pr.branch == changes.branch:
        # the reviewer reads the same changes on GitHub; the decision settles this PR
        payload["pull_request"] = {"url": pr.url, "title": pr.title, "draft": pr.draft}
    decision = interrupt(payload, response_schema=ApprovalDecision)
    return {
        "repo_changes_approval": decision,
        "events": [NodeEvent(node="approve_repo_changes", detail=f"approved={decision.approved}")],
    }


def approve_commit(state: WorkflowState) -> Update:
    # Step 11b: branch, message and every file's sha256; commit_tests re-checks the bytes.
    # Server mode: the same gate, one question for the push and the pull request.
    draft, check = state.commit_draft, state.repo_check
    kind = "approve_pull_request" if draft and draft.pull_request else "approve_commit"
    payload: dict[str, Any] = {
        "kind": kind,
        "run_id": state.run_id,
        "commit": draft.model_dump(exclude_none=True) if draft else None,
    }
    if check is not None:
        passed = sum(o.status == "passed" for o in check.outcomes)
        payload["repo_check"] = (
            f"{passed}/{len(check.outcomes)} passed" if check.ran else f"not run: {check.detail}"
        )
    decision = interrupt(payload, response_schema=ApprovalDecision)
    return {
        "commit_approval": decision,
        "events": [NodeEvent(node=kind, detail=f"approved={decision.approved}")],
    }


# ---- routers: pure functions of the state (unit-test them directly) ---------------------

AfterRequirement = Literal["test_design", "clarify_requirement", "needs_clarification"]


def make_after_requirement(max_rounds: int) -> Callable[[WorkflowState], AfterRequirement]:
    def route(state: WorkflowState) -> AfterRequirement:
        if state.requirement is None or not state.requirement.blocking_questions:
            return "test_design"
        if state.clarification_rounds < max_rounds:
            return "clarify_requirement"
        return "needs_clarification"  # don't guess: stop the run

    return route


def after_repo_analysis(state: WorkflowState) -> Literal["approve_change_plan", "automation"]:
    return "approve_change_plan" if state.change_plan is not None else "automation"


def after_change_plan_approval(
    state: WorkflowState,
) -> Literal["automation", "repo_analysis", "rejected"]:
    decision = state.change_plan_approval
    if decision is not None and decision.change_requested:
        return "repo_analysis"  # corrected as the comment asks, then reviewed again
    return "automation" if decision is not None and decision.approved else "rejected"


def after_script_approval(
    state: WorkflowState,
) -> Literal["file_mismatch_bugs", "approve_scripts", "execution", "automation", "rejected"]:
    if state.mismatch_bugs:
        return "file_mismatch_bugs"  # then "Review the tests" again, with the keys
    last = next((e for e in reversed(state.events) if e.node == "approve_scripts"), None)
    if last is not None and last.detail.startswith("file_bugs="):
        return "approve_scripts"  # bugs were asked for, none was left to file: ask again
    decision = state.script_approval
    if decision is not None and decision.change_requested:
        return "automation"  # rewritten as the comment asks, then reviewed again
    return "execution" if decision is not None and decision.approved else "rejected"


def after_failure_review(
    state: WorkflowState,
) -> Literal["automation", "self_healing", "evaluation"]:
    decision = state.failure_review  # None when review_failures did not ask
    if decision is not None and decision.change_requested:
        return "automation"  # rewritten, reviewed, run again
    if decision is not None and decision.try_healing:
        return "self_healing"
    return "evaluation"


def after_execution(state: WorkflowState) -> Literal["failure_analysis", "evaluation"]:
    return "failure_analysis" if state.execution and state.execution.failed else "evaluation"


def after_self_healing(state: WorkflowState) -> Literal["approve_heal", "review_failures"]:
    # no repair found: the reviewer decides again
    return "approve_heal" if state.patches or state.assertion_patches else "review_failures"


def after_heal_approval(state: WorkflowState) -> Literal["execution", "review_failures"]:
    approved = state.heal_approval is not None and state.heal_approval.approved
    return "execution" if approved else "review_failures"


def _bugs_or_commit(state: WorkflowState) -> Literal["draft_defects", "draft_commit"]:
    """After the repository steps: the bugs, unless they came first (approve_failing_tests)."""
    return "draft_defects" if state.failing_tests_approval is None else "draft_commit"


def after_repo_write(
    state: WorkflowState,
) -> Literal["open_pull_request", "draft_defects", "draft_commit"]:
    return "open_pull_request" if state.repo_changes is not None else _bugs_or_commit(state)


def after_repo_changes_approval(
    state: WorkflowState,
) -> Literal["apply_repo_changes", "draft_defects", "draft_commit"]:
    approved = state.repo_changes_approval is not None and state.repo_changes_approval.approved
    return "apply_repo_changes" if approved else _bugs_or_commit(state)  # rejected: not written


def after_file_defects(
    state: WorkflowState,
) -> Literal["approve_failing_tests", "draft_commit"]:
    # a failure without a bug (another cause, or Jira failed): nothing to approve
    return "approve_failing_tests" if asks_about_failing_tests(state) else "draft_commit"


def after_failing_tests_approval(state: WorkflowState) -> Literal["repo_write", "draft_commit"]:
    decision = state.failing_tests_approval
    return "repo_write" if decision is not None and decision.approved else "draft_commit"


def after_draft_defects(state: WorkflowState) -> Literal["approve_defects", "draft_commit"]:
    return "approve_defects" if state.defect_drafts else "draft_commit"


def after_defect_approval(state: WorkflowState) -> Literal["file_defects", "draft_commit"]:
    approved = state.defect_approval is not None and state.defect_approval.approved
    return "file_defects" if approved else "draft_commit"  # rejected: nothing is started


def after_draft_commit(state: WorkflowState) -> Literal["approve_commit", "done"]:
    return "approve_commit" if state.commit_draft is not None else "done"


def after_commit_approval(state: WorkflowState) -> Literal["commit_tests", "done"]:
    approved = state.commit_approval is not None and state.commit_approval.approved
    return "commit_tests" if approved else "done"


# ---- wiring -----------------------------------------------------------------------------


def make_checkpointer() -> InMemorySaver:
    # Only these classes may be rebuilt from a checkpoint (D10 → SqliteSaver takes serde too).
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))


def build_graph(
    nodes: AgentNodes,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    max_heal_rounds: int,
    max_clarification_rounds: int,
    heal_min_confidence: float = 0.7,
    entry: Entry = "story",
) -> Workflow:
    b = StateGraph(WorkflowState)
    b.add_node("requirement", nodes.requirement)
    b.add_node("clarify_requirement", clarify_requirement)
    b.add_node("test_design", nodes.test_design)
    b.add_node("repo_analysis", nodes.repo_analysis)
    b.add_node("approve_change_plan", approve_change_plan)
    b.add_node("explore_scenarios", nodes.explore_scenarios)
    b.add_node("automation", nodes.automation)
    b.add_node("approve_scripts", approve_scripts)
    b.add_node("file_mismatch_bugs", nodes.file_mismatch_bugs)
    b.add_node("execution", nodes.execution)
    b.add_node("failure_analysis", nodes.failure_analysis)
    b.add_node("self_healing", nodes.self_healing)
    b.add_node("approve_heal", approve_heal)
    b.add_node("review_failures", make_review_failures(max_heal_rounds, heal_min_confidence))
    b.add_node("apply_heal", nodes.apply_heal)
    b.add_node("evaluation", nodes.evaluation)
    b.add_node("seed_facts", nodes.seed_facts)
    b.add_node("repo_write", nodes.repo_write)
    b.add_node("open_pull_request", nodes.open_pull_request)
    b.add_node("approve_repo_changes", approve_repo_changes)
    b.add_node("settle_pull_request", nodes.settle_pull_request)
    b.add_node("apply_repo_changes", nodes.apply_repo_changes)
    b.add_node("check_repo_changes", nodes.check_repo_changes)
    b.add_node("draft_defects", nodes.draft_defects)
    b.add_node("approve_defects", approve_defects)
    b.add_node("file_defects", nodes.file_defects)
    b.add_node("approve_failing_tests", approve_failing_tests)
    b.add_node("draft_commit", nodes.draft_commit)
    b.add_node("approve_commit", approve_commit)
    b.add_node("commit_tests", nodes.commit_tests)

    # "execution": requirement..automation stay in the graph but are never reached
    b.add_edge(START, ENTRY_NODE[entry])
    b.add_conditional_edges(
        "requirement",
        make_after_requirement(max_clarification_rounds),
        {
            "test_design": "test_design",
            "clarify_requirement": "clarify_requirement",
            "needs_clarification": END,
        },
    )
    b.add_edge("clarify_requirement", "requirement")
    b.add_edge("test_design", "repo_analysis")
    # explore once, before the first write: tests sent back for changes go to automation itself
    b.add_conditional_edges(
        "repo_analysis",
        after_repo_analysis,
        {"approve_change_plan": "approve_change_plan", "automation": "explore_scenarios"},
    )
    b.add_conditional_edges(
        "approve_change_plan",
        after_change_plan_approval,
        {
            "automation": "explore_scenarios",
            "repo_analysis": "repo_analysis",
            "rejected": END,
        },
    )
    b.add_edge("explore_scenarios", "automation")
    b.add_edge("automation", "approve_scripts")
    # path map: the router returns a label, the map turns it into a node (or END).
    b.add_conditional_edges(
        "approve_scripts",
        after_script_approval,
        {
            "file_mismatch_bugs": "file_mismatch_bugs",
            "approve_scripts": "approve_scripts",
            "execution": "execution",
            "automation": "automation",
            "rejected": END,
        },
    )
    b.add_edge("file_mismatch_bugs", "approve_scripts")
    b.add_conditional_edges(
        "execution",
        after_execution,
        {"failure_analysis": "seed_facts", "evaluation": "evaluation"},
    )
    b.add_edge("seed_facts", "failure_analysis")  # Step 11c: DB facts first (skip = off)
    # D117: a person decides about every red run: approve it, repair it, or change the tests
    b.add_edge("failure_analysis", "review_failures")
    b.add_conditional_edges(
        "self_healing",
        after_self_healing,
        {"approve_heal": "approve_heal", "review_failures": "review_failures"},
    )
    # approved: code writes the healed page objects, then run N+1 of ALL tests
    b.add_conditional_edges(
        "approve_heal",
        after_heal_approval,
        {"execution": "apply_heal", "review_failures": "review_failures"},
    )
    b.add_conditional_edges(
        "review_failures",
        after_failure_review,
        {"automation": "automation", "self_healing": "self_healing", "evaluation": "evaluation"},
    )
    b.add_edge("apply_heal", "execution")
    # Step 11: after the quality report, the outward writes, each behind its own approval
    b.add_edge("evaluation", "repo_write")  # skip (off) → the router goes to draft_defects
    b.add_conditional_edges("repo_write", after_repo_write)
    b.add_edge("open_pull_request", "approve_repo_changes")
    b.add_edge("approve_repo_changes", "settle_pull_request")  # ready, or closed
    b.add_conditional_edges("settle_pull_request", after_repo_changes_approval)
    b.add_edge("apply_repo_changes", "check_repo_changes")
    b.add_conditional_edges("check_repo_changes", _bugs_or_commit)
    b.add_conditional_edges("draft_defects", after_draft_defects)
    b.add_conditional_edges("approve_defects", after_defect_approval)
    # every failure has its bug: the tests may be approved, and only then does repo_write run
    b.add_conditional_edges("file_defects", after_file_defects)
    b.add_conditional_edges("approve_failing_tests", after_failing_tests_approval)
    b.add_conditional_edges(
        "draft_commit", after_draft_commit, {"approve_commit": "approve_commit", "done": END}
    )
    b.add_conditional_edges(
        "approve_commit", after_commit_approval, {"commit_tests": "commit_tests", "done": END}
    )
    b.add_edge("commit_tests", END)
    return b.compile(checkpointer=checkpointer)  # interrupts need a checkpointer


def run_config(run_id: str, settings: EngineConfig) -> RunnableConfig:
    # thread_id = one workflow run; the checkpointer keys every saved step by it.
    return {
        "configurable": {"thread_id": run_id},
        "recursion_limit": settings.graph_recursion_limit,
    }
