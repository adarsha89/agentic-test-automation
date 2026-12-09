"""LangGraph wiring: 7 agent nodes (+ apply_heal), the Step 11 integration nodes, the human
gates (clarify, approve scripts / heal / defects / commit), routers, checkpointer."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from agentic_qa.config import Settings
from agentic_qa.state import (
    STATE_TYPES,
    ApprovalDecision,
    Clarification,
    ClarificationAnswer,
    NodeEvent,
    WorkflowState,
)

Update = dict[str, Any]  # a node returns ONLY the fields it changes
Workflow = CompiledStateGraph[WorkflowState, None, WorkflowState, WorkflowState]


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
    # Step 9: writes the approved patches (code). Default: keeps the state as it is (stubs).
    apply_heal: Node = field(default_factory=lambda: keep_pages)
    # Step 11 (code only, agents/integrations.py). Default: skip = the integration is off;
    # the routers then never reach its approval gate.
    seed_facts: Node | AsyncNode = field(default_factory=lambda: skip)
    draft_defects: Node = field(default_factory=lambda: skip)
    file_defects: Node | AsyncNode = field(default_factory=lambda: skip)
    draft_commit: Node = field(default_factory=lambda: skip)
    commit_tests: Node | AsyncNode = field(default_factory=lambda: skip)


def keep_pages(state: WorkflowState) -> Update:
    """apply_heal of the stubbed workflow: nothing on disk to change."""
    return {"events": [NodeEvent(node="apply_heal", detail="stub")]}


def skip(state: WorkflowState) -> Update:
    """An integration that is turned off: changes nothing."""
    return {}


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


def approve_scripts(state: WorkflowState) -> Update:
    # interrupt() FIRST: on resume LangGraph re-runs this node from the top, so any side
    # effect above this line would happen twice.
    decision = interrupt(
        {
            "kind": "approve_scripts",
            "run_id": state.run_id,
            "scripts": [s.path for s in state.scripts],
            # the human approves the page objects too: they are code that runs (D48)
            "pages": [p.path for p in state.pages],
        },
        response_schema=ApprovalDecision,  # resume value is validated; returns the model
    )
    return {
        "script_approval": decision,
        "events": [NodeEvent(node="approve_scripts", detail=f"approved={decision.approved}")],
    }


def approve_heal(state: WorkflowState) -> Update:
    decision = interrupt(
        {
            "kind": "approve_heal",
            "run_id": state.run_id,
            "patches": [p.model_dump() for p in state.patches],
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


def approve_commit(state: WorkflowState) -> Update:
    # Step 11b: branch, message and every file's sha256; commit_tests re-checks the bytes.
    draft = state.commit_draft
    decision = interrupt(
        {
            "kind": "approve_commit",
            "run_id": state.run_id,
            "commit": draft.model_dump() if draft else None,
        },
        response_schema=ApprovalDecision,
    )
    return {
        "commit_approval": decision,
        "events": [NodeEvent(node="approve_commit", detail=f"approved={decision.approved}")],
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


def after_script_approval(state: WorkflowState) -> Literal["execution", "rejected"]:
    approved = state.script_approval is not None and state.script_approval.approved
    return "execution" if approved else "rejected"


def after_execution(state: WorkflowState) -> Literal["failure_analysis", "evaluation"]:
    return "failure_analysis" if state.execution and state.execution.failed else "evaluation"


def make_after_failure_analysis(
    max_heal_rounds: int, heal_min_confidence: float = 0.7
) -> Callable[[WorkflowState], Literal["self_healing", "evaluation"]]:
    def route(state: WorkflowState) -> Literal["self_healing", "evaluation"]:
        if state.heal_rounds >= max_heal_rounds:
            return "evaluation"
        # D40: healable category, not blocked, grounded, confident enough (code decides)
        heal = any(d.may_heal(heal_min_confidence) for d in state.diagnoses)
        return "self_healing" if heal else "evaluation"

    return route


def after_self_healing(state: WorkflowState) -> Literal["approve_heal", "evaluation"]:
    return "approve_heal" if state.patches else "evaluation"


def after_heal_approval(state: WorkflowState) -> Literal["execution", "evaluation"]:
    approved = state.heal_approval is not None and state.heal_approval.approved
    return "execution" if approved else "evaluation"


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
    checkpointer: BaseCheckpointSaver[Any],
    max_heal_rounds: int,
    max_clarification_rounds: int,
    heal_min_confidence: float = 0.7,
) -> Workflow:
    b = StateGraph(WorkflowState)
    b.add_node("requirement", nodes.requirement)
    b.add_node("clarify_requirement", clarify_requirement)
    b.add_node("test_design", nodes.test_design)
    b.add_node("automation", nodes.automation)
    b.add_node("approve_scripts", approve_scripts)
    b.add_node("execution", nodes.execution)
    b.add_node("failure_analysis", nodes.failure_analysis)
    b.add_node("self_healing", nodes.self_healing)
    b.add_node("approve_heal", approve_heal)
    b.add_node("apply_heal", nodes.apply_heal)
    b.add_node("evaluation", nodes.evaluation)
    b.add_node("seed_facts", nodes.seed_facts)
    b.add_node("draft_defects", nodes.draft_defects)
    b.add_node("approve_defects", approve_defects)
    b.add_node("file_defects", nodes.file_defects)
    b.add_node("draft_commit", nodes.draft_commit)
    b.add_node("approve_commit", approve_commit)
    b.add_node("commit_tests", nodes.commit_tests)

    b.add_edge(START, "requirement")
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
    b.add_edge("test_design", "automation")
    b.add_edge("automation", "approve_scripts")
    # path map: the router returns a label, the map turns it into a node (or END).
    b.add_conditional_edges(
        "approve_scripts", after_script_approval, {"execution": "execution", "rejected": END}
    )
    b.add_conditional_edges(
        "execution",
        after_execution,
        {"failure_analysis": "seed_facts", "evaluation": "evaluation"},
    )
    b.add_edge("seed_facts", "failure_analysis")  # Step 11c: DB facts first (skip = off)
    b.add_conditional_edges(
        "failure_analysis", make_after_failure_analysis(max_heal_rounds, heal_min_confidence)
    )
    b.add_conditional_edges("self_healing", after_self_healing)
    # approved: code writes the healed page objects, then run N+1 of ALL tests
    b.add_conditional_edges(
        "approve_heal",
        after_heal_approval,
        {"execution": "apply_heal", "evaluation": "evaluation"},
    )
    b.add_edge("apply_heal", "execution")
    # Step 11: after the quality report, the outward writes, each behind its own approval
    b.add_edge("evaluation", "draft_defects")
    b.add_conditional_edges("draft_defects", after_draft_defects)
    b.add_conditional_edges("approve_defects", after_defect_approval)
    b.add_edge("file_defects", "draft_commit")
    b.add_conditional_edges(
        "draft_commit", after_draft_commit, {"approve_commit": "approve_commit", "done": END}
    )
    b.add_conditional_edges(
        "approve_commit", after_commit_approval, {"commit_tests": "commit_tests", "done": END}
    )
    b.add_edge("commit_tests", END)
    return b.compile(checkpointer=checkpointer)  # interrupts need a checkpointer


def run_config(run_id: str, settings: Settings) -> RunnableConfig:
    # thread_id = one workflow run; the checkpointer keys every saved step by it.
    return {
        "configurable": {"thread_id": run_id},
        "recursion_limit": settings.graph_recursion_limit,
    }
