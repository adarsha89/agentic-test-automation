"""Test Design Agent: RequirementSpec -> TestPlan. One structured call, one retry, no tools.

The model writes ScenarioDrafts. Code checks the plan against the requirement (known
criterion ids, every criterion covered, not over the limit), drops duplicates, puts the
scenarios in the order of their relative priority and assigns SC ids: SC-1 has relative
priority 1.

RAG (optional): a `Retriever` adds background about the application area of the requirement
to the human message (<knowledge> block). Off (NO_RETRIEVER) = the message is unchanged.
"""

import re
from typing import Any, cast

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agentic_qa.agents.messages import block
from agentic_qa.graph import Node, Update
from agentic_qa.knowledge import (
    NO_RETRIEVER,
    Retriever,
    knowledge_message,
    requirement_query,
    retrieve,
)
from agentic_qa.llm import usage_from
from agentic_qa.state import (
    ModelUsage,
    NodeEvent,
    RequirementSpec,
    Scenario,
    ScenarioDraft,
    TestDesignDraft,
    TestPlan,
    WorkflowState,
)

MAX_ERROR_CHARS = 500  # the retry message quotes the problem, capped


class TestDesignAgentError(RuntimeError):
    """No valid, complete test plan, even after one retry (D16 = A: the run stops)."""

    __test__ = False  # pytest: not a test class


def requirement_message(spec: RequirementSpec, knowledge: str = "") -> str:
    lines = [f"Title: {spec.title}", "Actors: " + "; ".join(spec.actors)]
    if spec.preconditions:
        lines.append("Preconditions: " + "; ".join(spec.preconditions))
    lines.append("Acceptance criteria:")
    lines += [f"- {c.id}: {c.text}" for c in spec.acceptance_criteria]
    if spec.out_of_scope:
        lines.append("Out of scope: " + "; ".join(spec.out_of_scope))
    if spec.not_covered:
        lines.append("Tested elsewhere, write no scenario, step or check for these:")
        lines += [f"- {c.text}" for c in spec.not_covered]
    open_questions = [q.text for q in spec.questions if not q.blocking]
    if open_questions:  # blocking ones never get here (the Step 3 router stops them)
        lines.append("Open questions (do not assume an answer): " + "; ".join(open_questions))
    message = f"Story id: {spec.story_id}\n\n" + block("requirement", "\n".join(lines))
    return f"{message}\n\n{knowledge}" if knowledge else message


def too_many(spec: RequirementSpec, draft: TestDesignDraft, limit: int) -> str | None:
    """The plan is over the limit, duplicates not counted. Never cut in code: that could
    silently leave a criterion without a test."""
    count = len(to_plan(spec, draft)[0].scenarios)
    if count <= limit:
        return None
    return (
        f"{count} scenarios, but at most {limit} are allowed: keep the most important ones, "
        "and let one scenario check several criteria where needed"
    )


def plan_problems(spec: RequirementSpec, draft: TestDesignDraft) -> list[str]:
    """What makes a schema-valid plan unacceptable. Empty list = accept."""
    known = [c.id for c in spec.acceptance_criteria]  # in requirement order
    used = {c for s in draft.scenarios for c in s.criterion_ids}
    problems: list[str] = []
    if unknown := sorted(used - set(known)):
        problems.append(f"unknown acceptance criterion ids: {', '.join(unknown)}")
    if missing := [c for c in known if c not in used]:
        problems.append(f"acceptance criteria with no scenario: {', '.join(missing)}")
    return problems


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text.casefold()).split())


def _keys(s: ScenarioDraft) -> tuple[tuple[str, ...], tuple[str, ...]]:
    # Two ways to be "the same test": same kind + same title, or same kind + same criteria
    # + same expected results (a reworded title over an identical check).
    by_title = (s.kind, _norm(s.title))
    by_check = (s.kind, *sorted(s.criterion_ids), "|", *sorted(_norm(e) for e in s.expected))
    return by_title, by_check


def to_plan(spec: RequirementSpec, draft: TestDesignDraft) -> tuple[TestPlan, int]:
    """Most important scenario first: relative priorities become 1, 2, 3 … without ties or
    gaps, and SC ids follow them. Models repeat or skip numbers; equal ones keep the order they
    were written in. Duplicates are dropped, the more important one stays. Returns the plan and
    how many were dropped."""
    seen: set[tuple[str, ...]] = set()
    scenarios: list[Scenario] = []
    for s in sorted(draft.scenarios, key=lambda s: s.relative_priority):  # stable
        keys = _keys(s)
        if any(k in seen for k in keys):
            continue
        seen.update(keys)
        rank = len(scenarios) + 1
        scenarios.append(
            Scenario.model_validate(
                {**s.model_dump(), "id": f"SC-{rank}", "relative_priority": rank}
            )
        )
    plan = TestPlan(story_id=spec.story_id, scenarios=tuple(scenarios))
    return plan, len(draft.scenarios) - len(scenarios)


def make_test_design_node(
    model: BaseChatModel,
    prompt: RenderedPrompt,
    *,
    retriever: Retriever = NO_RETRIEVER,
    top_k: int = 4,
    max_chunks: int = 6,
) -> Node:
    # Built once per run: the same SystemMessage for every requirement -> stable prefix.
    structured = model.with_structured_output(TestDesignDraft, include_raw=True)
    system = SystemMessage(prompt.text)
    limit = int(prompt.values["max_scenarios"])  # the number the model was told

    def test_design(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        spec = state.requirement
        if spec is None:  # the router guarantees one; fail loudly if wiring changes
            raise TestDesignAgentError("test_design ran without a requirement")
        chunks, found = retrieve(retriever, [requirement_query(spec)], k=top_k, limit=max_chunks)
        human = HumanMessage(requirement_message(spec, knowledge_message(chunks)))
        messages: list[BaseMessage] = [system, human]
        usage: list[ModelUsage] = []
        over: str | None = None
        for attempt in (1, 2):
            out = cast(dict[str, Any], structured.invoke(messages))
            raw = cast(AIMessage, out["raw"])
            usage.append(usage_from(raw, node="test_design", prompt_version=prompt.version_id))
            draft = out["parsed"]
            if isinstance(draft, TestDesignDraft):
                problems = plan_problems(spec, draft)
                over = too_many(spec, draft, limit)
                if over:
                    problems.append(over)
                if not problems:
                    plan, dropped = to_plan(spec, draft)
                    detail = (
                        f"attempt={attempt} scenarios={len(plan.scenarios)} dropped={dropped}"
                        f"{found}"
                    )
                    return {
                        "plan": plan,
                        "usage": usage,
                        "events": [NodeEvent(node="test_design", detail=detail)],
                    }
                error = "; ".join(problems)
            else:
                over = None
                error = str(out["parsing_error"])[:MAX_ERROR_CHARS]
            # Same rule as Step 3: append only a HumanMessage, never `raw` with tool_calls.
            retry = f"Your test plan is not valid: {error}\nAnswer again with the complete plan."
            messages.append(HumanMessage(retry))
        problem = f"no valid test plan for {spec.story_id} after 2 attempts"
        if over:
            problem += (
                f". The story did not fit the limit of {limit} test cases: raise the limit or "
                "split the story"
            )
        raise TestDesignAgentError(problem)

    return test_design
