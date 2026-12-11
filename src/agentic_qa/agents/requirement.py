"""Requirement Agent: user story -> RequirementSpec. One structured call, one retry, no tools."""

from collections.abc import Collection
from typing import Any, cast

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agentic_qa.agents.messages import block
from agentic_qa.graph import Node, Update
from agentic_qa.llm import usage_from
from agentic_qa.state import (
    AcceptanceCriterion,
    Clarification,
    ModelUsage,
    NodeEvent,
    RequirementDraft,
    RequirementSpec,
    WorkflowState,
)

MAX_ERROR_CHARS = 500  # the retry message quotes the validation error, capped


class RequirementAgentError(RuntimeError):
    """The model gave no valid RequirementDraft, even after one retry."""


def story_message(story_id: str, story: str, clarifications: tuple[Clarification, ...]) -> str:
    parts = [f"Story id: {story_id}", block("story", story)]
    if clarifications:
        qa = "\n".join(f"Q: {c.question}\nA: {c.answer}" for c in clarifications)
        parts.append(block("clarifications", qa))
    return "\n\n".join(parts)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(" ?.")


def reasked(draft: RequirementDraft, answered: Collection[str]) -> int:
    """Blocking questions a human already answered. They still block (an answer like "no
    idea" must not let the run guess); the count goes into the event trail and report, so a
    model that ignores <clarifications> is visible (qwen2.5:14b, 2026-12-09)."""
    done = {_norm(q) for q in answered}
    return sum(q.blocking and _norm(q.text) in done for q in draft.questions)


def to_spec(story_id: str, draft: RequirementDraft) -> RequirementSpec:
    """Code, not the model, assigns ids and removes duplicates (case/space-insensitive)."""
    seen: set[str] = set()
    criteria: list[AcceptanceCriterion] = []
    for text in (t.strip() for t in draft.acceptance_criteria):
        key = " ".join(text.casefold().split())
        if text and key not in seen:
            seen.add(key)
            criteria.append(AcceptanceCriterion(id=f"AC-{len(criteria) + 1}", text=text))
    return RequirementSpec(
        story_id=story_id,
        title=draft.title,
        actors=draft.actors,
        preconditions=draft.preconditions,
        acceptance_criteria=tuple(criteria),
        questions=draft.questions,
        out_of_scope=draft.out_of_scope,
    )


def make_requirement_node(
    model: BaseChatModel, prompt: RenderedPrompt, *, ollama: bool = False
) -> Node:
    """ollama=True: the model is Ollama, so the Ollama-only re-ask count (ollama-fixes 1.11)
    goes into the event trail. Never for a hosted model."""
    # Built once per run: the same SystemMessage for every story -> stable, cacheable prefix.
    structured = model.with_structured_output(RequirementDraft, include_raw=True)
    system = SystemMessage(prompt.text)

    def requirement(state: WorkflowState) -> Update:  # parameter MUST be named `state`
        messages: list[BaseMessage] = [
            system,  # static first
            HumanMessage(story_message(state.story_id, state.story, state.clarifications)),
        ]
        usage: list[ModelUsage] = []
        for attempt in (1, 2):
            # include_raw=True -> {"raw": AIMessage, "parsed": model | None,
            # "parsing_error": Exception | None}; a bad answer is returned, not raised.
            out = cast(dict[str, Any], structured.invoke(messages))
            raw = cast(AIMessage, out["raw"])
            usage.append(usage_from(raw, node="requirement", prompt_version=prompt.version_id))
            draft = out["parsed"]
            if isinstance(draft, RequirementDraft):
                again = reasked(draft, [c.question for c in state.clarifications]) if ollama else 0
                detail = f"attempt={attempt}" + (f" reasked={again}" if again else "")
                return {
                    "requirement": to_spec(state.story_id, draft),
                    "usage": usage,
                    "events": [NodeEvent(node="requirement", detail=detail)],
                }
            error = str(out["parsing_error"])[:MAX_ERROR_CHARS]
            # Append only a HumanMessage (not `raw`): if raw carried tool_calls, a provider
            # would expect a ToolMessage next and reject the conversation.
            retry = f"Your answer did not match the schema: {error}\nAnswer again."
            messages.append(HumanMessage(retry))
        raise RequirementAgentError(f"no valid requirement for {state.story_id} after 2 attempts")

    return requirement
