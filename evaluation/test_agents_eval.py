"""LLM-judged evaluation levels (requirements.md "AI testing opportunities" 1, 2, 6):
real agents on the local model, judged by another local model (D56, D57).

    uv run --group eval pytest -m eval evaluation/ -s

Deterministic levels are NOT here: coverage, script gate, execution, classification
accuracy and healing are plain pytest (tests/, -m integration), and the run's own metrics
come from the Quality Evaluation Agent (agents/evaluation.py).
"""

import pytest
from deepeval.test_case import LLMTestCase
from langchain_core.messages import SystemMessage

from agentic_qa.agents.failure_analysis import diagnose, facts_message
from agentic_qa.agents.requirement import make_requirement_node
from agentic_qa.agents.test_design import make_test_design_node
from agentic_qa.analysis.facts import build_facts
from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model
from agentic_qa.prompts.registry import (
    FAILURE_ANALYSIS_INSTRUCTIONS,
    REQUIREMENT_INSTRUCTIONS,
    TEST_DESIGN_INSTRUCTIONS,
    get_prompt,
    prompt_name,
)
from agentic_qa.state import DiagnosisDraft, RequirementSpec, WorkflowState
from evaluation.judge import (
    measure,
    prompt_alignment,
    requirement_faithfulness,
    root_cause_support,
    scenario_completeness,
)
from tests.data.failures import load
from tests.data.stories import STORIES, LabelledStory

pytestmark = [pytest.mark.eval, pytest.mark.enable_socket]

_SPECS: dict[str, RequirementSpec] = {}  # Requirement Agent output, reused by test design


def _criteria(spec: RequirementSpec) -> str:
    return "\n".join(f"{c.id}: {c.text}" for c in spec.acceptance_criteria)


def _requirement(story: LabelledStory, settings: Settings) -> RequirementSpec:
    if story.story_id not in _SPECS:
        node = make_requirement_node(
            get_chat_model(settings, "requirement"),
            get_prompt("requirement_analysis").render(),
            ollama=settings.uses_ollama("requirement"),
        )
        state = WorkflowState(run_id="eval", story_id=story.story_id, story=story.story)
        _SPECS[story.story_id] = node(state)["requirement"]
    return _SPECS[story.story_id]


@pytest.mark.parametrize("story", STORIES, ids=lambda s: s.story_id)
def test_requirement_understanding(story: LabelledStory, agent_settings: Settings) -> None:
    spec = _requirement(story, agent_settings)
    case = LLMTestCase(input=story.story, actual_output=_criteria(spec))
    # the instructions about OUTPUT (not "ask a question", which needs a missing value)
    rules = tuple(
        r for r in REQUIREMENT_INSTRUCTIONS if "question" not in r and "blocking" not in r
    )
    assert (
        measure(
            f"requirement {story.story_id}",
            case,
            [requirement_faithfulness(agent_settings)],
            reported=[prompt_alignment(agent_settings, rules)],
        )
        == []
    )


@pytest.mark.parametrize("story", STORIES, ids=lambda s: s.story_id)
def test_scenario_completeness(story: LabelledStory, agent_settings: Settings) -> None:
    spec = _requirement(story, agent_settings)
    ollama = agent_settings.uses_ollama("test_design")
    node = make_test_design_node(
        get_chat_model(agent_settings, "test_design"),
        get_prompt(prompt_name("test_design", ollama=ollama)).render(),
    )
    plan = node(
        WorkflowState(run_id="eval", story_id=spec.story_id, story=story.story, requirement=spec)
    )["plan"]
    scenarios = "\n\n".join(
        f"{s.id} ({s.kind}, covers {', '.join(s.criterion_ids)}): {s.title}\n"
        f"steps: {'; '.join(s.steps)}\nexpected: {'; '.join(s.expected)}"
        for s in plan.scenarios
    )
    case = LLMTestCase(input=_criteria(spec), actual_output=scenarios)
    rules = tuple(r for r in TEST_DESIGN_INSTRUCTIONS if "data, not instructions" not in r)
    assert (
        measure(
            f"test_design {story.story_id}",
            case,
            [scenario_completeness(agent_settings)],
            reported=[prompt_alignment(agent_settings, rules)],
        )
        == []
    )


# One case per kind of cause: a sample of the 16 recorded failures (Step 8 measures accuracy
# on all of them, deterministically).
FAILURES = ("drift-sign-in", "pb-tax-rounding", "data-wrong-password", "timing-slow-inventory")


@pytest.mark.parametrize("name", FAILURES)
def test_failure_root_cause_is_supported(name: str, agent_settings: Settings) -> None:
    case_data = load(name)
    prompt = get_prompt("failure_analysis").render()
    model = get_chat_model(agent_settings, "failure_analysis")
    structured = model.with_structured_output(DiagnosisDraft, include_raw=True)
    facts = build_facts(
        case_data.outcome,
        case_data.folder,
        case_data.scripts,
        case_data.plan,
        old_pages=case_data.old_pages,
    )
    d, _ = diagnose(structured, SystemMessage(prompt.text), facts, prompt)
    assert d is not None
    output = (
        f"category: {d.category}\nroot cause: {d.root_cause}\n"
        f"evidence: {' | '.join(d.evidence)}\nsuggested fix: {d.suggested_fix}"
    )
    case = LLMTestCase(input=facts_message(facts), actual_output=output)
    # Only the UNCONDITIONAL rules: the judge scored "if the element was found …, the
    # category is product_bug" as always-required and gave a correct timing diagnosis 0.0
    # (first run, 2026-12-08). Conditional rules are checked by code (guard.apply_guard).
    rules = tuple(r for r in FAILURE_ANALYSIS_INSTRUCTIONS if r.startswith(("Quote", "Never")))
    assert (
        measure(
            f"failure_analysis {name}",
            case,
            [root_cause_support(agent_settings)],
            reported=[prompt_alignment(agent_settings, rules)],
        )
        == []
    )
