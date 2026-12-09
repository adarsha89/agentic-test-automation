"""Real local model (Ollama). Deselected by default: `uv run pytest -m integration`.

Coverage and ids are guaranteed by code (the node raises otherwise), so these deterministic
checks look at what code can't decide: the plan size and invented actions.
"""

import pytest

from agentic_qa.agents.test_design import make_test_design_node
from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import WorkflowState
from tests.data.specs import SPECS, LabelledSpec

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]

MAX_SCENARIOS = 8  # the prompt's default


@pytest.mark.parametrize(
    "labelled",
    [
        pytest.param(
            s,
            marks=[pytest.mark.xfail(strict=False, reason=s.known_v1_failure)]
            if s.known_v1_failure
            else [],
        )
        for s in SPECS
    ],
    ids=lambda s: s.spec.story_id,
)
def test_test_design_agent_plans_the_requirement(labelled: LabelledSpec) -> None:
    spec = labelled.spec
    node = make_test_design_node(get_chat_model(Settings()), get_prompt("test_design").render())
    update = node(WorkflowState(run_id="it", story_id=spec.story_id, story="s", requirement=spec))
    plan = update["plan"]

    assert set(plan.coverage()) == {c.id for c in spec.acceptance_criteria}
    assert len(plan.scenarios) <= MAX_SCENARIOS
    for scenario in plan.scenarios:
        text = " ".join([scenario.title, *scenario.steps, *scenario.expected]).casefold()
        for word in labelled.must_not_mention:
            assert word not in text, (word, scenario.id, scenario.title)
    assert all(u.input_tokens > 0 for u in update["usage"])
