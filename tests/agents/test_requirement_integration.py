"""Real local model (Ollama). Deselected by default: `uv run pytest -m integration`.

Deterministic keyword checks on a real model's output, not an LLM judge (rule 3): every
`must_cover` group appears in one criterion, no criterion mentions invented scope.
"""

import pytest

from agentic_qa.agents.requirement import make_requirement_node
from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model
from agentic_qa.prompts.registry import get_prompt
from agentic_qa.state import WorkflowState
from tests.data.stories import STORIES, LabelledStory

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.mark.parametrize("labelled", STORIES, ids=lambda s: s.story_id)
def test_requirement_agent_captures_the_story(labelled: LabelledStory) -> None:
    node = make_requirement_node(
        get_chat_model(Settings()), get_prompt("requirement_analysis").render()
    )
    update = node(WorkflowState(run_id="it", story_id=labelled.story_id, story=labelled.story))
    criteria = [c.text.casefold() for c in update["requirement"].acceptance_criteria]

    for group in labelled.must_cover:
        assert any(all(word in c for word in group) for c in criteria), (group, criteria)
    for word in labelled.must_not_mention:
        assert not any(word in c for c in criteria), (word, criteria)
    assert all(u.input_tokens > 0 for u in update["usage"])
