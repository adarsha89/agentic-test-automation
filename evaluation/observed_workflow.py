# evaluation/observed_workflow.py
from deepeval.integrations.langchain import CallbackHandler
from deepeval.tracing import observe, update_current_span, update_current_trace

from agentic_qa.cli import run_workflow
from agentic_qa.config import Settings
from agentic_qa.graph import Workflow
from agentic_qa.state import WorkflowState


@observe(type="agent", name="agentic-qa-run")
async def observed_workflow(
    graph: Workflow, start: WorkflowState, settings: Settings
) -> WorkflowState:
    final = await run_workflow(
        graph,
        start,
        start.run_id,
        "eval",
        settings,
        policy="scripts",  # scripts, change plan, repo changes (clone only); rejects the rest
        callbacks=[CallbackHandler()],  # optional: marks each graph run as an agent span
    )
    outcome = "\n".join(f"{e.node}: {e.detail}" for e in final.events)
    update_current_span(input=start.story, output=outcome)
    update_current_trace(input=start.story, output=outcome)
    return final
