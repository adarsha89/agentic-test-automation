"""Wires model, tools, files and limits into one deep agent."""

from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from deepagents import (
    FilesystemMiddleware,
    FilesystemPermission,
    FsToolName,
    SubAgent,
    create_deep_agent,
)
from deepagents.backends.protocol import BackendProtocol
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from app_knowledge.answer import KnowledgeAnswer
from app_knowledge.backend import make_backend
from app_knowledge.config import HARNESS_ROOT, Settings
from app_knowledge.graph import KnowledgeGraph
from app_knowledge.guard import snapshot
from app_knowledge.tools import make_graph_tools

READ_TOOLS: list[FsToolName] = ["ls", "read_file", "glob", "grep"]
WRITE_TOOLS: list[FsToolName] = ["write_file", "edit_file"]
Mode = Literal["ask", "build"]
# The backend already refuses. This rule gives a clear error for unmounted paths too, which would
# otherwise "succeed" in the in-memory default backend.
PERMISSIONS = [FilesystemPermission(operations=["write"], paths=["/target_app/**"], mode="deny")]


def make_model(settings: Settings) -> BaseChatModel:
    if not settings.model.startswith("ollama:"):
        return init_chat_model(settings.model)  # the API key comes from the provider's own variable
    # gpt-oss reasons at length by default. At about 12 tokens a second, that takes minutes.
    extra: dict[str, Any] = {"reasoning": "low"} if "gpt-oss" in settings.model else {}
    model: BaseChatModel = init_chat_model(
        settings.model,
        temperature=0,
        num_ctx=settings.ollama_num_ctx,
        num_predict=4_096,  # a local model that starts to ramble must stop
        client_kwargs={"timeout": 180},
        **extra,
    )
    # Without this, Deep Agents summarises old messages only at 170,000 tokens. Ollama would
    # long since have dropped the start of the prompt without an error.
    model.profile = {**(model.profile or {}), "max_input_tokens": settings.ollama_num_ctx}
    return model


def _prompt(name: str) -> str:
    return (HARNESS_ROOT / "src/app_knowledge/prompts" / name).read_text("utf-8")


# Model calls per run. An `ask` that hits its limit still answers: see ask().
CALL_LIMIT: dict[Mode, int] = {"ask": 12, "build": 40}


def make_agent(
    model: BaseChatModel, graph: KnowledgeGraph, backend: BackendProtocol, mode: Mode = "ask"
) -> Any:
    graph_tools = make_graph_tools(graph)
    main_files = READ_TOOLS + (WRITE_TOOLS if mode == "build" else [])
    # list[Any]: the middleware classes' generic parameters don't line up under mypy --strict
    main_limits: list[Any] = [
        FilesystemMiddleware(backend=backend, tools=main_files),
        ModelCallLimitMiddleware(run_limit=CALL_LIMIT[mode]),
    ]
    research_limits: list[Any] = [
        FilesystemMiddleware(backend=backend, tools=READ_TOOLS),
        ModelCallLimitMiddleware(run_limit=20),
    ]
    researcher: SubAgent = {
        # This name replaces the general-purpose subagent that Deep Agents adds by default,
        # which would have every file tool.
        "name": "general-purpose",
        "description": "Researches one topic in the ShopFlow code and returns facts with file:line.",
        "system_prompt": _prompt("system.v1.md"),
        "tools": graph_tools,
        "middleware": research_limits,
    }
    return create_deep_agent(
        model=model,
        tools=graph_tools,
        system_prompt=_prompt("system.v1.md") + "\n" + _prompt(f"{mode}.v1.md"),
        subagents=[researcher],
        middleware=main_limits,
        backend=backend,
        permissions=PERMISSIONS,
        skills=["/skills/"],
        memory=["/memory/app.md"],
        response_format=KnowledgeAnswer if mode == "ask" else None,
        name="app-knowledge",
    )


def default_backend(settings: Settings) -> BackendProtocol:
    return make_backend(settings.target_dir)


NUDGE = (
    "Call the KnowledgeAnswer tool now, without more research. Use its three fields: `answer` (short), "
    "`citations` (a list of path and quote) and `gaps`."
)


def ask(agent: Any, question: str) -> KnowledgeAnswer | None:
    """None: no usable answer, even after one reminder. Small local models sometimes write the
    answer's JSON as plain text instead of calling the tool, or end with an empty message."""
    messages: list[Any] = [{"role": "user", "content": question}]
    for _ in range(2):
        result = agent.invoke({"messages": messages}, {"recursion_limit": 200})
        if isinstance(answer := result.get("structured_response"), KnowledgeAnswer):
            return answer
        with suppress(ValidationError):  # the same schema, and later the same citation check
            return KnowledgeAnswer.model_validate_json(result["messages"][-1].text)
        messages = [*result["messages"], {"role": "user", "content": NUDGE}]
    return None


SAVE = "Nothing was saved. Call `write_file` now with a path under /knowledge/ and the finished page."


def build(agent: Any, topic: str, notes: Path) -> bool:
    """True when a page really changed on disk. The model's own "done" isn't proof: small models
    sometimes print the page instead of saving it."""
    before = snapshot(notes)
    messages: list[Any] = [{"role": "user", "content": f"Write or refresh the page on: {topic}"}]
    for _ in range(2):
        result = agent.invoke({"messages": messages}, {"recursion_limit": 200})
        if snapshot(notes) != before:
            return True
        messages = [*result["messages"], {"role": "user", "content": SAVE}]
    return False
