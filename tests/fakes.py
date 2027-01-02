"""Model doubles for deterministic tests. Scripted, fixed answers; no network."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field, SecretStr

from agentic_qa.engine.config import TargetUser


def shop_users(password: str) -> tuple[TargetUser, ...]:
    """The test users of target_app/target.json, with another password."""
    names = {"standard": "standard_user", "locked": "locked_out_user"}
    return tuple(
        TargetUser(name=n, username=u, password=SecretStr(password)) for n, u in names.items()
    )


class ToolCallingFake(GenericFakeChatModel):
    """Replays scripted AIMessages and records every prompt it was sent.

    It fakes what a provider SENDS (a tool call named after the schema), so LangChain's real
    with_structured_output parser and the real Pydantic validation run in the test.
    """

    calls: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolCallingFake":
        return self  # base with_structured_output() calls bind_tools; the fake has none

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def structured_call(
    schema: str, args: dict[str, Any], *, cache_read: int | None = None
) -> AIMessage:
    """A scripted model answer: a tool call named after the schema, plus fixed usage."""
    usage: dict[str, Any] = {"input_tokens": 900, "output_tokens": 120, "total_tokens": 1020}
    if cache_read is not None:
        usage["input_token_details"] = {"cache_read": cache_read}
    return AIMessage(
        "",
        tool_calls=[{"name": schema, "args": args, "id": "call-1"}],
        usage_metadata=usage,
    )


def draft_call(args: dict[str, Any], *, cache_read: int | None = None) -> AIMessage:
    """A scripted RequirementDraft answer (Step 3)."""
    return structured_call("RequirementDraft", args, cache_read=cache_read)


def plan_call(args: dict[str, Any]) -> AIMessage:
    """A scripted TestDesignDraft answer (Step 4)."""
    return structured_call("TestDesignDraft", args)


def fake_model(*answers: AIMessage) -> ToolCallingFake:
    # iter(), not itertools.cycle: an unexpected extra call raises instead of passing.
    return ToolCallingFake(messages=iter(answers))


def script_call(args: dict[str, Any]) -> AIMessage:
    """A scripted AutomationDraft answer (Step 6, write phase)."""
    return structured_call("AutomationDraft", args)


def tool_turn(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """A scripted agent turn that calls ONE browser tool (Step 6, explore phase)."""
    usage: dict[str, Any] = {"input_tokens": 700, "output_tokens": 30, "total_tokens": 730}
    return AIMessage(
        "", tool_calls=[{"name": name, "args": args, "id": call_id}], usage_metadata=usage
    )


def final_turn(text: str = "explored: login, products") -> AIMessage:
    """The agent's last turn: no tool call, so create_agent's loop ends."""
    return AIMessage(
        text, usage_metadata={"input_tokens": 800, "output_tokens": 8, "total_tokens": 808}
    )


# Recorded once from ShopFlow v1 through the guarded Playwright MCP tools (2026-12-08).
LOGIN_PAGE = (Path(__file__).parent / "data" / "snapshots" / "login.md").read_text()
PRODUCTS_PAGE = (Path(__file__).parent / "data" / "snapshots" / "inventory.md").read_text()


class FakeBrowser:
    """The Step 5 toolset as the agent sees it: named tools with fixed answers."""

    def __init__(self) -> None:
        self.opened = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _tool(self, name: str, answer: str) -> BaseTool:
        async def run(**kwargs: Any) -> str:
            self.calls.append((name, kwargs))
            return answer

        schema = {"type": "object", "properties": {"url": {"type": "string"}}}
        return StructuredTool.from_function(
            coroutine=run, name=name, description=name, args_schema=schema
        )

    @asynccontextmanager
    async def __call__(self, *_: object, ollama: bool = False) -> AsyncIterator[list[BaseTool]]:
        # (settings, plan_text, ollama=...) like playwright_tools; `ollama` is recorded
        self.opened += 1
        self.ollama = ollama
        yield [
            self._tool("browser_navigate", "### Page\n- Page URL: http://127.0.0.1:8000/login"),
            self._tool("browser_snapshot", LOGIN_PAGE),
        ]


REPORTS = Path(__file__).parent / "data" / "reports"


def recorded_report(name: str, run_folder: Path) -> dict[str, Any]:
    """A Playwright JSON report recorded on 2026-12-08, with <run> set to `run_folder`."""
    import json

    text = (REPORTS / f"{name}.json").read_text().replace("<run>", str(run_folder))
    report: dict[str, Any] = json.loads(text)
    return report


def diagnosis_call(args: dict[str, Any]) -> AIMessage:
    """A scripted DiagnosisDraft answer (Step 8)."""
    return structured_call("DiagnosisDraft", args)


class TwoPages:
    """Login, then Products after a click: a browser for the exploration subgraph. Records the
    calls, code's own included. Every block it opens is a new browser."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.opened = 0

    def tools(self) -> list[BaseTool]:
        login, inventory = "http://127.0.0.1:8000/login", "http://127.0.0.1:8000/inventory"
        url = ""

        def make(name: str) -> BaseTool:
            async def run(**kwargs: Any) -> str:
                nonlocal url
                self.calls.append(name)
                if name == "browser_generate_locator":
                    return "### Result\ngetByRole('button', { name: 'Login' })"
                if name == "browser_snapshot":
                    return LOGIN_PAGE if url == login else PRODUCTS_PAGE
                url = login if name == "browser_navigate" else inventory
                return f"### Page\n- Page URL: {url}\n- Page Title: x"

            schema = {"type": "object", "properties": {"target": {"type": "string"}}}
            return StructuredTool.from_function(
                coroutine=run, name=name, description=name, args_schema=schema
            )

        return [make(f"browser_{n}") for n in ("navigate", "snapshot", "click", "generate_locator")]

    async def on_open(self) -> None: ...

    async def on_close(self) -> None: ...

    @asynccontextmanager
    async def __call__(self, *_: object, ollama: bool = False) -> AsyncIterator[list[BaseTool]]:
        self.opened += 1
        await self.on_open()
        try:
            yield self.tools()
        finally:
            await self.on_close()
