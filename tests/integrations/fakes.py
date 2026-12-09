"""Fake MCP callers for the Step 11 tests: no server process, no network."""

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from agentic_qa.tools.mcp_client import ToolBoundaryError


class FakeCaller:
    """Answers each tool from a queue; records (name, args). Enforces `allowed` like the
    real SessionCaller, so a test can't call what production code may not."""

    def __init__(self, allowed: frozenset[str], **answers: list[Any]) -> None:
        self.allowed = allowed
        self.answers = {k: list(v) for k, v in answers.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, name: str, args: Mapping[str, Any]) -> str:
        if name not in self.allowed:
            raise ToolBoundaryError(f"tool {name} is not allowed for this server")
        self.calls.append((name, dict(args)))
        answer = self.answers[name].pop(0)
        return answer if isinstance(answer, str) else json.dumps(answer)

    def names(self) -> list[str]:
        return [n for n, _ in self.calls]


class FakeOpener:
    """Stands in for `lambda: open_tools(...)`: counts how often a server was started."""

    def __init__(self, caller: FakeCaller) -> None:
        self.caller = caller
        self.opened = 0

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[FakeCaller]:
        self.opened += 1
        yield self.caller

    def __call__(self) -> Any:
        return self._open()
