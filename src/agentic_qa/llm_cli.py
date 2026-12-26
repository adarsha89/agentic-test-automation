"""USE_CLAUDE_CLI_MODEL=true: a chat model that answers through the local `claude` CLI
(`claude -p`, Claude Code's print mode) instead of the Anthropic API.

Checked on Claude Code 2.1.345 (2026-12-11): `--output-format json` prints one JSON object
with `result` (the answer text), `is_error`, `usage` (input / output / cache tokens) and, with
`--json-schema`, `structured_output` (the answer as a parsed object).

The CLI is an agent with its own tools. Here it must only answer: `--tools ""` (no built-in
tools), `--strict-mcp-config` (no MCP servers: we pass no --mcp-config),
`--disable-slash-commands` (no skills), `--no-session-persistence` (nothing saved), our system
prompt replaces its own, and it runs in an empty temporary folder, so it reads no project
instructions (CLAUDE.md, AGENTS.md).

ANTHROPIC_API_KEY is removed from the CLI's environment: with the key, `claude -p` bills the API
account instead of using the Claude Code login.

This model never calls tools: the CLI runs its own loop and returns text, so LangChain would
never see a tool call. The Automation Agent's explore step uses the CLI another way, with our
browser tools as an MCP server: agents/explore_cli.py (D97).
"""

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ValidationError

from agentic_qa.engine.config import EngineConfig

MAX_ERROR_CHARS = 500  # of the CLI's stderr / error text, in the raised error


class ClaudeCLIError(RuntimeError):
    """The CLI failed: not installed, not logged in, timed out, or answered with an error."""


def cli_env() -> dict[str, str]:
    """Our environment without the API key, so the CLI uses its own login. A copy: this
    process keeps the key."""
    return {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}


def transcript(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """(system prompt, the rest as one text). One human message is sent as it is; a
    conversation (a retry: answer + "fix these errors") keeps each turn's role."""
    system = "\n\n".join(m.text for m in messages if isinstance(m, SystemMessage))
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    if len(rest) == 1:
        return system, rest[0].text
    return system, "\n\n".join(f"[{m.type}]\n{m.text}" for m in rest)


def usage_of(data: dict[str, Any]) -> UsageMetadata | None:
    u = data.get("usage")
    if not isinstance(u, dict):
        return None
    read = int(u.get("cache_read_input_tokens") or 0)
    created = int(u.get("cache_creation_input_tokens") or 0)
    fresh = int(u.get("input_tokens") or 0)
    output = int(u.get("output_tokens") or 0)
    return UsageMetadata(
        input_tokens=fresh + read + created,  # LangChain: input = all prompt tokens
        output_tokens=output,
        total_tokens=fresh + read + created + output,
        input_token_details={"cache_read": read, "cache_creation": created},
    )


def cli_model(settings: EngineConfig, agent: str) -> str | None:
    """The --model to ask for; None = the CLI's own default, when the agent's configured model
    is not a Claude model."""
    provider, name = settings.model_for(agent)
    return name if provider == "anthropic" else None


class ClaudeCLIChatModel(BaseChatModel):
    model: str | None = None  # None = the CLI's own default model
    command: str = "claude"
    timeout_s: float = 300.0

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def _argv(self, system: str, json_schema: str | None) -> list[str]:
        argv = [self.command, "-p", "--output-format", "json", "--tools", ""]
        argv += ["--no-session-persistence"]
        # --tools "" drops only the built-in tools: these drop the user's MCP servers and skills,
        # whose descriptions would be sent (and paid for) with every call
        argv += ["--strict-mcp-config", "--disable-slash-commands"]
        if self.model:
            argv += ["--model", self.model]
        if system:
            argv += ["--system-prompt", system]
        if json_schema:
            argv += ["--json-schema", json_schema]
        return argv

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, prompt = transcript(messages)
        argv = self._argv(system, kwargs.get("json_schema"))
        try:
            with tempfile.TemporaryDirectory(prefix="claude-cli-") as empty:
                done = subprocess.run(  # noqa: S603 (fixed program, no shell)
                    argv,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    cwd=empty,
                    env=cli_env(),
                    check=False,
                )
        except FileNotFoundError as exc:
            raise ClaudeCLIError(f"`{self.command}` not found: install Claude Code") from exc
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCLIError(f"`{self.command} -p` timed out after {self.timeout_s}s") from exc
        if done.returncode != 0:
            why = (done.stderr or done.stdout).strip()[:MAX_ERROR_CHARS]
            raise ClaudeCLIError(f"`{self.command} -p` exited {done.returncode}: {why}")
        try:
            data = json.loads(done.stdout)
        except json.JSONDecodeError as exc:
            raise ClaudeCLIError(f"`{self.command} -p` printed no JSON: {exc}") from exc
        if not isinstance(data, dict) or data.get("is_error"):
            why = str(data.get("result") if isinstance(data, dict) else data)
            raise ClaudeCLIError(f"`{self.command} -p` answered with an error: {why[:500]}")
        message = AIMessage(
            content=str(data.get("result") or ""),
            usage_metadata=usage_of(data),
            response_metadata={
                "model_name": self.model or "",
                "structured_output": data.get("structured_output"),
                "cost_usd": data.get("total_cost_usd"),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Same shape as the API models: include_raw=True returns {"raw", "parsed",
        "parsing_error"} and never raises for a bad answer (the agents retry on it)."""
        bound = self.bind(json_schema=json.dumps(schema.model_json_schema()))

        def parse(raw: AIMessage) -> Any:
            data = raw.response_metadata.get("structured_output")
            try:
                if data is None:  # no structured answer: the text may still be the JSON
                    data = json.loads(raw.text)
                parsed = schema.model_validate(data)
            except (ValidationError, ValueError) as exc:
                if not include_raw:
                    raise
                return {"raw": raw, "parsed": None, "parsing_error": exc}
            return {"raw": raw, "parsed": parsed, "parsing_error": None} if include_raw else parsed

        return bound | RunnableLambda(parse)
