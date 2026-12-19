"""The explore step through the local `claude` CLI (USE_CLAUDE_CLI_MODEL=true, D97).

Same result as automation.explore(): page snapshots, tool calls, usage, why it stopped. Only
who runs the loop changes: `claude -p` does, with our guarded browser tools as its ONLY tools
(tools/explore_server.py), and this module reads what happens from its `stream-json` output.

    claude -p ──▶ explore_server ──▶ interceptors ──▶ Playwright MCP ──▶ browser
       └── one JSON event per line ──▶ StreamRecord ──▶ automation.collect()

Checked on Claude Code 2.1.346 (2026-12-12): events `system` (init), `assistant` (one per
content block: blocks of one model turn share message.id), `user` (tool results), `result`.

ANTHROPIC_API_KEY is removed from the CLI's environment (llm_cli.cli_env): with the key,
`claude -p` bills the API account instead of using the Claude Code login.
"""

import asyncio
import json
import sys
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from ai_qe_core.prompts import RenderedPrompt
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.tool import tool_call

from agentic_qa.agents.automation import (
    Explored,
    collect,
    explore_message,
    start_url,
    users_block,
)
from agentic_qa.engine.config import EngineConfig
from agentic_qa.llm import usage_from
from agentic_qa.llm_cli import MAX_ERROR_CHARS, cli_env, cli_model, usage_of
from agentic_qa.state import ModelUsage, TestPlan
from agentic_qa.tools.explore_server import PASSWORD_ENV, SERVER_NAME, ExploreJob
from agentic_qa.tools.playwright_mcp import EXPLORATION_TOOLS

TOOL_PREFIX = f"mcp__{SERVER_NAME}__"
MAX_LINE_BYTES = 16 * 1024 * 1024  # one event is one line, with a whole page snapshot in it
STOP_GRACE_S = 10.0  # between asking the CLI to stop and killing it


class StreamRecord:
    """The CLI's events -> the AIMessage / ToolMessage list automation.collect() reads."""

    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []
        self.turns: dict[str, AIMessage] = {}  # message.id -> the model turn
        self.result: dict[str, Any] | None = None
        self.server_error: str | None = None

    def add(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            status = {s.get("name"): s.get("status") for s in event.get("mcp_servers") or []}
            if status.get(SERVER_NAME) == "failed":
                self.server_error = "the browser tools server (explore_server) did not start"
        elif kind == "assistant":
            self._add_turn(event.get("message") or {})
        elif kind == "user":
            self._add_results(event.get("message") or {})
        elif kind == "result":
            self.result = event

    def _add_turn(self, message: dict[str, Any]) -> None:
        if message.get("model") == "<synthetic>":  # the CLI's own error text, not a model turn
            return
        key = str(message.get("id"))
        turn = self.turns.get(key)
        if turn is None:
            turn = self.turns[key] = AIMessage(content="", id=key)
            self.messages.append(turn)
        turn.usage_metadata = usage_of(message)
        for block in message.get("content") or []:
            if block.get("type") == "text":
                turn.content = f"{turn.text}{block.get('text', '')}"
            elif block.get("type") == "tool_use":
                name = str(block.get("name", "")).removeprefix(TOOL_PREFIX)
                call = tool_call(name=name, args=block.get("input") or {}, id=block.get("id"))
                turn.tool_calls.append(call)

    def _add_results(self, message: dict[str, Any]) -> None:
        content = message.get("content")
        if not isinstance(content, list):  # plain text: not a tool result
            return
        names = {c["id"]: c["name"] for t in self.turns.values() for c in t.tool_calls}
        for block in content:
            if block.get("type") != "tool_result":
                continue
            call_id = str(block.get("tool_use_id"))
            self.messages.append(
                ToolMessage(
                    content=block.get("content") or "",
                    tool_call_id=call_id,
                    name=names.get(call_id),
                    status="error" if block.get("is_error") else "success",
                )
            )

    def usage(self, prompt_version: str) -> list[ModelUsage]:
        """One entry per model turn. A turn's event is sent before its answer is complete, so
        its output tokens are too low; the final `result` has the run's true total: the
        difference goes on the last turn, so the report's sum is right."""
        used = [
            usage_from(t, node="automation_explore", prompt_version=prompt_version)
            for t in self.turns.values()
        ]
        total = usage_of(self.result) if self.result else None
        if used and total:
            missing = total["output_tokens"] - sum(u.output_tokens for u in used)
            if missing > 0:
                last = used[-1]
                used[-1] = last.model_copy(update={"output_tokens": last.output_tokens + missing})
        return used

    def failure(self) -> str | None:
        """Why the finished run failed; None = it ended well, or at the turn limit (like
        ModelCallLimitMiddleware's exit_behavior="end": keep what was seen)."""
        if self.result is None:
            return "it ended without a result"
        if not self.result.get("is_error") or self.result.get("subtype") == "error_max_turns":
            return None
        errors = "; ".join(str(e) for e in self.result.get("errors") or [])
        why = str(self.result.get("result") or errors or self.result.get("subtype"))
        return why[:MAX_ERROR_CHARS]


def mcp_config(job_file: Path, *, password: bool) -> dict[str, Any]:
    """Our server, and the password by reference: the CLI expands ${…} from its environment,
    so the value is in no file and no command line."""
    env = {PASSWORD_ENV: f"${{{PASSWORD_ENV}}}"} if password else {}
    return {
        "mcpServers": {
            SERVER_NAME: {
                "command": sys.executable,
                "args": ["-m", "agentic_qa.tools.explore_server", str(job_file)],
                "env": env,
            }
        }
    }


def explore_argv(command: str, config: Path, system: str, settings: EngineConfig) -> list[str]:
    argv = [command, "-p", "--output-format", "stream-json", "--verbose"]
    argv += ["--tools", ""]  # no built-in tools: no shell, no files
    argv += ["--mcp-config", str(config), "--strict-mcp-config"]  # our server, none of the user's
    argv += ["--allowedTools", ",".join(f"{TOOL_PREFIX}{t}" for t in sorted(EXPLORATION_TOOLS))]
    argv += ["--disable-slash-commands", "--no-session-persistence"]
    argv += ["--max-turns", str(settings.max_explore_model_calls)]
    if model := cli_model(settings, "automation"):
        argv += ["--model", model]
    return [*argv, "--system-prompt", system]


def explore_env(settings: EngineConfig) -> dict[str, str]:
    env = cli_env()  # without ANTHROPIC_API_KEY
    env["ENABLE_TOOL_SEARCH"] = "false"  # our few tools are loaded at once, not searched for
    env.pop(PASSWORD_ENV, None)
    if password := _passwords(settings):
        env[PASSWORD_ENV] = password
    return env


def _passwords(settings: EngineConfig) -> str:
    """What ExploreJob.settings() expects: the demo password, or all users' as JSON."""
    if settings.target_kind != "external":
        return settings.demo_password.get_secret_value()
    return json.dumps({u.name: u.password.get_secret_value() for u in settings.target_users})


async def _stop(process: asyncio.subprocess.Process) -> None:
    """The browser goes with it: explore_server ends when the CLI closes its stdin."""
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), STOP_GRACE_S)
    except TimeoutError:
        process.kill()
        await process.wait()


async def _run(
    argv: Sequence[str], prompt: str, folder: Path, env: dict[str, str], settings: EngineConfig
) -> tuple[StreamRecord, str | None]:
    """Run the CLI to its end, or stop it: (what happened, why it failed or None)."""
    record = StreamRecord()
    with tempfile.TemporaryFile() as stderr:  # a file: an unread pipe could fill and block
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=stderr,
                cwd=folder,
                env=env,
                limit=MAX_LINE_BYTES,
            )
        except FileNotFoundError:
            return record, f"`{argv[0]}` not found: install Claude Code"
        assert process.stdin is not None and process.stdout is not None  # noqa: S101 (PIPE)
        try:
            process.stdin.write(prompt.encode())
            process.stdin.close()
            # The timeout is per event, so it limits each model call, as in llm_cli; the
            # number of calls is limited below.
            while line := await asyncio.wait_for(
                process.stdout.readline(), settings.claude_cli_timeout_s
            ):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # not an event
                if not isinstance(event, dict):
                    continue
                record.add(event)
                if record.server_error:
                    return record, record.server_error
                if len(record.turns) > settings.max_explore_model_calls:
                    return record, None  # --max-turns did not hold: stop here, keep the pages
            await process.wait()
        except TimeoutError:
            return record, f"no answer from `claude -p` for {settings.claude_cli_timeout_s}s"
        finally:
            await _stop(process)
        failed = record.failure()
        if failed and record.result is None:
            stderr.seek(0)
            said = stderr.read().decode(errors="replace").strip()[:MAX_ERROR_CHARS]
            failed = f"`claude -p` exited {process.returncode}: {said or failed}"
        return record, failed


def make_cli_explorer(
    settings: EngineConfig, prompt: RenderedPrompt, *, command: str = "claude"
) -> Callable[[TestPlan], Awaitable[Explored]]:
    """make_automation_node(explorer=…): the explore step without an API model."""

    async def explore(plan: TestPlan) -> Explored:
        message = explore_message(plan, start_url(settings), users_block(settings))
        job = ExploreJob(
            plan_text=message,  # with the start URL, so it is a known page
            target_base_url=settings.target_base_url,
            target_kind=settings.target_kind,
            target_start_path=settings.target_start_path,
            target_allowed_origins=settings.target_allowed_origins,
            usernames={u.name: u.username for u in settings.target_users},
            browser_headed=settings.browser_headed,
            max_calls=settings.max_explore_calls,
        )
        # A folder of its own: the CLI finds no project instructions (CLAUDE.md, AGENTS.md)
        with tempfile.TemporaryDirectory(prefix="claude-explore-") as name:
            folder = Path(name)
            job_file, config = folder / "job.json", folder / "mcp.json"
            job_file.write_text(job.model_dump_json())
            has_password = bool(_passwords(settings))
            config.write_text(json.dumps(mcp_config(job_file, password=has_password)))
            argv = explore_argv(command, config, prompt.text, settings)
            record, failed = await _run(argv, message, folder, explore_env(settings), settings)
        pages, calls = collect(record.messages)
        return pages, calls, record.usage(prompt.version_id), failed

    return explore
