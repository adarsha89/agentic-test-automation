"""The explore step through the claude CLI (D97). `claude` is a small script that replays a
stream: a real process, no CLI, no browser, no network.

tests/data/claude_cli_explore.jsonl: a real exploration of ShopFlow's login by Claude Code
2.1.346 (2026-12-12), trimmed to the fields StreamRecord reads."""

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from agentic_qa.agents.automation import AutomationAgentError, make_automation_node
from agentic_qa.agents.explore_cli import StreamRecord, make_cli_explorer
from agentic_qa.automation.gate import PASSED
from agentic_qa.config import Settings
from agentic_qa.prompts.registry import get_prompt
from tests.agents.test_automation import DRAFT, EXPLORE, PLAN, STATE, WRITE, ScriptedGate
from tests.fakes import FakeBrowser, fake_model, script_call

RECORDED = (Path(__file__).parents[1] / "data" / "claude_cli_explore.jsonl").read_text()
PASSWORD = "s3cret-demo"  # sandbox_settings.demo_password

FakeClaude = Callable[..., str]


@pytest.fixture
def fake_claude(tmp_path: Path) -> FakeClaude:
    """fake_claude(stream, then=python code) -> the path of a `claude` that records how it was
    called in called.json, prints `stream`, then runs `then`."""

    def make(stream: str = RECORDED, then: str = "") -> str:
        (tmp_path / "stream.jsonl").write_text(stream)
        script = tmp_path / "claude"
        script.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys, time\n"
            "from pathlib import Path\n"
            f"here = Path({str(tmp_path)!r})\n"
            "argv = sys.argv[1:]\n"
            "config = Path(argv[argv.index('--mcp-config') + 1]).read_text()\n"
            "job = Path(json.loads(config)['mcpServers']['explore']['args'][-1]).read_text()\n"
            "(here / 'called.json').write_text(json.dumps({'argv': argv, 'env': dict(os.environ),"
            " 'stdin': sys.stdin.read(), 'cwd': os.getcwd(), 'config': config, 'job': job,"
            " 'files': sorted(os.listdir())}))\n"
            "print((here / 'stream.jsonl').read_text(), end='', flush=True)\n"
            f"{then}\n"
        )
        script.chmod(0o755)
        return str(script)

    return make


def _called(tmp_path: Path) -> dict[str, Any]:
    called: dict[str, Any] = json.loads((tmp_path / "called.json").read_text())
    called["folder_is_gone"] = not Path(called["cwd"]).exists()
    return called


def _event(**event: Any) -> str:
    return json.dumps(event) + "\n"


async def test_the_stream_becomes_pages_calls_and_usage(
    fake_claude: FakeClaude, sandbox_settings: Settings
) -> None:
    explore = make_cli_explorer(sandbox_settings, EXPLORE, command=fake_claude())
    pages, calls, usage, stopped = await explore(PLAN)
    assert stopped is None
    assert [c.name for c in calls] == [  # without the mcp__explore__ prefix
        "browser_navigate", "browser_snapshot", "browser_fill_form", "browser_click",
        "browser_snapshot",
    ]  # fmt: skip
    assert json.loads(calls[0].args) == {"url": "http://127.0.0.1:8000/login"}
    assert len(pages) == 2
    assert 'button "Login"' in pages[0] and 'combobox "Sort by"' in pages[1]
    assert len(usage) == 6 and {u.node for u in usage} == {"automation_explore"}
    # the sums are the final result's totals
    assert sum(u.output_tokens for u in usage) == 383
    assert sum(u.input_tokens for u in usage) == 12 + 6419 + 22948
    assert sum(u.cached_input_tokens or 0 for u in usage) == 22948


async def test_the_cli_gets_our_server_and_nothing_else(
    fake_claude: FakeClaude,
    sandbox_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    await make_cli_explorer(sandbox_settings, EXPLORE, command=fake_claude())(PLAN)
    called = _called(tmp_path)
    argv = called["argv"]
    assert argv[0] == "-p"
    assert argv[argv.index("--output-format") + 1] == "stream-json" and "--verbose" in argv
    assert argv[argv.index("--tools") + 1] == ""  # no shell, no files
    assert "--strict-mcp-config" in argv and "--disable-slash-commands" in argv
    allowed = argv[argv.index("--allowedTools") + 1].split(",")
    assert "mcp__explore__browser_click" in allowed
    assert all(t.startswith("mcp__explore__browser_") for t in allowed)
    assert argv[argv.index("--max-turns") + 1] == "20"
    assert argv[argv.index("--system-prompt") + 1] == EXPLORE.text
    assert "--model" not in argv  # the test settings' model is no Claude model
    assert list(json.loads(called["config"])["mcpServers"]) == ["explore"]
    assert called["files"] == ["job.json", "mcp.json"]  # no project instructions
    assert called["stdin"].startswith("Start URL: http://127.0.0.1:8000/login")
    job = json.loads(called["job"])
    assert job["max_calls"] == 25 and job["plan_text"] == called["stdin"]
    # the API key never reaches the CLI; this process keeps it
    assert "ANTHROPIC_API_KEY" not in called["env"]
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test"
    # the password: only in the environment, by reference in the config
    assert called["env"]["APP_DEMO_PASSWORD"] == PASSWORD
    assert "${APP_DEMO_PASSWORD}" in called["config"]
    assert PASSWORD not in json.dumps([argv, called["config"], called["job"], called["stdin"]])
    assert called["folder_is_gone"]


async def test_a_claude_model_is_passed_on(
    fake_claude: FakeClaude, sandbox_settings: Settings, tmp_path: Path
) -> None:
    settings = sandbox_settings.model_copy(
        update={"llm_provider": "anthropic", "chat_model": "claude-sonnet-5-5"}
    )
    await make_cli_explorer(settings, EXPLORE, command=fake_claude())(PLAN)
    argv = _called(tmp_path)["argv"]
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"


async def test_without_a_password_none_is_referenced(
    fake_claude: FakeClaude, sandbox_settings: Settings, tmp_path: Path
) -> None:
    settings = sandbox_settings.model_copy(update={"demo_password": SecretStr("")})
    await make_cli_explorer(settings, EXPLORE, command=fake_claude())(PLAN)
    called = _called(tmp_path)
    assert json.loads(called["config"])["mcpServers"]["explore"]["env"] == {}
    assert "APP_DEMO_PASSWORD" not in called["env"]


async def test_the_turn_limit_keeps_what_was_seen(
    fake_claude: FakeClaude, sandbox_settings: Settings
) -> None:
    lines = RECORDED.splitlines(keepends=True)[:-2]  # without the last answer and the result
    end = _event(type="result", subtype="error_max_turns", is_error=True, errors=["max turns"])
    command = fake_claude("".join(lines) + end, then="sys.exit(1)")
    pages, _, _, stopped = await make_cli_explorer(sandbox_settings, EXPLORE, command=command)(PLAN)
    assert stopped is None and len(pages) == 2


async def test_our_own_turn_count_stops_a_cli_that_goes_on(
    fake_claude: FakeClaude, sandbox_settings: Settings
) -> None:
    settings = sandbox_settings.model_copy(update={"max_explore_model_calls": 3})
    stream = "".join(RECORDED.splitlines(keepends=True)[:-1])  # no result: it would go on
    command = fake_claude(stream, then="time.sleep(60)")
    pages, calls, usage, stopped = await make_cli_explorer(settings, EXPLORE, command=command)(PLAN)
    assert stopped is None and len(usage) == 4  # stopped when the 4th turn began
    assert len(calls) == 3 and len(pages) == 1


@pytest.mark.parametrize(
    ("stream", "then", "message"),
    [
        (_event(type="result", is_error=True, result="Not logged in"), "", "Not logged in"),
        ("", "sys.exit('unknown option')", "exited 1: unknown option"),
        ("", "", "ended without a result"),
        (
            _event(
                type="system",
                subtype="init",
                mcp_servers=[{"name": "explore", "status": "failed"}],
            ),
            "time.sleep(60)",
            "did not start",
        ),
    ],
)
async def test_failures_say_what_failed(
    fake_claude: FakeClaude, sandbox_settings: Settings, stream: str, then: str, message: str
) -> None:
    explore = make_cli_explorer(sandbox_settings, EXPLORE, command=fake_claude(stream, then))
    _, _, _, stopped = await explore(PLAN)
    assert stopped is not None and message in stopped


async def test_a_silent_cli_times_out_and_the_pages_survive(
    fake_claude: FakeClaude, sandbox_settings: Settings
) -> None:
    settings = sandbox_settings.model_copy(update={"claude_cli_timeout_s": 2.0})
    stream = "".join(RECORDED.splitlines(keepends=True)[:-1])
    command = fake_claude(stream, then="time.sleep(60)")
    pages, _, _, stopped = await make_cli_explorer(settings, EXPLORE, command=command)(PLAN)
    assert stopped is not None and "no answer" in stopped
    assert len(pages) == 2


async def test_a_missing_cli(sandbox_settings: Settings) -> None:
    explore = make_cli_explorer(sandbox_settings, EXPLORE, command="/nowhere/claude")
    assert "install Claude Code" in str((await explore(PLAN))[3])


def test_several_calls_in_one_turn_and_a_refused_one() -> None:
    record = StreamRecord()
    for call_id in ("t1", "t2"):  # one event per content block, the same message id
        block = {"type": "tool_use", "id": call_id, "name": "mcp__explore__browser_click"}
        record.add({"type": "assistant", "message": {"id": "m1", "content": [block]}})
    results = [
        {"type": "tool_result", "tool_use_id": "t1", "content": "blocked: no", "is_error": True},
        {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "ok"}]},
    ]
    record.add({"type": "user", "message": {"content": results}})
    record.add({"type": "assistant", "message": {"id": "x", "model": "<synthetic>"}})
    assert len(record.turns) == 1 and len(record.turns["m1"].tool_calls) == 2
    assert [getattr(m, "status", None) for m in record.messages[1:]] == ["error", "success"]


async def test_the_node_uses_the_explorer_instead_of_a_browser_and_a_model(
    fake_claude: FakeClaude, sandbox_settings: Settings
) -> None:
    model, browser = fake_model(script_call(DRAFT)), FakeBrowser()
    node = make_automation_node(
        model,
        EXPLORE,
        WRITE,
        settings=sandbox_settings,
        tools_factory=browser,
        gate=ScriptedGate(PASSED),
        ollama=True,  # DRAFT is in the Ollama answer format
        explorer=make_cli_explorer(sandbox_settings, EXPLORE, command=fake_claude()),
    )
    update = await node(STATE)
    assert [s.path for s in update["scripts"]] == ["sc-1.spec.ts", "sc-2.spec.ts"]
    assert len(update["tool_calls"]) == 5
    assert browser.opened == 0  # the CLI's server has the browser
    assert len(model.calls) == 1  # the write call only


async def test_a_failed_exploration_ends_the_run_with_the_reason(
    sandbox_settings: Settings,
) -> None:
    node = make_automation_node(
        fake_model(),
        EXPLORE,
        get_prompt("automation_write_hosted").render(),
        settings=sandbox_settings,
        tools_factory=FakeBrowser(),
        gate=ScriptedGate(),
        explorer=make_cli_explorer(sandbox_settings, EXPLORE, command="/nowhere/claude"),
    )
    with pytest.raises(AutomationAgentError, match="install Claude Code"):
        await node(STATE)
