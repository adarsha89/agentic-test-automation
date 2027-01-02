"""USE_CLAUDE_CLI_MODEL (llm_cli): the `claude -p` subprocess is faked; no CLI, no network.
tests/data/claude_cli_structured.json: a real answer of Claude Code 2.1.345 (2026-12-11),
trimmed to the fields the wrapper reads."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agentic_qa.config import Settings
from agentic_qa.llm import get_chat_model, usage_from
from agentic_qa.llm_cli import ClaudeCLIChatModel, ClaudeCLIError, transcript

RECORDED = json.loads((Path(__file__).parent / "data" / "claude_cli_structured.json").read_text())


class Word(BaseModel):
    word: str


class FakeCLI:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.calls: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append({"argv": argv, **kwargs})
        return subprocess.CompletedProcess(argv, self.returncode, self.stdout, self.stderr)


def _fake(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> FakeCLI:
    fake = FakeCLI(**kwargs)
    monkeypatch.setattr("agentic_qa.llm_cli.subprocess.run", fake)
    return fake


MESSAGES = [SystemMessage("You answer as JSON."), HumanMessage("Say the word ok.")]


def test_a_structured_call_returns_raw_parsed_and_no_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake(monkeypatch, stdout=json.dumps(RECORDED))
    model = ClaudeCLIChatModel(model="claude-sonnet-5-5")
    out = model.with_structured_output(Word, include_raw=True).invoke(MESSAGES)
    assert out["parsed"] == Word(word="ok") and out["parsing_error"] is None
    (call,) = fake.calls
    argv = call["argv"]
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--tools") + 1] == ""  # the CLI may use no tool
    assert "--no-session-persistence" in argv
    assert "--strict-mcp-config" in argv and "--mcp-config" not in argv  # no MCP server
    assert "--disable-slash-commands" in argv  # no skills
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert argv[argv.index("--system-prompt") + 1] == "You answer as JSON."
    assert json.loads(argv[argv.index("--json-schema") + 1]) == Word.model_json_schema()
    assert call["input"] == "Say the word ok."
    assert Path(call["cwd"]).name.startswith("claude-cli-")  # no project instructions
    # usage reaches the report like any model's
    usage = usage_from(out["raw"], node="requirement", prompt_version="v1")
    assert (usage.input_tokens, usage.output_tokens, usage.cached_input_tokens) == (
        2 + 49_520,
        52,
        49_520,
    )


def test_the_cli_never_gets_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("SOME_OTHER_VARIABLE", "kept")
    fake = _fake(monkeypatch, stdout=json.dumps(RECORDED))
    ClaudeCLIChatModel().invoke(MESSAGES)
    (call,) = fake.calls
    assert "ANTHROPIC_API_KEY" not in call["env"]
    assert call["env"]["SOME_OTHER_VARIABLE"] == "kept"  # PATH, HOME, … too
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test"  # this process keeps it


def test_a_bad_answer_is_a_parsing_error_not_an_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake(monkeypatch, stdout=json.dumps({**RECORDED, "structured_output": {"wrong": 1}}))
    structured = ClaudeCLIChatModel().with_structured_output(Word, include_raw=True)
    out = structured.invoke(MESSAGES)
    assert out["parsed"] is None and isinstance(out["parsing_error"], ValidationError)
    with pytest.raises(ValidationError):
        ClaudeCLIChatModel().with_structured_output(Word).invoke(MESSAGES)


def test_without_structured_output_the_text_is_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, stdout=json.dumps({**RECORDED, "structured_output": None}))
    assert ClaudeCLIChatModel().with_structured_output(Word).invoke(MESSAGES) == Word(word="ok")


def test_a_plain_call_is_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, stdout=json.dumps({**RECORDED, "result": "ok"}))
    answer = ClaudeCLIChatModel().invoke(MESSAGES)
    assert isinstance(answer, AIMessage) and answer.text == "ok"
    argv = fake.calls[0]["argv"]
    assert "--json-schema" not in argv and "--model" not in argv  # the CLI's default model


@pytest.mark.parametrize(
    ("fake", "message"),
    [
        ({"returncode": 1, "stderr": "Not logged in"}, "exited 1: Not logged in"),
        ({"stdout": "oops"}, "printed no JSON"),
        ({"stdout": json.dumps({"is_error": True, "result": "overloaded"})}, "overloaded"),
    ],
)
def test_cli_failures_say_what_failed(
    monkeypatch: pytest.MonkeyPatch, fake: dict[str, Any], message: str
) -> None:
    _fake(monkeypatch, **fake)
    with pytest.raises(ClaudeCLIError, match=message):
        ClaudeCLIChatModel().invoke(MESSAGES)


def test_a_missing_cli_or_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*_: Any, **__: Any) -> Any:
        raise FileNotFoundError("claude")

    def slow(argv: list[str], **_: Any) -> Any:
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr("agentic_qa.llm_cli.subprocess.run", missing)
    with pytest.raises(ClaudeCLIError, match="install Claude Code"):
        ClaudeCLIChatModel().invoke(MESSAGES)
    monkeypatch.setattr("agentic_qa.llm_cli.subprocess.run", slow)
    with pytest.raises(ClaudeCLIError, match="timed out"):
        ClaudeCLIChatModel(timeout_s=1).invoke(MESSAGES)


def test_a_retry_conversation_keeps_each_role() -> None:
    system, text = transcript(
        [SystemMessage("sys"), HumanMessage("task"), AIMessage("{}"), HumanMessage("fix it")]
    )
    assert system == "sys"
    assert text == "[human]\ntask\n\n[ai]\n{}\n\n[human]\nfix it"


def test_every_agent_uses_the_cli_but_a_langchain_tool_agent_never_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langchain_anthropic")
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("USE_CLAUDE_CLI_MODEL", "true")
    s = Settings()
    for agent in ("requirement", "test_design", "automation", "failure_analysis", "self_healing"):
        model = get_chat_model(s, agent)
        assert isinstance(model, ClaudeCLIChatModel) and model.model == "claude-sonnet-5-5"
    assert isinstance(get_chat_model(s, "automation", tools=True), ChatAnthropic)


def test_the_cli_switch_needs_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    assert Settings(use_claude_cli_model=True).anthropic_api_key is None  # every agent: CLI (D97)
    with pytest.raises(ValidationError, match="requires its API key"):
        Settings()


def test_with_ollama_the_cli_uses_its_default_model() -> None:
    model = get_chat_model(Settings(use_claude_cli_model=True))
    assert isinstance(model, ClaudeCLIChatModel) and model.model is None


def test_cli_and_ollama_switches_are_exclusive() -> None:
    with pytest.raises(ValidationError, match="can't both be true"):
        Settings(
            use_claude_cli_model=True,
            use_ollama_model=True,
            ollama_chat_model_when_mostly_ollama_is_used="llama3.1:8b",
        )
