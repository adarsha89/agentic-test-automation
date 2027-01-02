"""SERVER_LLM_PROVIDER decides who explores; what was learnt stays in its workspace."""

import uuid
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import SecretStr, ValidationError

from agentic_qa.engine.config import WRITE_AGENT, EngineConfig
from agentic_qa.execution.runner import target_env
from agentic_qa.execution.throwaway import users_password
from agentic_qa_server.aws import Aws
from agentic_qa_server.isolation.protocol import JOB, MAX_IN, unpack
from agentic_qa_server.isolation.runner import IsolatedRunner
from agentic_qa_server.schemas import WorkspaceConfig
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.config import EXPLORE_MEMORY, engine_config
from agentic_qa_server.worker.files import WorkFolder
from agentic_qa_server.worker.html_report import secrets_of


@pytest.mark.parametrize(("provider", "used"), [("ollama", True), ("anthropic", False)])
def test_the_provider_picks_the_explorer(provider: Any, used: bool) -> None:
    settings = ServerSettings(
        database_url=SecretStr("postgresql://x"),
        llm_provider=provider,
        anthropic_api_key=SecretStr("k"),
    )
    config = engine_config(settings, WorkspaceConfig(), {}, run_id=uuid.uuid4())
    assert config.uses_explore_subgraph is used
    assert (config.explore_memory_file is not None) is used
    assert not config.uses_flat_tests  # off unless asked for
    flat = settings.model_copy(update={"flat_tests": True})
    config = engine_config(flat, WorkspaceConfig(), {}, run_id=uuid.uuid4())
    assert config.uses_flat_tests is used  # part of the subgraph


def test_the_writer_can_have_its_own_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVER_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("SERVER_CHAT_MODEL", "small")
    monkeypatch.setenv("SERVER_WRITE_LLM_PROVIDER", "")  # how Compose passes an unset one
    monkeypatch.setenv("SERVER_WRITE_CHAT_MODEL", "")
    url, key = SecretStr("postgresql://x"), SecretStr("k")
    settings = ServerSettings(database_url=url, anthropic_api_key=key)
    config = engine_config(settings, WorkspaceConfig(), {}, run_id=uuid.uuid4())
    assert config.model_for(WRITE_AGENT) == ("ollama", "small")
    monkeypatch.setenv("SERVER_WRITE_LLM_PROVIDER", "anthropic")
    with pytest.raises(ValidationError, match="both"):
        ServerSettings(database_url=url)
    monkeypatch.setenv("SERVER_WRITE_CHAT_MODEL", "claude-test")
    settings = ServerSettings(database_url=url, anthropic_api_key=key)
    config = engine_config(settings, WorkspaceConfig(), {}, run_id=uuid.uuid4())
    assert config.model_for(WRITE_AGENT) == ("anthropic", "claude-test")
    assert config.model_for("automation") == ("ollama", "small")
    monkeypatch.setenv("SERVER_LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError, match="needs SERVER_LLM_PROVIDER=ollama"):
        ServerSettings(database_url=url)


class Bucket:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.puts = 0

    async def size(self, key: str) -> int | None:
        return len(self.files[key]) if key in self.files else None

    async def get(self, key: str, _: int) -> bytes:
        return self.files[key]

    async def put(self, key: str, data: bytes, _: str) -> None:
        self.files[key] = data
        self.puts += 1


async def test_facts_reach_the_next_run_of_the_same_workspace_only() -> None:
    bucket, org, mine, other = Bucket(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    first, second, stranger = (
        WorkFolder(cast(Aws, bucket), org, w, uuid.uuid4()) for w in (mine, mine, other)
    )
    try:
        await first.restore_memory()  # nothing yet
        first.root.mkdir(parents=True, exist_ok=True)
        (first.root / EXPLORE_MEMORY).write_text("[1]")
        await first.save_memory()
        await second.restore_memory()
        await stranger.restore_memory()
        assert (second.root / EXPLORE_MEMORY).read_text() == "[1]"
        assert not (stranger.root / EXPLORE_MEMORY).exists()
        await second.save_memory()  # unchanged: not written again
        assert bucket.puts == 1
    finally:
        for folder in (first, second, stranger):
            folder.remove()


@pytest.mark.parametrize(("kind", "workers"), [("demo", 2), ("external", 1)])
def test_claude_can_use_it_and_only_the_demo_app_in_parallel(kind: str, workers: int) -> None:
    settings = ServerSettings(
        database_url=SecretStr("postgresql://x"),
        llm_provider="anthropic",
        anthropic_api_key=SecretStr("k"),
        explore_subgraph=True,
        explore_workers=2,
        flat_tests=True,
    )
    workspace = WorkspaceConfig()
    target = workspace.target.model_copy(update={"kind": kind, "base_url": "http://shop.test"})
    workspace = workspace.model_copy(update={"target": target})
    config = engine_config(settings, workspace, {}, run_id=uuid.uuid4())
    assert config.uses_explore_subgraph and config.explore_workers == workers
    assert not config.uses_flat_tests  # Ollama only


def test_the_demo_app_is_a_preset_and_reaches_the_runner_whole() -> None:
    """What a workspace saved before 2026-12-29 has, too: kind "demo" and the old name."""
    settings = ServerSettings(database_url=SecretStr("postgresql://x"), llm_provider="ollama")
    target = {"kind": "demo", "name": "ShopFlow", "demo_variant": "v2"}
    workspace = WorkspaceConfig.model_validate({"target": target})
    config = engine_config(settings, workspace, {}, run_id=uuid.uuid4())
    assert (config.target_app_name, config.target_ui_variant) == ("ShopFlow", "v2")
    assert config.target_throwaway and config.usernames["standard"] == "standard_user"
    assert "standard_user" not in secrets_of(config)  # public; the passwords are hidden
    assert users_password(config) in secrets_of(config)
    # the explorer reads the map on the server; the runner is not told about it
    assert config.uses_explore_subgraph and config.target_map_file is not None
    assert "Reset cart" in config.target_map_file.read_text("utf-8")

    runner = IsolatedRunner("http://launcher", "token", "run")
    assert runner._origins("run", config) == []  # no way out: the app is in the runner
    job = unpack(runner._archive("run", None, config), JOB, Path(), limit=MAX_IN)
    received = EngineConfig(llm_provider="ollama", chat_model="none", **job["config"])
    assert target_env(received) == target_env(config)
    assert received.target_map_file is None
    assert "E2E_BASE_URL" not in target_env(received)


@pytest.mark.parametrize("kind", ["demo", "external"])
def test_a_workspace_can_have_its_own_app_map(kind: str) -> None:
    settings = ServerSettings(database_url=SecretStr("postgresql://x"), llm_provider="ollama")
    target = {"kind": kind, "base_url": "https://shop.example.com"}
    own = {"name": "map.md", "text": 'Page home: /\n- link "Help"\n'}
    without = WorkspaceConfig.model_validate({"target": target})
    workspace = WorkspaceConfig.model_validate({"target": target, "app_map": own})
    config = engine_config(settings, workspace, {}, run_id=uuid.uuid4())
    assert config.app_map == 'Page home: /\n- link "Help"'
    # none given: the demo shop keeps its own, another app has none (and never the demo's)
    default = engine_config(settings, without, {}, run_id=uuid.uuid4()).app_map
    assert ("Reset cart" in default) if kind == "demo" else (default == "")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("map.pdf", "x"),
        ("../map.md", "x"),
        ("map.md", "  \n"),
        ("map.md", "a\x00b"),
        ("map.md", "x" * 20_001),
    ],
)
def test_an_app_map_that_is_refused(name: str, text: str) -> None:
    with pytest.raises(ValidationError):
        WorkspaceConfig.model_validate({"app_map": {"name": name, "text": text}})
