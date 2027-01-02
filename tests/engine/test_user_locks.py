"""Scenarios explored at the same time never share a test user."""

import asyncio
import json

import pytest
from langchain_core.messages import ToolMessage
from pydantic import HttpUrl, SecretStr

from agentic_qa.agents.explore_and_enhance_scenarios import LoginMiddleware, scenario_message
from agentic_qa.agents.orchestrator_worker import make_explore_scenarios_node
from agentic_qa.config import Settings
from agentic_qa.engine import user_locks
from agentic_qa.engine.config import PROJECT_ROOT, EngineConfig, TargetUser
from agentic_qa.engine.user_locks import reserved_user
from tests.agents.test_automation import PLAN, STATE
from tests.agents.test_explore_and_enhance_scenarios import EXPLORE
from tests.agents.test_orchestrator_worker import ByScenario
from tests.fakes import TwoPages


def user(name: str, *, parallel: bool = False) -> TargetUser:
    return TargetUser(name=name, username=f"{name}@x", password=SecretStr("pw"), parallel=parallel)


FIRST, LOCKED = user("first"), user("locked")
SECOND, THIRD = user("second", parallel=True), user("third", parallel=True)


def config(*users: TargetUser, workers: int = 4) -> EngineConfig:
    return EngineConfig(
        llm_provider="ollama", chat_model="m", target_users=users, explore_workers=workers
    )


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(user_locks, "POLL_S", 0.001)
    monkeypatch.setattr(user_locks, "_in_use", set())


@pytest.mark.parametrize(
    ("users", "workers", "at_once"),
    [
        ((FIRST, LOCKED), 4, 1),  # a user that is not marked is not a second login
        ((FIRST, LOCKED, SECOND, THIRD), 4, 3),
        ((FIRST, SECOND, THIRD), 2, 2),  # the setting is still the most
        ((), 3, 3),  # no login: nothing to share
    ],
)
def test_no_more_workers_than_users(
    users: tuple[TargetUser, ...], workers: int, at_once: int
) -> None:
    assert config(*users, workers=workers).explore_at_once == at_once


async def test_a_user_is_taken_once_and_given_back_after_an_error() -> None:
    settings = config(FIRST, LOCKED, SECOND)
    async with reserved_user(settings) as a, reserved_user(settings) as b:
        assert (a, b) == (FIRST, SECOND)
        with pytest.raises(TimeoutError):  # a third one waits: also when it is another run's
            async with asyncio.timeout(0.05), reserved_user(settings.model_copy()):
                pass
        elsewhere = settings.model_copy(update={"target_base_url": HttpUrl("http://other.test")})
        async with reserved_user(elsewhere) as c:
            assert c == FIRST  # another app's user
    with pytest.raises(RuntimeError, match="browser"):
        async with reserved_user(settings):
            raise RuntimeError("browser")
    assert not user_locks._in_use


async def test_who_waits_gets_the_user_that_becomes_free() -> None:
    settings, got = config(FIRST), []

    async def work(n: int) -> None:
        async with reserved_user(settings, n):
            got.append(n)
            assert len(user_locks._in_use) == 1
            await asyncio.sleep(0.005)

    async with asyncio.timeout(5):
        await asyncio.gather(*(work(n) for n in range(4)))
    assert sorted(got) == [0, 1, 2, 3]


def test_a_worker_is_told_of_its_own_user_only() -> None:
    own = config(FIRST, LOCKED, SECOND, THIRD).as_user(SECOND)
    message = scenario_message(PLAN.scenarios[0], own)
    assert "Login that works: username second@x, password {{secret:second}}." in message
    assert "locked@x" in message  # for a refused login
    assert "first@x" not in message and "third@x" not in message
    assert list(own.typed_secrets()) == ["{{secret:second}}", "{{secret:locked}}"]


@pytest.mark.parametrize(
    ("name", "args", "blocked"),
    [
        ("browser_type", {"target": "e1", "text": "first@x"}, True),
        ("browser_fill_form", {"fields": [{"name": "User", "value": " first@x "}]}, True),
        ("browser_type", {"target": "e1", "text": "second@x"}, False),
        ("browser_type", {"target": "e1", "text": "mail to first@x"}, False),
    ],
)
async def test_another_workers_user_is_never_typed(
    name: str, args: dict[str, object], blocked: bool
) -> None:
    from types import SimpleNamespace
    from typing import Any, cast

    reached = []

    async def handler(_: object) -> ToolMessage:
        reached.append(name)
        return ToolMessage("ok", tool_call_id="1", name=name)

    login = LoginMiddleware(cast(Any, None), "Use yours.", frozenset({"first@x"}))
    request = SimpleNamespace(tool_call={"name": name, "args": args, "id": "1"})
    result = await login.awrap_tool_call(request, handler)
    assert bool(reached) is not blocked
    assert (result.status == "error") is blocked
    assert ("Use yours." in str(result.content)) is blocked


@pytest.mark.parametrize(("users", "most"), [((FIRST, LOCKED), 1), ((FIRST, LOCKED, SECOND), 2)])
async def test_the_node_gives_each_browser_its_own_user(
    sandbox_settings: Settings, users: tuple[TargetUser, ...], most: int
) -> None:
    settings = sandbox_settings.model_copy(update={"target_users": users, "explore_workers": 4})
    open_now: list[str] = []
    seen: list[tuple[str, ...]] = []

    class Browser(TwoPages):
        def __call__(self, text: str, own: EngineConfig) -> object:  # type: ignore[override]
            self.name = own.target_users[0].name
            return self.block(self.name)

        def block(self, name: str) -> object:
            from contextlib import asynccontextmanager

            @asynccontextmanager
            async def opened():  # type: ignore[no-untyped-def]
                open_now.append(name)
                seen.append(tuple(open_now))
                await asyncio.sleep(0.02)
                try:
                    yield self.tools()
                finally:
                    open_now.remove(name)

            return opened()

    node = make_explore_scenarios_node(
        ByScenario(messages=iter([])),
        EXPLORE,
        settings=settings,
        tools_factory=Browser(),  # type: ignore[arg-type]
    )
    update = await node(STATE)
    assert max(len(s) for s in seen) == most
    assert all(len(set(s)) == len(s) for s in seen)
    assert not user_locks._in_use
    assert (" users=first,second" in update["events"][0].detail) is (most == 2)


def test_the_demo_app_has_its_automation_users() -> None:
    values = json.loads((PROJECT_ROOT / "target_app" / "target.json").read_text("utf-8"))
    demo = EngineConfig(llm_provider="ollama", chat_model="m", explore_workers=4, **values)
    names = [u.username for u in demo.parallel_users]
    assert names == ["standard_user", *(f"automation_user_{n:02d}" for n in range(1, 11))]
    assert "locked_out_user" in demo.usernames.values() and demo.explore_at_once == 4
