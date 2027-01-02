"""Claude's own API: the requests langchain-anthropic really sends, to a fake server."""

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2 as httpx
import pytest
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, SecretStr

from agentic_qa.agents.automation import OneToolCallPerTurn
from agentic_qa.agents.explore_and_enhance_scenarios import FewCallsLeftMiddleware
from agentic_qa.cost import cache_tokens, cost_usd
from agentic_qa.engine.config import EngineConfig
from agentic_qa.llm import ThinkingClaude, get_chat_model, prompt_caching, usage_from, warmer


class Answer(BaseModel):
    """A test's structured answer."""

    text: str


CALL = {"type": "tool_use", "id": "t1", "name": "Answer", "input": {"text": "hi"}}
LOOK = {"type": "tool_use", "id": "t0", "name": "look", "input": {}}
THOUGHT = {"type": "thinking", "thinking": "", "signature": "signed"}
SAID = {"type": "text", "text": "hi"}


def settings(model: str) -> EngineConfig:
    return EngineConfig(
        llm_provider="anthropic", chat_model=model, anthropic_api_key=SecretStr("sk-test")
    )


class Api:
    """Refuses what Claude 5.5 and later refuse; else gives the next answer."""

    def __init__(self, *answers: list[dict[str, Any]]) -> None:
        self.answers = list(answers)
        self.sent: list[dict[str, Any]] = []
        self.betas: list[str | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.sent.append(body)
        self.betas.append(request.headers.get("anthropic-beta"))
        forced = body.get("tool_choice", {}).get("type") in ("any", "tool")
        if "sonnet-4" not in body["model"] and (forced or "temperature" in body):
            error = {"type": "invalid_request_error", "message": "not supported"}
            return httpx.Response(400, json={"type": "error", "error": error})
        content = self.answers.pop(0)
        calls = any(b["type"] == "tool_use" for b in content)
        return httpx.Response(
            200,
            json={
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": "tool_use" if calls else "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_read_input_tokens": 80,
                    "cache_creation_input_tokens": 20,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 20,
                        "ephemeral_1h_input_tokens": 0,
                    },
                },
            },
        )


@pytest.fixture
def connect() -> Callable[[str, Api], BaseChatModel]:
    def connected(name: str, api: Api) -> BaseChatModel:
        model = get_chat_model(settings(name))
        transport = httpx.MockTransport(api)
        model.__dict__["_client"] = anthropic.Anthropic(
            api_key="sk-test", http_client=httpx.Client(transport=transport), timeout=300
        )
        model.__dict__["_async_client"] = anthropic.AsyncAnthropic(
            api_key="sk-test", http_client=httpx.AsyncClient(transport=transport), timeout=300
        )
        return model

    return connected


Connect = Callable[[str, Api], BaseChatModel]
NEW = "claude-sonnet-5-6"


@pytest.mark.parametrize("name", [NEW, "claude-sonnet-5-5", "claude-opus-5-6", "claude-haiku-5-5"])
def test_a_new_claude_is_asked_for_the_tool_not_forced(connect: Connect, name: str) -> None:
    api = Api([THOUGHT, CALL])
    model = connect(name, api)
    found = model.with_structured_output(Answer, include_raw=True).invoke("say hi")
    assert isinstance(found, dict)
    assert found["parsed"] == Answer(text="hi") and found["parsing_error"] is None
    [sent] = api.sent
    assert "tool_choice" not in sent and sent["max_tokens"] == 32_000
    assert sent["thinking"]["type"] == "adaptive"
    assert sent["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert api.betas == ["thinking-binding-controls-2026-08-01"]
    assert "calling the Answer tool" in json.dumps(sent["messages"])
    assert warmer(model) is model  # asking again must not add a temperature


def test_an_answer_without_the_tool_is_a_parsing_error(connect: Connect) -> None:
    api = Api([SAID])
    structured = connect(NEW, api).with_structured_output(Answer, include_raw=True)
    found = structured.invoke([HumanMessage("say hi")])
    assert isinstance(found, dict)
    assert found["parsed"] is None and found["raw"].content
    assert "no call of the Answer tool" in str(found["parsing_error"])


def test_an_invalid_answer_is_a_parsing_error(connect: Connect) -> None:
    api = Api([{**CALL, "input": {"wrong": 1}}])
    found = connect(NEW, api).with_structured_output(Answer, include_raw=True).invoke("say hi")
    assert isinstance(found, dict)
    assert found["parsed"] is None and found["parsing_error"] is not None


def test_sonnet_4_6_is_still_forced(connect: Connect) -> None:
    api = Api([CALL])
    model = connect("claude-sonnet-4-6", api)
    assert isinstance(model, ChatAnthropic) and not isinstance(model, ThinkingClaude)
    found = model.with_structured_output(Answer, include_raw=True).invoke("say hi")
    assert isinstance(found, dict) and found["parsed"] == Answer(text="hi")
    assert api.sent[0]["tool_choice"]["name"] == "Answer" and "thinking" not in api.sent[0]


@pytest.mark.parametrize("name", [NEW, "claude-sonnet-4-6"])
async def test_an_agent_caches_what_it_sends_again(connect: Connect, name: str) -> None:
    @tool
    def look() -> str:
        """Look at the page."""
        return "a page"

    api = Api([THOUGHT, LOOK] if name == NEW else [LOOK], [CALL])
    agent: Any = create_agent(
        connect(name, api),
        [look],
        system_prompt="You test apps.",
        response_format=ToolStrategy(Answer),
        # the note is in the second request only, as when exploring is nearly out of calls
        middleware=[FewCallsLeftMiddleware(1), prompt_caching(), OneToolCallPerTurn()],
    )
    done = await agent.ainvoke({"messages": [HumanMessage("go")]})
    assert done["structured_response"] == Answer(text="hi")
    first, second = api.sent
    for sent in (first, second):
        assert sent["cache_control"]["type"] == "ephemeral"
        assert sent["system"][-1]["cache_control"]["type"] == "ephemeral"
        # Claude takes at most 4; the one above counts
        assert json.dumps(sent).count('"cache_control"') <= 4
    assert (first["system"], first["tools"]) == (second["system"], second["tools"])
    if name == NEW:  # its thinking goes back as it came
        assert THOUGHT["signature"] in json.dumps(second["messages"])


def test_cached_tokens_are_counted_once_and_have_their_own_price(connect: Connect) -> None:
    raw = connect(NEW, Api([SAID])).invoke("say hi")
    usage = usage_from(raw, node="n", prompt_version="p@v1")
    assert (usage.input_tokens, usage.cached_input_tokens, usage.cache_write_tokens) == (
        110,
        80,
        20,
    )
    priced = EngineConfig(
        llm_provider="ollama",
        chat_model="m",
        price_input_per_mtok=2,
        price_output_per_mtok=10,
        price_cache_read_per_mtok=0.1,
        price_cache_write_per_mtok=2.5,
    )
    m = 1_000_000
    cost = cost_usd(priced, tokens_in=4 * m, tokens_out=m, cache_read=2 * m, cache_written=m)
    assert cost == pytest.approx(2 + 0.2 + 2.5 + 10)
    no_cache_price = priced.model_copy(
        update={"price_cache_read_per_mtok": None, "price_cache_write_per_mtok": None}
    )
    assert cost_usd(no_cache_price, tokens_in=m, tokens_out=0, cache_read=m) == pytest.approx(2)
    assert cache_tokens(None) == (None, None)
