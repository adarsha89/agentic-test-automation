from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from agentic_qa.config import Settings
from agentic_qa.engine.config import EngineConfig
from agentic_qa.knowledge.chroma import embedding_id, embeddings_for
from agentic_qa.llm import chat_config, for_writing, get_chat_model, usage_from, warmer


def test_default_builds_ollama_without_network() -> None:
    # Building a ChatOllama doesn't contact the server: runs under --disable-socket.
    model = get_chat_model(Settings())
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen2.5:14b-instruct"
    assert model.num_ctx == 16_384
    assert model.temperature == 0.0


def test_num_ctx_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_OLLAMA_NUM_CTX", "8192")
    model = get_chat_model(Settings())
    assert isinstance(model, ChatOllama)
    assert model.num_ctx == 8192


def test_ollama_config_has_base_url_and_no_key() -> None:
    cfg = chat_config(Settings())
    assert cfg.provider == "ollama"
    assert cfg.base_url == "http://localhost:11434"
    assert cfg.api_key is None


def test_api_key_never_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    cfg = chat_config(Settings())
    assert cfg.api_key == "sk-secret-value"
    assert cfg.base_url is None
    assert "sk-secret-value" not in repr(cfg)


def test_anthropic_builds_chat_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_anthropic")  # optional provider (D11)
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert isinstance(get_chat_model(Settings()), ChatAnthropic)


def test_each_agent_gets_its_own_model(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_anthropic")
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("USE_OLLAMA_MODEL", "true")
    monkeypatch.setenv("APP_OLLAMA_CHAT_MODEL_WHEN_MOSTLY_OLLAMA_IS_USED", "llama3.1:8b")
    s = Settings()
    assert isinstance(get_chat_model(s, "automation"), ChatAnthropic)
    for agent in ("requirement", "test_design", "failure_analysis", "self_healing"):
        model = get_chat_model(s, agent)
        assert isinstance(model, ChatOllama) and model.model == "llama3.1:8b"


def test_a_hosted_model_has_its_own_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # 60 s was too short for the repository's files (SHOP-14, 2026-12-28)
    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    model = get_chat_model(Settings())
    assert isinstance(model, ChatAnthropic) and model.default_request_timeout == 300.0


# ---- Bedrock (AWS plan) ------------------------------------------------------------------


class Answer(BaseModel):
    """A test's structured answer."""

    text: str


def bedrock(model: str) -> EngineConfig:
    return EngineConfig(llm_provider="bedrock", chat_model=model, bedrock_region="ap-south-1")


@pytest.fixture
def aws_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """Throwaway credentials: building a client must not look for real ones."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


class Converse:
    """The Bedrock client: keeps the request, gives a fixed answer."""

    def __init__(self, content: list[dict[str, Any]]) -> None:
        self.content = content
        self.sent: dict[str, Any] = {}

    def converse(self, **request: Any) -> dict[str, Any]:
        self.sent = request
        return {
            "output": {"message": {"role": "assistant", "content": self.content}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 7, "outputTokens": 3, "totalTokens": 10},
            "metrics": {"latencyMs": 1},
            "ResponseMetadata": {"HTTPHeaders": {}},
        }


CALL = {"toolUse": {"toolUseId": "t1", "name": "Answer", "input": {"text": "hi"}}}


@pytest.mark.usefixtures("aws_login")
def test_claude_on_bedrock_gets_no_temperature_and_no_forced_tool() -> None:
    client = Converse([CALL])
    model = get_chat_model(bedrock("in.anthropic.claude-sonnet-5-6")).model_copy(
        update={"client": client, "disable_streaming": True}
    )
    with pytest.warns(UserWarning, match="forced tool"):
        structured = model.with_structured_output(Answer, include_raw=True)
    found = structured.invoke("say hi")
    assert isinstance(found, dict)
    assert found["parsed"] == Answer(text="hi")
    assert "temperature" not in client.sent.get("inferenceConfig", {})
    assert client.sent["inferenceConfig"]["maxTokens"] == 16_000
    assert "toolChoice" not in client.sent["toolConfig"]
    assert warmer(model) is model  # asking again must not add a temperature


@pytest.mark.usefixtures("aws_login")
def test_claude_on_bedrock_that_calls_no_tool_is_a_parsing_error() -> None:
    client = Converse([{"text": "hi"}])
    model = get_chat_model(bedrock("in.anthropic.claude-sonnet-5-6")).model_copy(
        update={"client": client, "disable_streaming": True}
    )
    with pytest.warns(UserWarning, match="forced tool"):
        structured = model.with_structured_output(Answer, include_raw=True)
    found = structured.invoke("say hi")
    assert isinstance(found, dict)
    assert found["parsed"] is None and found["parsing_error"] is not None


@pytest.mark.usefixtures("aws_login")
def test_an_open_model_on_bedrock_keeps_its_temperature() -> None:
    client = Converse([{"text": "hi"}])
    model = get_chat_model(bedrock("openai.gpt-oss-120b-1:0")).model_copy(
        update={"client": client, "disable_streaming": True}
    )
    model.invoke("say hi")
    assert client.sent["inferenceConfig"]["temperature"] == 0.0
    assert "thinking" not in (client.sent.get("additionalModelRequestFields") or {})
    assert warmer(model).temperature == 0.4  # type: ignore[attr-defined]


def test_bedrock_needs_no_api_key_but_hosted_providers_still_do() -> None:
    assert bedrock("m").model_for("automation") == ("bedrock", "m")
    with pytest.raises(ValueError, match="requires its API key"):
        EngineConfig(llm_provider="anthropic", chat_model="m")


@pytest.mark.usefixtures("aws_login")
def test_bedrock_embeddings_keep_their_provider_in_the_index() -> None:
    name = "bedrock:amazon.titan-embed-text-v2:0"
    assert embedding_id(name) == name
    assert (
        EngineConfig(
            llm_provider="ollama", chat_model="m", knowledge_embedding_model=name
        ).knowledge_embedding_id
        == name
    )
    made = embeddings_for(name, bedrock("m"))
    assert made.model_id == "amazon.titan-embed-text-v2:0"  # type: ignore[attr-defined]


# ---- usage_from (Step 3) ----------------------------------------------------------------


def test_usage_from_hosted_provider_with_cache_read() -> None:
    raw = AIMessage(
        "",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 50,
            "total_tokens": 1050,
            "input_token_details": {"cache_read": 900},
        },
    )
    usage = usage_from(raw, node="requirement", prompt_version="p@v1")
    assert (usage.input_tokens, usage.output_tokens, usage.cached_input_tokens) == (1000, 50, 900)
    assert usage.load_ms is None


def test_usage_from_ollama_shape() -> None:
    # What ChatOllama 1.2.0 really returns: no input_token_details, load_duration in ns.
    raw = AIMessage(
        "",
        usage_metadata={"input_tokens": 357, "output_tokens": 80, "total_tokens": 437},
        response_metadata={"load_duration": 9_681_000_000},
    )
    usage = usage_from(raw, node="requirement", prompt_version="p@v1")
    assert usage.cached_input_tokens is None  # not reported, NOT 0
    assert usage.load_ms == 9681


def test_usage_from_without_metadata() -> None:
    usage = usage_from(AIMessage("x"), node="n", prompt_version="p@v1")
    assert (usage.input_tokens, usage.output_tokens, usage.cached_input_tokens) == (0, 0, None)


def test_default_timeout_fits_a_local_14b_model() -> None:
    assert chat_config(Settings()).timeout_s == 120.0


def test_structured_calls_stop_at_the_tool_call_token_on_ollama_only() -> None:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from agentic_qa.llm import OLLAMA_STRUCTURED_STOP, for_structured_output

    ollama = get_chat_model(Settings(llm_provider="ollama"))
    structured = for_structured_output(ollama)
    assert isinstance(structured, ChatOllama)
    assert structured.stop == list(OLLAMA_STRUCTURED_STOP)
    assert getattr(ollama, "stop", None) is None  # the tool-calling model is unchanged
    other = FakeListChatModel(responses=["x"])
    assert for_structured_output(other) is other


@pytest.mark.parametrize("name", ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"])
def test_anthropic_sends_no_temperature(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    # Current Claude models answer 400 to sampling parameters; none may reach the request.
    pytest.importorskip("langchain_anthropic")
    from langchain_core.messages import HumanMessage

    monkeypatch.setenv("APP_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("APP_CHAT_MODEL", name)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    model = get_chat_model(Settings(temperature=0.0))
    payload = model._get_request_payload([HumanMessage("hi")])  # type: ignore[attr-defined]
    assert payload["model"] == name
    assert "temperature" not in payload
    assert "top_p" not in payload and "top_k" not in payload


def test_ollama_keeps_temperature() -> None:
    model = get_chat_model(Settings(llm_provider="ollama", temperature=0.0))
    assert model.temperature == 0.0  # type: ignore[attr-defined]


def test_the_writer_may_answer_longer() -> None:
    config = EngineConfig(llm_provider="ollama", chat_model="m", ollama_num_predict=4000)
    model = get_chat_model(config)
    assert for_writing(model, config) is model  # not set: the same limit
    longer = for_writing(model, config.model_copy(update={"ollama_write_num_predict": 6000}))
    assert isinstance(model, ChatOllama) and isinstance(longer, ChatOllama)
    assert (model.num_predict, longer.num_predict) == (4000, 6000)
