"""EngineConfig → ai-qe-core ModelConfig → chat model. Nothing calls the model until Step 3."""

from ai_qe_core.models import ModelConfig, make_chat_model
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from agentic_qa.config import get_settings
from agentic_qa.engine.config import EngineConfig
from agentic_qa.llm_cli import ClaudeCLIChatModel, cli_model
from agentic_qa.state import ModelUsage

# The client's default of 60 s was too short for the repository's files in one answer: three tries
# timed out and the run failed (SHOP-14, 2026-12-28)
HOSTED_TIMEOUT_S = 300.0


def chat_config(settings: EngineConfig, agent: str = "automation") -> ModelConfig:
    """The model `agent` calls (Settings.model_for). Default: the Automation Agent's, which is
    always APP_LLM_PROVIDER + APP_CHAT_MODEL."""
    provider, model = settings.model_for(agent)
    secret = {"openai": settings.openai_api_key, "anthropic": settings.anthropic_api_key}.get(
        provider
    )
    ollama = provider == "ollama"
    # Ollama (ollama-fixes 1.2): a slow local call gets APP_REQUEST_TIMEOUT_S
    return ModelConfig(
        model=model,
        provider=provider,
        base_url=(settings.ollama_base_url or None) if ollama else None,
        api_key=secret.get_secret_value() if secret else None,  # the only unwrap
        temperature=settings.temperature,
        timeout_s=settings.request_timeout_s if ollama else HOSTED_TIMEOUT_S,
    )


def get_chat_model(
    settings: EngineConfig | None = None, agent: str = "automation", *, tools: bool = False
) -> BaseChatModel:
    """tools=True: for a LangChain agent that calls tools, so it is never the claude CLI, which
    runs its own loop and returns text (llm_cli). The workflow's explore step doesn't need it:
    with USE_CLAUDE_CLI_MODEL it runs through agents/explore_cli.py."""
    s = settings or get_settings()
    if s.use_claude_cli_model and not tools:
        return ClaudeCLIChatModel(model=cli_model(s, agent), timeout_s=s.claude_cli_timeout_s)
    model = make_chat_model(chat_config(s, agent))
    if isinstance(model, ChatOllama):
        # Ollama only (ollama-fixes 1.1): its default context is small and it truncates
        # silently: a long DOM snapshot (Step 6) would push the instructions out.
        limits = {"num_ctx": s.ollama_num_ctx, "num_predict": s.ollama_num_predict}
        model = model.model_copy(update=limits)
    elif s.model_for(agent)[0] == "anthropic":
        # The shared factory always passes `temperature`, but current Claude models reject
        # sampling parameters with a 400 (and every model does from API version 2026-10-21).
        # None = not sent; the model's default sampling applies.
        model = model.model_copy(update={"temperature": None})
    return model


# Ollama only (ollama-fixes 1.8). Qwen's tool-call token. In a tool-free structured call,
# qwen2.5 on Ollama sometimes emits it after a COMPLETE JSON answer and repeats it until
# Ollama aborts ("token repeat limit reached"): seen on automation_write v2, 2026-12-08.
# Stopping there keeps the valid JSON.
OLLAMA_STRUCTURED_STOP = ("<tool_call>",)


def for_structured_output(model: BaseChatModel) -> BaseChatModel:
    """The model to use for a structured call WITHOUT tools. Never for a tool-calling
    agent: there the token is how the model calls a tool."""
    if isinstance(model, ChatOllama):
        stop = [*(model.stop or []), *OLLAMA_STRUCTURED_STOP]
        return model.model_copy(update={"stop": stop})
    return model


RETRY_TEMPERATURE = 0.4  # at temperature 0 the same request gives the same bad answer


def warmer(model: BaseChatModel) -> BaseChatModel:
    """For asking again. Ollama models only: current Claude models reject a temperature."""
    if isinstance(model, (ChatAnthropic, ChatOpenAI)):
        return model
    return model.model_copy(update={"temperature": RETRY_TEMPERATURE})


def _with_answer_limit(model: BaseChatModel, limit: int | None) -> BaseChatModel:
    if isinstance(model, ChatOllama) and limit is not None:
        return model.model_copy(update={"num_predict": limit})
    return model


def for_writing(model: BaseChatModel, settings: EngineConfig) -> BaseChatModel:
    """The model that writes the tests or the repo's files, with its own answer limit (Ollama
    only)."""
    return _with_answer_limit(model, settings.ollama_write_num_predict)


def for_planning(model: BaseChatModel, settings: EngineConfig) -> BaseChatModel:
    """The same for the test plan and the change plan (D124)."""
    return _with_answer_limit(model, settings.ollama_plan_num_predict)


def usage_from(raw: AIMessage, *, node: str, prompt_version: str) -> ModelUsage:
    """Usage metadata of one model answer -> ModelUsage (None where the provider is silent)."""
    u = raw.usage_metadata  # None if the provider sent nothing
    details = (u.get("input_token_details") if u else None) or {}
    load_ns = raw.response_metadata.get("load_duration")  # Ollama only, nanoseconds
    return ModelUsage(
        node=node,
        prompt_version=prompt_version,
        input_tokens=u["input_tokens"] if u else 0,
        output_tokens=u["output_tokens"] if u else 0,
        # langchain-ollama 1.2.0 never fills cache_read: the ollama client 0.6.5 drops the
        # server's prompt_eval_cached_count. None means "not reported", not "no cache hit".
        cached_input_tokens=details.get("cache_read"),
        load_ms=load_ns // 1_000_000 if isinstance(load_ns, int) else None,
    )
