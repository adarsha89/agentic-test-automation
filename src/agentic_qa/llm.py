"""Settings → ai-qe-core ModelConfig → chat model. Nothing calls the model until Step 3."""

from ai_qe_core.models import ModelConfig, make_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama

from agentic_qa.config import Settings, get_settings
from agentic_qa.state import ModelUsage


def chat_config(settings: Settings) -> ModelConfig:
    secret = {"openai": settings.openai_api_key, "anthropic": settings.anthropic_api_key}.get(
        settings.llm_provider
    )
    return ModelConfig(
        model=settings.chat_model,
        provider=settings.llm_provider,
        base_url=settings.ollama_base_url if settings.llm_provider == "ollama" else None,
        api_key=secret.get_secret_value() if secret else None,  # the only unwrap
        temperature=settings.temperature,
        timeout_s=settings.request_timeout_s,
    )


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    model = make_chat_model(chat_config(s))
    if isinstance(model, ChatOllama):
        # Ollama's default context is small and it truncates silently: a long DOM snapshot
        # (Step 6) would push the instructions out of the window.
        model = model.model_copy(update={"num_ctx": s.ollama_num_ctx})
    elif s.llm_provider == "anthropic":
        # The shared factory always passes `temperature`, but current Claude models reject
        # sampling parameters with a 400 (and every model does from API version 2026-10-21).
        # None = not sent; the model's default sampling applies.
        model = model.model_copy(update={"temperature": None})
    return model


# Qwen's tool-call token. In a tool-free structured call, qwen2.5 on Ollama sometimes emits
# it after a COMPLETE JSON answer and repeats it until Ollama aborts ("token repeat limit
# reached"): seen on automation_write v2, 2026-12-08. Stopping there keeps the valid JSON.
OLLAMA_STRUCTURED_STOP = ("<tool_call>",)


def for_structured_output(model: BaseChatModel) -> BaseChatModel:
    """The model to use for a structured call WITHOUT tools. Never for a tool-calling
    agent: there the token is how the model calls a tool."""
    if isinstance(model, ChatOllama):
        stop = [*(model.stop or []), *OLLAMA_STRUCTURED_STOP]
        return model.model_copy(update={"stop": stop})
    return model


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
