"""EngineConfig → ai-qe-core ModelConfig → chat model. Nothing calls the model until Step 3."""

import re
from operator import itemgetter
from typing import Any

from ai_qe_core.models import ModelConfig, make_chat_model
from langchain.agents.middleware import AgentMiddleware
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import PydanticToolsParser
from langchain_core.prompt_values import PromptValue, StringPromptValue
from langchain_core.runnables import Runnable, RunnableLambda, RunnableMap, RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from agentic_qa.config import get_settings
from agentic_qa.cost import cache_tokens
from agentic_qa.engine.config import EngineConfig
from agentic_qa.llm_cli import ClaudeCLIChatModel, cli_model
from agentic_qa.state import ModelUsage

# The client's default of 60 s was too short for the repository's files in one answer: three tries
# timed out and the run failed (SHOP-14, 2026-12-28)
HOSTED_TIMEOUT_S = 300.0
# Thinking counts too. Without a limit Bedrock uses the model's own default, which may be small
BEDROCK_MAX_TOKENS = 16_000
# The same for Claude's own API: langchain-anthropic gives a model it doesn't know only 4,096
CLAUDE_MAX_TOKENS = 32_000
# These accept a forced tool call, and run without thinking unless asked. Every later Claude model
# is asked to think: from 5.5 on they refuse a forced call (400: the first runs on AWS, 2027-01-02)
TAKES_FORCED_CALLS = re.compile(r"claude-(3|[a-z]+-4)(-|$)")
# Their thinking is tied to the exact conversation it was written in. Some of our steps add a note
# to one request only (FewCallsLeftMiddleware): the API then leaves that thinking out instead of
# refusing the request.
THINKING = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
THINKING_BETA = "thinking-binding-controls-2026-08-01"


class ThinkingClaude(ChatAnthropic):
    """A Claude model that can't be forced to call a tool. It is asked to, and an answer without
    the call is a parsing error, which every agent retries. (ChatAnthropic raises it past
    include_raw, which would end the run.)"""

    def with_structured_output(
        self, schema: Any, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, Any]:
        ask = HumanMessage(f"Answer by calling the {schema.__name__} tool, once. Write no text.")

        def asked(given: Any) -> list[BaseMessage]:
            if isinstance(given, str):
                given = StringPromptValue(text=given)
            sent = given.to_messages() if isinstance(given, PromptValue) else list(given)
            return [*sent, ask]

        def called(raw: AIMessage) -> AIMessage:
            if not raw.tool_calls:
                stop = raw.response_metadata.get("stop_reason")
                raise OutputParserException(
                    f"the answer has no call of the {schema.__name__} tool (stop reason: {stop})"
                )
            return raw

        answer = RunnableLambda(asked) | self.bind_tools([schema], **kwargs)
        parse = RunnableLambda(called) | PydanticToolsParser(tools=[schema], first_tool_only=True)
        if not include_raw:
            return answer | parse
        parsed = RunnablePassthrough.assign(
            parsed=itemgetter("raw") | parse, parsing_error=lambda _: None
        )
        failed = RunnablePassthrough.assign(parsed=lambda _: None)
        return RunnableMap(raw=answer) | parsed.with_fallbacks(
            [failed], exception_key="parsing_error"
        )


def prompt_caching() -> AgentMiddleware[Any, Any, Any]:
    """For an agent that calls tools: each turn sends everything before it again. Claude then
    reads that part from a cache, at a tenth of the price or less. 79 calls of one run sent
    786,560 tokens, none of them cached (2027-01-02). Other providers: nothing changes."""
    return AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")


def chat_config(settings: EngineConfig, agent: str = "automation") -> ModelConfig:
    """The model `agent` calls (Settings.model_for). Default: the Automation Agent's, which is
    always APP_LLM_PROVIDER + APP_CHAT_MODEL."""
    provider, model = settings.model_for(agent)
    if provider == "bedrock":
        raise ValueError("ai-qe-core has no Bedrock: use get_chat_model")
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


def _bedrock_model(model: str, settings: EngineConfig) -> BaseChatModel:
    """Any model of Bedrock's Converse API. Credentials: the AWS SDK's own (an IAM role)."""
    from botocore.config import Config
    from langchain_aws import ChatBedrockConverse

    claude = "anthropic.claude" in model
    return ChatBedrockConverse(
        model_id=model,
        region_name=settings.bedrock_region,
        max_tokens=BEDROCK_MAX_TOKENS,
        # current Claude models reject a temperature
        temperature=None if claude else settings.temperature,
        # They reject a forced tool call, too. With this field langchain-aws asks for one without
        # forcing it; an answer without the call comes back as a parsing error, which is retried.
        additional_model_request_fields={"thinking": {"type": "adaptive"}} if claude else None,
        config=Config(
            read_timeout=HOSTED_TIMEOUT_S,
            connect_timeout=10,
            retries={"max_attempts": 4, "mode": "standard"},
        ),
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
    provider, name = s.model_for(agent)
    if provider == "bedrock":
        return _bedrock_model(name, s)
    if provider == "anthropic" and not TAKES_FORCED_CALLS.match(name):
        config = chat_config(s, agent)
        return ThinkingClaude(
            model=config.model,
            api_key=config.api_key,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
            max_tokens=CLAUDE_MAX_TOKENS,
            thinking=THINKING,
            betas=[THINKING_BETA],
        )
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
    """For asking again. Not for Claude, on Bedrock neither: it rejects a temperature."""
    claude_on_bedrock = "anthropic.claude" in getattr(model, "model_id", "")
    if isinstance(model, (ChatAnthropic, ChatOpenAI)) or claude_on_bedrock:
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
    read, written = cache_tokens(u)
    load_ns = raw.response_metadata.get("load_duration")  # Ollama only, nanoseconds
    return ModelUsage(
        node=node,
        prompt_version=prompt_version,
        input_tokens=u["input_tokens"] if u else 0,
        output_tokens=u["output_tokens"] if u else 0,
        # langchain-ollama 1.2.0 never fills cache_read: the ollama client 0.6.5 drops the
        # server's prompt_eval_cached_count. None means "not reported", not "no cache hit".
        cached_input_tokens=read,
        cache_write_tokens=written,
        load_ms=load_ns // 1_000_000 if isinstance(load_ns, int) else None,
    )
