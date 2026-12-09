"""Typed settings for the agent system, read once from the environment and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

from ai_qe_core.models import Provider
from pydantic import (
    AliasChoices,
    Field,
    HttpUrl,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/agentic_qa/config.py → project
SANDBOX_ROOT = PROJECT_ROOT / "sandbox"
# Later files win: .env.local (your personal values, gitignored) overrides .env. An empty
# value never overrides (env_ignore_empty); real environment variables beat both files.
ENV_FILES = (PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local")

DEFAULT_CHAT_MODELS: dict[str, str] = {  # used when APP_CHAT_MODEL is empty
    "ollama": "qwen2.5:14b-instruct",
    "anthropic": "claude-opus-5-5",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,  # absolute: works from any working directory
        env_prefix="APP_",
        env_ignore_empty=True,  # `APP_CHAT_MODEL=` in .env means "use the default"
        extra="ignore",
        frozen=True,  # settings can't be changed after start-up
    )

    # Model (used from Step 3)
    llm_provider: Provider = "ollama"
    chat_model: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=16_384, ge=2048, le=131_072)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    # 120 s: a local qwen2.5:14b-instruct Requirement Agent call took 32-45 s (2026-12-08)
    request_timeout_s: float = Field(default=120.0, gt=0)
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
    )

    # Controlled environment
    # dev server the agents explore (Step 5); validators below keep it on loopback
    target_base_url: HttpUrl = HttpUrl("http://127.0.0.1:8000")
    sandbox_dir: Path = SANDBOX_ROOT / "generated_tests"
    # The ShopFlow you explore was seeded with this password (SHOPFLOW_DEMO_PASSWORD there).
    # The model never sees it: it types {{DEMO_PASSWORD}} and SecretFiller swaps it (D24).
    demo_password: SecretStr = SecretStr("")

    # Automation Agent (Step 6, D26)
    max_explore_calls: int = Field(default=25, ge=5, le=60)  # browser tool calls per run
    max_explore_model_calls: int = Field(default=12, ge=3, le=30)
    # Debugging only: show the browser window while the agent explores. Off = headless.
    browser_headed: bool = False
    gate_timeout_s: int = Field(default=60, ge=10, le=300)  # per gate command

    # Execution Agent (Step 7, D32). The run's ShopFlow switches are set HERE, never by your
    # shell: Step 8 seeds bugs and Step 9 drifts the UI on purpose. ShopFlow rejects an
    # unknown bug name at start-up, and the run then fails with exit 7 (no results).
    execution_timeout_s: int = Field(default=600, ge=30, le=3600)
    target_bugs: str = Field(default="", pattern=r"^([a-z_]+(,[a-z_]+)*)?$")  # E2E_SHOPFLOW_BUGS
    target_ui_variant: Literal["v1", "v2"] = "v1"  # E2E_SHOPFLOW_UI_VARIANT

    # Failure Analysis Agent (Step 8, D35): one model call per failed test, at most this many
    # per run. Failures beyond the cap get no diagnosis: a human looks, nothing is healed.
    max_diagnoses: int = Field(default=10, ge=1, le=50)

    # Self-Healing Agent (Step 9, D40, D46): only grounded diagnoses at least this confident
    # are healed; at most max_heals tests per round (2 probe runs + 1 re-run each).
    heal_min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    max_heals: int = Field(default=5, ge=1, le=20)

    # Workflow limits
    max_heal_rounds: int = Field(default=1, ge=0, le=3)
    max_clarification_rounds: int = Field(default=1, ge=0, le=3)  # 0 = never ask, stop
    graph_recursion_limit: int = Field(default=40, ge=10, le=200)

    # Step 11 (D60-D65): MCP integrations. Off unless the CLI asks for them; the Jira token
    # goes ONLY into the MCP server subprocess env (tools/mcp_servers.py), never a prompt.
    jira_url: HttpUrl | None = None  # https://<site>.atlassian.net
    jira_email: str = ""
    jira_api_token: SecretStr | None = None
    jira_project: str = Field(default="KAN", pattern=r"^[A-Z][A-Z0-9]{1,9}$")
    test_repo_dir: Path = SANDBOX_ROOT / "test-repo"  # D62: never this coaching repo
    # D63: the DB the dev ShopFlow was seeded into (the one the Automation Agent explored)
    target_db_path: Path = PROJECT_ROOT / "target_app" / ".data" / "shopflow.db"
    mcp_timeout_s: float = Field(default=60.0, gt=0, le=600)
    # Story sources: Confluence pages (--confluence), read through the same pinned
    # mcp-atlassian, READ-ONLY. Email/token default to the Jira ones (one Atlassian account).
    confluence_url: HttpUrl | None = None  # https://<site>.atlassian.net/wiki
    confluence_email: str = ""
    confluence_api_token: SecretStr | None = None
    # Comma-separated space keys a page must belong to; empty = any space the token can read.
    confluence_spaces: str = Field(default="", pattern=r"^([A-Za-z0-9~_]+(,[A-Za-z0-9~_]+)*)?$")

    # Step 12: Langfuse tracing, off by default (no client, no network). On needs both keys.
    tracing_enabled: bool = False
    tracing_environment: str = Field(default="development", pattern=r"^[a-z0-9_-]{1,40}$")
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL"
    )
    reports_dir: Path = SANDBOX_ROOT / "reports"  # history.jsonl: prompt-version comparison
    # Cost per agent in the report: USD per million tokens. 0 = a local model (Ollama).
    price_input_per_mtok: float = Field(default=0.0, ge=0)
    price_output_per_mtok: float = Field(default=0.0, ge=0)

    @field_validator("target_base_url")
    @classmethod
    def _loopback_only(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != "http" or url.host != "127.0.0.1":
            raise ValueError("APP_TARGET_BASE_URL must be http://127.0.0.1:<port> (controlled env)")
        return url

    @field_validator("sandbox_dir", "test_repo_dir", "reports_dir")
    @classmethod
    def _inside_sandbox(cls, path: Path, info: ValidationInfo) -> Path:
        resolved = path.resolve()  # resolves "..", symlinks
        if not resolved.is_relative_to(SANDBOX_ROOT.resolve()):
            raise ValueError(f"APP_{str(info.field_name).upper()} must be inside {SANDBOX_ROOT}")
        return resolved

    @model_validator(mode="before")
    @classmethod
    def _default_model(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("chat_model"):
            provider = str(data.get("llm_provider", "ollama"))
            if provider == "openai":
                raise ValueError("APP_LLM_PROVIDER=openai requires APP_CHAT_MODEL")
            if provider in DEFAULT_CHAT_MODELS:
                data = {**data, "chat_model": DEFAULT_CHAT_MODELS[provider]}
        return data

    @field_validator("jira_url", "confluence_url")
    @classmethod
    def _https_only(cls, url: HttpUrl | None, info: ValidationInfo) -> HttpUrl | None:
        if url is not None and url.scheme != "https":
            raise ValueError(f"APP_{str(info.field_name).upper()} must be https://")
        return url

    @property
    def jira_configured(self) -> bool:
        return bool(self.jira_url and self.jira_email and self.jira_api_token)

    def confluence_auth(self) -> tuple[str, SecretStr] | None:
        """(email, token) for Confluence: its own, else the Jira ones; None if incomplete."""
        email = self.confluence_email or self.jira_email
        token = self.confluence_api_token or self.jira_api_token
        if self.confluence_url is None or not email or token is None:
            return None
        return email, token

    @property
    def allowed_spaces(self) -> frozenset[str]:
        return frozenset(k for k in self.confluence_spaces.split(",") if k)

    @model_validator(mode="after")
    def _tracing_needs_keys(self) -> Self:
        if self.tracing_enabled and not (self.langfuse_public_key and self.langfuse_secret_key):
            raise ValueError(
                "APP_TRACING_ENABLED=true requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"
            )
        return self

    @model_validator(mode="after")
    def _hosted_provider_needs_key(self) -> Self:
        key = {"openai": self.openai_api_key, "anthropic": self.anthropic_api_key}
        if self.llm_provider in key and key[self.llm_provider] is None:
            raise ValueError(f"APP_LLM_PROVIDER={self.llm_provider} requires its API key")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
