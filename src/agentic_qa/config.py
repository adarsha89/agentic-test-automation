"""Typed settings of the terminal app, read once from the environment and `.env`."""

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_qa.engine.config import MODEL_AGENTS, PROJECT_ROOT, SANDBOX_ROOT, EngineConfig

__all__ = ["ENV_FILES", "MODEL_AGENTS", "PROJECT_ROOT", "SANDBOX_ROOT", "Settings", "get_settings"]

# Later files win: .env.local (your personal values, gitignored) overrides .env. An empty
# value never overrides (env_ignore_empty); real environment variables beat both files.
ENV_FILES = (PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.local")


class Settings(EngineConfig, BaseSettings):
    """EngineConfig filled from the environment: terminal only. Fields are documented there;
    the ones repeated here are also read under a name without the APP_ prefix."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILES,  # absolute: works from any working directory
        env_prefix="APP_",
        env_ignore_empty=True,  # `APP_CHAT_MODEL=` in .env means "use the default"
        extra="ignore",
        frozen=True,  # settings can't be changed after start-up
    )

    use_ollama_model: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "APP_USE_OLLAMA_MODEL", "USE_OLLAMA_MODEL", "use_ollama_model"
        ),
    )
    use_claude_cli_model: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "APP_USE_CLAUDE_CLI_MODEL", "USE_CLAUDE_CLI_MODEL", "use_claude_cli_model"
        ),
    )
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_OPENAI_API_KEY", "OPENAI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("APP_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
    )
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
