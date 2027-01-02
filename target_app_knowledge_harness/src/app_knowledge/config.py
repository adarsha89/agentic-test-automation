from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

HARNESS_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",
        env_file=HARNESS_ROOT / ".env",
        extra="ignore",
        env_ignore_empty=True,
    )

    target_dir: Path = HARNESS_ROOT.parent / "target_app"
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr
    model: str = "ollama:gpt-oss:20b"  # provider:model
    ollama_num_ctx: int = 32_768
    query_timeout_s: float = 5.0
    max_rows: int = 50


@lru_cache
def get_settings() -> Settings:
    return Settings()
