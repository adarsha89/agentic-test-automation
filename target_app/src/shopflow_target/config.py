"""SHOPFLOW_* settings, including the product-bug and UI-variant switches."""

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# One entry per seeded product bug (Step 8 labelled failures). Each is off unless switched on.
KNOWN_BUGS = frozenset(
    {
        "tax_rounding",  # tax truncated instead of rounded half up (pricing.quote)
        "cart_badge_off_by_one",  # the cart badge shows the item count + 1
        "sort_price_reversed",  # "Price (low to high)" sorts high to low
        "locked_user_can_login",  # a locked user is logged in instead of blocked
        "slow_inventory",  # /inventory answers after SLOW_INVENTORY_S: a timing failure
    }
)

UiVariant = Literal["v1", "v2"]


class Settings(BaseSettings):
    # env_ignore_empty: an empty value (SHOPFLOW_BUGS=, as in .env.example) means "default".
    model_config = SettingsConfigDict(
        env_prefix="SHOPFLOW_", env_file=".env", extra="ignore", env_ignore_empty=True
    )

    db_path: Path = Path(".data/shopflow.db")
    demo_password: SecretStr = SecretStr("change-me-demo")  # test data, not a secret
    # A fresh random key per process: sessions reset on restart, nothing to leak.
    session_secret: SecretStr = Field(default_factory=lambda: SecretStr(secrets.token_urlsafe(32)))
    ui_variant: UiVariant = "v1"
    # NoDecode: read "a,b" as a plain string, not JSON; the validator splits it.
    bugs: Annotated[frozenset[str], NoDecode] = frozenset()

    @field_validator("bugs", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        if isinstance(value, str):
            return frozenset(part.strip() for part in value.split(",") if part.strip())
        return value

    @field_validator("bugs")
    @classmethod
    def _only_known_bugs(cls, value: frozenset[str]) -> frozenset[str]:
        if unknown := value - KNOWN_BUGS:  # a typo must fail loudly, not run a "clean" app
            raise ValueError(f"unknown SHOPFLOW_BUGS: {sorted(unknown)}")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
