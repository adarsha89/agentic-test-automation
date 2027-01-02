"""What model calls cost. Imports no model library: the web API uses it too."""

from collections.abc import Mapping
from typing import Any, Protocol


def cache_tokens(usage: Mapping[str, Any] | None) -> tuple[int | None, int | None]:
    """(read from the cache, written to it) of a usage_metadata; both are part of its
    input_tokens. None = the provider said nothing."""
    details = (usage or {}).get("input_token_details") or {}
    written = [
        details[k]
        for k in ("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
        if details.get(k) is not None
    ]
    return details.get("cache_read"), sum(written) if written else None


class Prices(Protocol):
    """USD per million tokens: EngineConfig, and the server's settings."""

    @property
    def price_input_per_mtok(self) -> float: ...
    @property
    def price_output_per_mtok(self) -> float: ...
    @property
    def price_cache_read_per_mtok(self) -> float | None: ...
    @property
    def price_cache_write_per_mtok(self) -> float | None: ...


def cost_usd(
    prices: Prices, *, tokens_in: int, tokens_out: int, cache_read: int = 0, cache_written: int = 0
) -> float:
    """Cached tokens are part of tokens_in and have their own price; without one: the input's."""
    full = prices.price_input_per_mtok
    read, write = prices.price_cache_read_per_mtok, prices.price_cache_write_per_mtok
    return (
        (tokens_in - cache_read - cache_written) * full
        + cache_read * (full if read is None else read)
        + cache_written * (full if write is None else write)
        + tokens_out * prices.price_output_per_mtok
    ) / 1e6
