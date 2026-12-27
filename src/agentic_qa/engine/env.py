"""The environment of every process the engine starts: built from nothing, so no key, token or
APP_* value reaches a tool, a repo or generated code by accident."""

import os
from pathlib import Path

# How a server without direct internet access reaches it; absent on a laptop.
_PROXY = ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")


def base_env(*, proxy: bool = False) -> dict[str, str]:
    """PATH and HOME. proxy=True: for our own clients of outside services (git, Jira); never
    for generated code, whose only way out is EngineConfig.browser_proxy."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(Path.home()), "NO_COLOR": "1"}
    if proxy:
        env |= {k: v for k in _PROXY if (v := os.environ.get(k))}
    return env
