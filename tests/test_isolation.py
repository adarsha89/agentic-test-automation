import os
import socket

import pytest
from pytest_socket import SocketBlockedError


# pytest-socket warns on every blocked attempt; here the attempt is the point.
@pytest.mark.filterwarnings("ignore:A test tried to use socket.socket")
def test_network_is_blocked_by_default() -> None:
    # Creating an INET socket is what pytest-socket blocks. (Not create_connection():
    # DNS lookups happen in C before any socket object exists.)
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


@pytest.mark.parametrize(
    "name",
    ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "SHOPFLOW_BUGS", "APP_TEMPERATURE", "USE_OLLAMA_MODEL"],
)
def test_leaky_variables_are_removed(name: str) -> None:
    # Run as: OPENAI_API_KEY=leak SHOPFLOW_BUGS=tax_rounding uv run pytest
    assert name not in os.environ
