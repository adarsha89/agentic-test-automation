"""Is this address one a customer may make us connect to?"""

import ipaddress
import socket
from collections.abc import Collection

from agentic_qa_server.isolation.egress import is_public


class ConnectionProblem(ValueError):
    """What is wrong and what to do, for the person who set the connection up."""


def check_host(host: str, port: int, private: Collection[str] = ()) -> None:
    """Refuses private, loopback and metadata addresses, and names only our own network knows.
    The egress proxy checks again for every connection; this gives the readable message."""
    host = host.lower().rstrip(".")
    if f"{host}:{port}" in private:
        return
    literal = True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        literal = False
    if not literal and "." not in host:
        raise ConnectionProblem(f"{host} is not a public host name")
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ConnectionProblem(f"{host} was not found: check the host name") from exc
    if not all(is_public(str(info[4][0])) for info in found):
        raise ConnectionProblem(f"{host} is a private address: use a publicly reachable host")
