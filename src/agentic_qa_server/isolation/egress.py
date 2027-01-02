"""The way out of a runner: an HTTP proxy that knows a list of allowed origins and refuses
every private address (H7). Security groups can't filter by domain name; this does.

    EGRESS_ALLOW='["https://shop.example"]' python -m agentic_qa_server.isolation.egress
    EGRESS_ALLOW='*'     # customers' Chroma, Jira, GitHub: any public host

The name is resolved here, the address is checked, and that same address is connected to, so a
name can't point somewhere else between the check and the connection (DNS rebinding), and a
redirect is just another request that is checked again. Standard library only.
"""

import asyncio
import ipaddress
import json
import os
import socket
import sys
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from urllib.parse import urlsplit

MAX_HEAD = 64 * 1024
HOP_BY_HOP = (b"connection:", b"proxy-connection:", b"proxy-authorization:", b"keep-alive:")


class Refused(Exception):
    """The destination is not allowed."""


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is not None:
            return is_public(str(inner))
        if ip in ipaddress.ip_network("64:ff9b::/96"):  # NAT64: an IPv4 address in disguise
            return is_public(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))
    return ip.is_global and not ip.is_multicast


@dataclass(frozen=True)
class Policy:
    allowed: frozenset[tuple[str, int]] | None  # None = any public host
    private: frozenset[str] = frozenset()  # "host:port" that may be private (local stack)

    @classmethod
    def of(cls, origins: Iterable[str] | None, private: Iterable[str] = ()) -> "Policy":
        if origins is None:
            return cls(None, frozenset(private))
        pairs = set()
        for origin in origins:
            parts = urlsplit(origin)
            port = parts.port or (443 if parts.scheme == "https" else 80)
            pairs.add(((parts.hostname or "").lower(), port))
        return cls(frozenset(pairs), frozenset(private))

    async def address(self, host: str, port: int) -> str:
        """The checked IP address to connect to. Raises Refused."""
        host = host.lower().rstrip(".")
        if self.allowed is not None and (host, port) not in self.allowed:
            raise Refused(f"{host}:{port} is not one of this run's allowed origins")
        try:
            loop = asyncio.get_running_loop()
            found = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise Refused(f"{host} has no address") from exc
        addresses = [str(info[4][0]) for info in found]
        if f"{host}:{port}" in self.private:
            return addresses[0]
        # every address must be public: a name with one private address is not trusted at all
        if not addresses or not all(is_public(a) for a in addresses):
            raise Refused(f"{host} is a private address")
        return addresses[0]


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    with suppress(ConnectionError, asyncio.IncompleteReadError):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    with suppress(ConnectionError, OSError):
        if writer.can_write_eof():
            writer.write_eof()


class Proxy:
    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def policy_of(self, client: str) -> Policy:
        """The rules for the caller with this IP address. Raises Refused."""
        return self.policy

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        upstream: asyncio.StreamWriter | None = None
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 20)
            first, _, headers = head.partition(b"\r\n")
            method, target, version = first.decode("latin-1").split(" ")
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                host = host.strip("[]")
                number = int(port)
            else:
                parts = urlsplit(target)
                if parts.scheme != "http" or not parts.hostname:
                    raise Refused("only http:// and CONNECT requests")
                host, number = parts.hostname, parts.port or 80
            client = str(writer.get_extra_info("peername")[0])
            ip = await self.policy_of(client).address(host, number)
            connecting = asyncio.open_connection(ip, number)
            up_reader, up_writer = await asyncio.wait_for(connecting, 15)
            upstream = up_writer
            if method == "CONNECT":
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
            else:  # one request per connection, so each one is checked
                path = target.split(parts.netloc, 1)[1] or "/"
                path = path if path.startswith("/") else f"/{path}"
                lines = [h for h in headers.split(b"\r\n") if h]
                kept = [h for h in lines if not h.lower().startswith((*HOP_BY_HOP, b"host:"))]
                kept = [f"Host: {parts.netloc}".encode("latin-1"), *kept, b"Connection: close"]
                start = f"{method} {path} {version}".encode("latin-1")
                up_writer.write(b"\r\n".join([start, *kept]) + b"\r\n\r\n")
            await asyncio.gather(_copy(reader, up_writer), _copy(up_reader, writer))
        except Refused as exc:
            print(f"refused: {exc}", file=sys.stderr, flush=True)
            await self._answer(writer, 403, f"blocked by the runner's network rules: {exc}")
        except (OSError, ValueError, TimeoutError, asyncio.IncompleteReadError):
            await self._answer(writer, 502, "the host did not answer")
        except asyncio.LimitOverrunError:
            await self._answer(writer, 431, "request headers too large")
        finally:
            for w in (writer, upstream):
                if w is not None:
                    with suppress(Exception):
                        w.close()

    @staticmethod
    async def _answer(writer: asyncio.StreamWriter, status: int, text: str) -> None:
        body = text.encode()
        with suppress(ConnectionError, OSError):
            writer.write(
                f"HTTP/1.1 {status} Refused\r\nContent-Type: text/plain\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()


async def serve(policy: Policy, host: str = "0.0.0.0", port: int = 3128) -> asyncio.Server:  # noqa: S104 (inside its own container network)
    return await asyncio.start_server(Proxy(policy).handle, host, port, limit=MAX_HEAD)


def policy_from_env() -> Policy:
    allow = os.environ.get("EGRESS_ALLOW", "[]")
    private = [h.strip() for h in os.environ.get("EGRESS_PRIVATE", "").split(",") if h.strip()]
    return Policy.of(None if allow == "*" else json.loads(allow), private)


async def main() -> None:
    server = await serve(policy_from_env())
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
