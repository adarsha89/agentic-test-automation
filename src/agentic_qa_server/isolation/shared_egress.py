"""On AWS: one egress proxy for all jobs, with each job's own rules.

    :3128  the proxy (isolation/egress.py). Who calls is known by the IP address, which a task
           can't forge in a VPC. An unknown address may go nowhere
    :3129  PUT /clients/{ip} {"allow": [origins], "seconds": n}   DELETE /clients/{ip}
           Only the worker can reach this port (security group)

The rules are only in memory: after a restart the jobs already running are refused."""

import asyncio
import os
import time
from collections import Counter
from ipaddress import IPv4Address
from typing import Annotated

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from agentic_qa_server.isolation.egress import MAX_HEAD, Policy, Proxy, Refused

PROXY_PORT, CONTROL_PORT = 3128, 3129
MAX_CONNECTIONS = 256  # of one job: it can't use up the proxy of the others


class Rules(BaseModel):
    allow: list[str] = Field(max_length=50)
    seconds: Annotated[int, Field(ge=1, le=3600)]


class SharedProxy(Proxy):
    def __init__(self, private: frozenset[str] = frozenset()) -> None:
        super().__init__(Policy(frozenset()))
        self.private = private
        self.clients: dict[str, tuple[Policy, float]] = {}
        self.open: Counter[str] = Counter()

    def policy_of(self, client: str) -> Policy:
        policy, until = self.clients.get(client, (None, 0.0))
        if policy is None or until < time.monotonic():
            self.clients.pop(client, None)
            raise Refused("this address has no job")
        if self.open[client] > MAX_CONNECTIONS:
            raise Refused("too many connections")
        return policy

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        client = str(writer.get_extra_info("peername")[0])
        self.open[client] += 1
        try:
            await super().handle(reader, writer)
        finally:
            self.open[client] -= 1
            if not self.open[client]:
                del self.open[client]


def control(proxy: SharedProxy) -> FastAPI:
    app = FastAPI(docs_url=None, openapi_url=None)

    @app.put("/clients/{ip}", status_code=204)
    async def put(ip: IPv4Address, rules: Rules) -> None:
        policy = Policy.of(rules.allow, proxy.private)
        proxy.clients[str(ip)] = (policy, time.monotonic() + rules.seconds)

    @app.delete("/clients/{ip}", status_code=204)
    async def delete(ip: IPv4Address) -> None:
        proxy.clients.pop(str(ip), None)

    return app


async def main() -> None:
    hosts = os.environ.get("EGRESS_PRIVATE", "").split(",")
    proxy = SharedProxy(frozenset(h.strip() for h in hosts if h.strip()))
    everywhere = "0.0.0.0"  # noqa: S104 (security groups decide who gets in)
    server = await asyncio.start_server(proxy.handle, everywhere, PROXY_PORT, limit=MAX_HEAD)
    config = uvicorn.Config(control(proxy), host=everywhere, port=CONTROL_PORT, access_log=False)
    async with server:
        await uvicorn.Server(config).serve()


if __name__ == "__main__":
    asyncio.run(main())
