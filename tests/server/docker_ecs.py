"""ECS on a laptop, for test_hostile.py: a "task" is a container with what Fargate gives it (a
read-only system, volumes instead of tmpfs, 64 MB of /dev/shm), in a network without a way out.
Security groups can't be pretended: that only the worker reaches a runner is tested in Terraform."""

import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

import docker
import httpx
from docker.errors import DockerException
from docker.types import IPAMConfig, IPAMPool, Mount
from pydantic import SecretStr

from agentic_qa.config import PROJECT_ROOT
from agentic_qa_server.isolation.fargate import FargateRunner
from agentic_qa_server.settings import ServerSettings

NET = f"10.77.{secrets.randbelow(256)}"  # so that two test processes can run at once
EGRESS, RELAY, FIRST = f"{NET}.3", f"{NET}.4", 10


class Relay(httpx.HTTPTransport):
    """The relay's 502 is what a worker sees as "nobody listens"."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        answer = super().handle_request(request)
        if answer.status_code == 502:
            raise httpx.ConnectError("nobody listens")
        return answer


class DockerEcs:
    def __init__(self, private: str) -> None:
        self.docker = docker.from_env(timeout=60)
        self.label = f"aqa-pretended={secrets.token_hex(4)}"
        self.boxes: dict[str, tuple[Any, str]] = {}
        pool = IPAMPool(subnet=f"{NET}.0/24")
        self.net = self.docker.networks.create(
            f"aqa-pretended-{secrets.token_hex(4)}",
            internal=True,
            ipam=IPAMConfig(pool_configs=[pool]),
            labels={"aqa-pretended": "net"},
            options={"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
        )
        module = "agentic_qa_server.isolation"
        egress = self._box(f"{module}.shared_egress", "server", "agentic-qa_egress", private)
        self.net.connect(egress, ipv4_address=EGRESS, aliases=["egress"])
        # the laptop has no route into a container network: a relay stands in for the worker
        ips = [EGRESS, *(f"{NET}.{FIRST + i}" for i in range(20))]
        inside = ",".join(f"{ip}:{port}" for ip in ips for port in (3129, 8090, 8931))
        relay = self._box(f"{module}.egress", "server", "bridge", inside, allow="*", publish=True)
        self.net.connect(relay, ipv4_address=RELAY)
        for box in (egress, relay):
            box.start()
        relay.reload()
        port = relay.attrs["NetworkSettings"]["Ports"]["3128/tcp"][0]["HostPort"]
        self.relay = f"http://127.0.0.1:{port}"

    def _box(self, module: str, image: str, network: str, private: str = "", **more: Any) -> Any:
        return self.docker.containers.create(
            f"agentic-qa-{image}:local",
            ["python", "-m", module],
            labels=dict([self.label.split("=")]),
            network=network,
            environment={"EGRESS_PRIVATE": private, "EGRESS_ALLOW": more.get("allow", "[]")}
            if private
            else {},
            ports={"3128/tcp": ("127.0.0.1", None)} if more.get("publish") else {},
            user="10001:10001",
            read_only=True,
            cap_drop=["ALL"],
            mem_limit="2g",
            memswap_limit="2g",
            mounts=[
                Mount("/tmp", None, type="volume"),  # noqa: S108
                Mount("/app/sandbox", None, type="volume"),
                # the code as it is now, without building 4 GB again
                Mount("/app/src", str(PROJECT_ROOT / "src"), type="bind", read_only=True),
            ],
        )

    # ---- the calls of fargate.py ---------------------------------------------------------------

    def run_task(self, **_: Any) -> dict[str, Any]:
        ip = f"{NET}.{FIRST + len(self.boxes)}"
        box = self._box("agentic_qa_server.isolation.serve", "runner", "none")
        self.docker.networks.get("none").disconnect(box)
        self.net.connect(box, ipv4_address=ip)
        box.start()
        self.boxes[box.id] = (box, ip)
        return {"tasks": [{"taskArn": box.id}]}

    def list_tasks(self, **kwargs: Any) -> dict[str, Any]:
        return {"taskArns": ["egress"] if "serviceName" in kwargs else list(self.boxes)}

    def describe_tasks(self, *, cluster: str, tasks: list[str]) -> dict[str, Any]:
        def of(arn: str) -> dict[str, Any]:
            ip, status, reason = EGRESS, "RUNNING", ""
            if arn != "egress":
                box, ip = self.boxes[arn]
                with suppress(DockerException):
                    box.reload()
                if box.status not in ("created", "running"):
                    status = "STOPPED"
                    reason = "OutOfMemoryError" if box.attrs["State"]["OOMKilled"] else ""
            details = [{"name": "privateIPv4Address", "value": ip}]
            return {
                "lastStatus": status,
                "attachments": [{"details": details}],
                "containers": [{"reason": reason}],
            }

        return {"tasks": [of(t) for t in tasks]}

    def stop_task(self, *, cluster: str, task: str, reason: str) -> None:
        with suppress(DockerException):
            self.boxes[task][0].remove(force=True, v=True)

    def close(self) -> None:
        for box in self.docker.containers.list(all=True, filters={"label": self.label}):
            with suppress(DockerException):
                box.remove(force=True, v=True)
        self.net.remove()


@contextmanager
def pretended_fargate(private: str) -> Iterator[FargateRunner]:
    ecs = DockerEcs(private)
    try:
        for _ in range(100):  # until the proxy answers through the relay
            with suppress(httpx.HTTPError), httpx.Client(proxy=ecs.relay, trust_env=False) as c:
                if c.delete(f"http://{EGRESS}:3129/clients/10.0.0.1").status_code == 204:
                    break
            time.sleep(0.2)
        settings = ServerSettings(
            database_url=SecretStr("postgresql://x"), runner_cluster="jobs", runner_task="x"
        )
        transport = Relay(proxy=ecs.relay)
        yield FargateRunner(settings, secrets.token_hex(16), ecs, transport)
    finally:
        ecs.close()
