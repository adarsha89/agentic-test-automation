"""On AWS a job runs in its own ECS task on Fargate, a small virtual machine of its own, instead
of a container of the launcher. The worker starts it, sends the files, waits and stops it.

The task's subnet has no route to the internet, the task has no AWS role, and only the worker can
reach it. Its one way out is the shared egress proxy, which knows its address and its origins."""

import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import boto3
import httpx
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from agentic_qa_server.isolation import serve, shared_egress
from agentic_qa_server.isolation.job import BROWSER_PORT
from agentic_qa_server.isolation.protocol import MAX_OUT
from agentic_qa_server.isolation.runner import IsolatedRunner, RunnerError, _detail
from agentic_qa_server.settings import ServerSettings

START_S = 480  # the image is 4 GB, and Fargate downloads it for every task
POLL_S = 2.0
REAP_EVERY_S = 300
log = logging.getLogger("fargate")


def runner_for(settings: ServerSettings, run_id: str) -> IsolatedRunner:
    if settings.runner_cluster:
        return FargateRunner(settings, run_id)
    return IsolatedRunner(settings.launcher_url, settings.launcher_token.get_secret_value(), run_id)


def ecs_client(settings: ServerSettings) -> Any:
    config = Config(
        region_name=settings.aws_region,
        retries={"max_attempts": 5, "mode": "standard"},
        connect_timeout=5,
        read_timeout=30,
        proxies={},  # as in aws.py
    )
    return boto3.client("ecs", config=config)


@dataclass(frozen=True)
class Box:
    task: str
    ip: str
    egress: str  # the proxy's address; "" = this job may go nowhere


def _ip(task: dict[str, Any]) -> str:
    details = [d for a in task.get("attachments", []) for d in a.get("details", [])]
    return next((d["value"] for d in details if d["name"] == "privateIPv4Address"), "")


class FargateRunner(IsolatedRunner):
    def __init__(
        self,
        settings: ServerSettings,
        run_id: str,
        ecs: Any = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__("", "", run_id, transport)
        self.settings = settings
        self._ecs = ecs or ecs_client(settings)
        self._browsers: dict[str, Box] = {}
        self._cancelled = False

    def _http(self, timeout: float = 30) -> httpx.Client:
        return httpx.Client(timeout=timeout, transport=self._transport, trust_env=False)

    # ---- one task ------------------------------------------------------------------------------

    def _check(self) -> None:
        if self._cancelled:
            raise RunnerError("the job was cancelled")

    def _task(self, arn: str) -> dict[str, Any]:
        found = self._ecs.describe_tasks(cluster=self.settings.runner_cluster, tasks=[arn])
        tasks: list[dict[str, Any]] = found["tasks"]
        return tasks[0] if tasks else {}  # a new task is not always there at once

    def _start(self) -> str:
        s = self.settings
        answer = self._ecs.run_task(
            cluster=s.runner_cluster,
            taskDefinition=s.runner_task,
            launchType="FARGATE",
            startedBy=self.run_id,  # cancel() finds them by it
            clientToken=uuid.uuid4().hex,  # a repeated call starts no second task
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": s.runner_subnets.split(","),
                    "securityGroups": [s.runner_security_group],
                    "assignPublicIp": "DISABLED",
                }
            },
        )
        if not answer["tasks"]:
            reasons = [str(f.get("reason")) for f in answer.get("failures", [])]
            log.error("run_task: %s", reasons)
            raise RunnerError("a runner could not be started: try again in a few minutes")
        arn: str = answer["tasks"][0]["taskArn"]
        return arn

    def _address(self, arn: str) -> str:
        end = time.monotonic() + START_S
        while time.monotonic() < end:
            self._check()
            task = self._task(arn)
            status = task.get("lastStatus")
            if status == "RUNNING" and _ip(task):
                return _ip(task)
            if status in ("DEACTIVATING", "STOPPING", "DEPROVISIONING", "STOPPED"):
                log.error("runner did not start: %s", task.get("stoppedReason"))
                raise RunnerError("a runner could not be started")
            time.sleep(POLL_S)
        raise RunnerError(f"a runner did not start within {START_S} s")

    def _egress(self) -> str:
        s = self.settings
        arns = self._ecs.list_tasks(cluster=s.runner_cluster, serviceName=s.egress_service)
        if arns["taskArns"]:
            found = self._ecs.describe_tasks(cluster=s.runner_cluster, tasks=arns["taskArns"])
            for task in found["tasks"]:
                if task.get("lastStatus") == "RUNNING" and _ip(task):
                    return _ip(task)
        raise RunnerError("the runners' way out is not available: try again in a few minutes")

    def _boot(self, origins: list[str], timeout_s: int, archive: Callable[[str], bytes]) -> Box:
        """A task that has its job. On any problem nothing of it stays."""
        self._check()
        egress = self._egress() if origins else ""
        box = Box(self._start(), "", egress)
        try:
            box = Box(box.task, self._address(box.task), egress)
            if egress:
                with self._http() as client:
                    client.put(
                        f"http://{egress}:{shared_egress.CONTROL_PORT}/clients/{box.ip}",
                        json={"allow": origins, "seconds": timeout_s + 60},
                    ).raise_for_status()
            self._send(box, archive(f"http://{egress}:{shared_egress.PROXY_PORT}"))
        except BaseException:
            self._stop(box)
            raise
        return box

    def _send(self, box: Box, data: bytes) -> None:
        for last in (*[False] * 30, True):  # the program in the task needs a moment to start
            self._check()
            try:
                with self._http(120) as client:
                    answer = client.put(f"http://{box.ip}:{serve.PORT}/job", content=data)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if last:
                    raise
                time.sleep(POLL_S / 2)
                continue
            if answer.status_code != 202:
                raise RunnerError(_detail(answer))
            return

    def _stop(self, box: Box) -> None:
        with suppress(ClientError, BotoCoreError):
            self._ecs.stop_task(
                cluster=self.settings.runner_cluster, task=box.task, reason="the job has ended"
            )
        if box.egress and box.ip:
            with suppress(httpx.HTTPError), self._http(5) as client:
                client.delete(f"http://{box.egress}:{shared_egress.CONTROL_PORT}/clients/{box.ip}")

    def _wait(self, box: Box, timeout_s: int) -> bytes:
        end, silent = time.monotonic() + timeout_s, 0
        while time.monotonic() < end:
            self._check()
            try:
                with (
                    self._http() as client,
                    client.stream("GET", f"http://{box.ip}:{serve.PORT}/job") as answer,
                ):
                    if answer.status_code == 200:
                        return _limited(answer)
                    answer.read()
                if answer.status_code != 202:
                    raise RunnerError(_detail(answer))
                silent = 0
            except httpx.TransportError as exc:
                silent += 1
                task = self._task(box.task)
                if task.get("lastStatus") not in ("RUNNING", None) or silent >= 10:
                    self._check()
                    reasons = [str(c.get("reason", "")) for c in task.get("containers", [])]
                    log.error("runner lost: %s %s", task.get("stoppedReason"), reasons)
                    memory = any("OutOfMemory" in r for r in reasons)
                    why = "it ran out of memory" if memory else "it does not answer"
                    raise RunnerError(f"the runner stopped: {why}") from exc
            time.sleep(POLL_S)
        raise RunnerError(f"the job took longer than {timeout_s} s")

    # ---- IsolatedRunner --------------------------------------------------------------------------

    def _submit(self, origins: list[str], timeout_s: int, archive: Callable[[str], bytes]) -> bytes:
        with _plain_errors():
            box = self._boot(origins, timeout_s, archive)
            try:
                return self._wait(box, timeout_s)
            finally:
                self._stop(box)

    def _open(
        self, origins: list[str], timeout_s: int, archive: Callable[[str], bytes]
    ) -> dict[str, str]:
        with _plain_errors():
            box = self._boot(origins, timeout_s, archive)
        self._browsers[box.task] = box
        return {"id": box.task, "url": f"http://{box.ip}:{BROWSER_PORT}/mcp"}

    def _close(self, browser: str) -> None:
        box = self._browsers.pop(browser, None)
        if box:
            self._stop(box)

    def cancel(self) -> None:
        self._cancelled = True  # a job that is just starting stops itself
        cluster = self.settings.runner_cluster
        with suppress(ClientError, BotoCoreError):
            found = self._ecs.list_tasks(cluster=cluster, startedBy=self.run_id)
            for arn in found["taskArns"]:
                self._ecs.stop_task(cluster=cluster, task=arn, reason="the run was cancelled")


def _limited(answer: httpx.Response) -> bytes:
    data = bytearray()
    for chunk in answer.iter_bytes():
        data += chunk
        if len(data) > MAX_OUT:
            raise RunnerError("the results are too large")
    return bytes(data)


@contextmanager
def _plain_errors() -> Iterator[None]:
    """What AWS or the network says goes to the log, one plain sentence to the customer."""
    try:
        yield
    except (ClientError, BotoCoreError) as exc:
        log.error("ecs: %s", exc)
        raise RunnerError("a runner could not be started") from exc
    except httpx.HTTPError as exc:
        raise RunnerError(f"the runner did not answer ({type(exc).__name__})") from exc


# ---- what a crashed worker left behind -----------------------------------------------------------


def reap(settings: ServerSettings, ecs: Any) -> int:
    """Hostile code could keep its container alive past its own end."""
    family = settings.runner_task.rsplit("/", 1)[-1].split(":")[0]
    cluster, stopped = settings.runner_cluster, 0
    for page in ecs.get_paginator("list_tasks").paginate(cluster=cluster, family=family):
        if not page["taskArns"]:
            continue
        for task in ecs.describe_tasks(cluster=cluster, tasks=page["taskArns"])["tasks"]:
            age = (datetime.now(UTC) - task["createdAt"]).total_seconds()
            if age > START_S + serve.LIFETIME_S + 60:
                ecs.stop_task(cluster=cluster, task=task["taskArn"], reason="left behind")
                stopped += 1
    return stopped


async def keep_reaping(settings: ServerSettings) -> None:
    if not settings.runner_cluster:
        return  # the launcher has its own
    ecs = ecs_client(settings)
    while True:
        try:
            await asyncio.to_thread(reap, settings, ecs)
        except (ClientError, BotoCoreError) as exc:
            log.error("reap: %s", exc)
        await asyncio.sleep(REAP_EVERY_S)
