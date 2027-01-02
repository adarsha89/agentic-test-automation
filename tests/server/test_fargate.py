"""Jobs as ECS tasks, with a pretended ECS. Against real containers: test_hostile_fargate.py."""

import asyncio
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentic_qa.config import Settings
from agentic_qa_server.isolation import fargate, serve
from agentic_qa_server.isolation.egress import Refused
from agentic_qa_server.isolation.fargate import FargateRunner, reap, runner_for
from agentic_qa_server.isolation.protocol import RESULT, pack, unpack
from agentic_qa_server.isolation.runner import IsolatedRunner, RunnerError
from agentic_qa_server.isolation.shared_egress import MAX_CONNECTIONS, SharedProxy, control
from agentic_qa_server.settings import ServerSettings
from tests.engine.test_config import external

SETTINGS = ServerSettings(
    database_url=SecretStr("postgresql://x"),
    runner_cluster="jobs",
    runner_task="arn:aws:ecs:r:1:task-definition/aqa-runner:7",
    runner_subnets="subnet-1,subnet-2",
    runner_security_group="sg-runner",
)
RUN = "a" * 32
DONE = {"ok": True, "value": {"exit_code": 0, "report": {}, "stderr_tail": "", "duration_ms": 1}}


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fargate, "POLL_S", 0.001)


class Ecs:
    """Two tasks: the egress proxy (10.0.0.9) and the runner (10.0.0.5)."""

    def __init__(self, **runner: Any) -> None:
        self.runner = {"lastStatus": "RUNNING", **runner}
        self.started: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        self.failures: list[dict[str, str]] = []
        self.egress = ["egress-task"]

    def run_task(self, **kwargs: Any) -> dict[str, Any]:
        self.started.append(kwargs)
        tasks = [] if self.failures else [{"taskArn": "runner-task"}]
        return {"tasks": tasks, "failures": self.failures}

    def list_tasks(self, **kwargs: Any) -> dict[str, Any]:
        if "serviceName" in kwargs:
            return {"taskArns": self.egress}
        assert kwargs["startedBy"] == RUN
        return {"taskArns": ["runner-task"]}

    def describe_tasks(self, *, cluster: str, tasks: list[str]) -> dict[str, Any]:
        def of(arn: str) -> dict[str, Any]:
            ip = "10.0.0.9" if arn == "egress-task" else "10.0.0.5"
            own = {"lastStatus": "RUNNING"} if arn == "egress-task" else self.runner
            details = [{"name": "privateIPv4Address", "value": ip}]
            return {"taskArn": arn, "attachments": [{"details": details}], **own}

        assert cluster == "jobs"
        return {"tasks": [of(t) for t in tasks]}

    def stop_task(self, *, cluster: str, task: str, reason: str) -> None:
        self.stopped.append(task)


class Net:
    """What the two tasks answer."""

    def __init__(self, *results: httpx.Response) -> None:
        self.calls: list[tuple[str, str]] = []
        self.bodies: dict[str, bytes] = {}
        self.results = list(results)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        call = (request.method, f"{request.url.host}:{request.url.port}{request.url.path}")
        self.calls.append(call)
        self.bodies.setdefault(call[1], request.content)
        if request.url.host == "10.0.0.9":
            return httpx.Response(204)
        if request.method == "PUT":
            return httpx.Response(202)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


@pytest.fixture
def folder(sandbox_settings: Settings) -> Path:
    found = sandbox_settings.sandbox_dir / "run"
    found.mkdir(parents=True)
    (found / "sc-1.spec.ts").write_text("test")
    return found


def runner(ecs: Ecs, net: Net) -> FargateRunner:
    return FargateRunner(SETTINGS, RUN, ecs, httpx.MockTransport(net))


def test_only_aws_settings_choose_fargate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fargate, "ecs_client", lambda _: Ecs())
    assert type(runner_for(SETTINGS, RUN)) is FargateRunner
    local = SETTINGS.model_copy(update={"runner_cluster": ""})
    assert type(runner_for(local, RUN)) is IsolatedRunner


def test_a_job_from_start_to_end(folder: Path) -> None:
    ecs, done = Ecs(), httpx.Response(200, content=pack(RESULT, DONE, None))
    net = Net(httpx.Response(202), done)
    assert runner(ecs, net).run(folder, external()).exit_code == 0
    [task] = ecs.started
    network = task["networkConfiguration"]["awsvpcConfiguration"]
    assert network == {
        "subnets": ["subnet-1", "subnet-2"],
        "securityGroups": ["sg-runner"],
        "assignPublicIp": "DISABLED",
    }
    assert "overrides" not in task  # nothing of the worker gets into the task's settings
    assert net.calls == [
        ("PUT", "10.0.0.9:3129/clients/10.0.0.5"),  # the rules first, then the job
        ("PUT", "10.0.0.5:8090/job"),
        ("GET", "10.0.0.5:8090/job"),
        ("GET", "10.0.0.5:8090/job"),
        ("DELETE", "10.0.0.9:3129/clients/10.0.0.5"),
    ]
    rules = json.loads(net.bodies["10.0.0.9:3129/clients/10.0.0.5"])
    assert rules["allow"] == ["https://shop.test"]
    job = unpack(net.bodies["10.0.0.5:8090/job"], "job.json", folder / "x", limit=10_000)
    assert job["config"]["browser_proxy"] == "http://10.0.0.9:3128"
    assert ecs.stopped == ["runner-task"]


def test_every_problem_is_plain_and_leaves_nothing(folder: Path) -> None:
    lost = {"lastStatus": "STOPPED", "containers": [{"reason": "OutOfMemoryError: killed"}]}
    bad = httpx.Response(500, json={"detail": "the runner stopped: exit code 1"})
    for ecs, net, message in (
        (Ecs(lastStatus="STOPPED", stoppedReason="secret AWS text"), Net(bad), "not be started"),
        (Ecs(), Net(bad), "exit code 1"),
        (Ecs(), Net(httpx.Response(200, content=b"?")), "not usable"),
    ):
        with pytest.raises(RunnerError, match=message) as error:
            runner(ecs, net).run(folder, external())
        assert "secret" not in str(error.value)
        assert ecs.stopped == ["runner-task"]

    ecs = Ecs()

    def dies(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            ecs.runner = lost
            raise httpx.ReadError("gone")
        return httpx.Response(204 if request.url.host == "10.0.0.9" else 202)

    with pytest.raises(RunnerError, match="out of memory"):
        FargateRunner(SETTINGS, RUN, ecs, httpx.MockTransport(dies)).run(folder, external())


def test_without_the_proxy_or_capacity_nothing_starts(folder: Path) -> None:
    ecs = Ecs()
    ecs.egress = []
    with pytest.raises(RunnerError, match="way out"):
        runner(ecs, Net(httpx.Response(202))).run(folder, external())
    assert ecs.started == []
    full = Ecs()
    full.failures = [{"reason": "Capacity is unavailable at this time"}]
    with pytest.raises(RunnerError, match="try again"):
        runner(full, Net(httpx.Response(202))).run(folder, external())


async def test_cancel_ends_a_waiting_job(folder: Path) -> None:
    ecs = Ecs()
    job = runner(ecs, Net(httpx.Response(202)))  # it never ends
    work = asyncio.create_task(asyncio.to_thread(job.run, folder, external()))
    await asyncio.sleep(0.05)
    job.cancel()
    with pytest.raises(RunnerError, match="cancelled"):
        await asyncio.wait_for(work, 3)
    assert "runner-task" in ecs.stopped
    with pytest.raises(RunnerError, match="cancelled"):  # and none starts after it
        job.run(folder, external())
    assert len(ecs.started) == 1


def test_a_browser_stays_until_it_is_closed() -> None:
    ecs = Ecs()
    net = Net(httpx.Response(202))
    job = runner(ecs, net)
    found = job._open(["https://shop.test"], 60, lambda _: b"x")
    assert found["url"] == "http://10.0.0.5:8931/mcp" and ecs.stopped == []
    job._close(found["id"])
    job._close(found["id"])
    assert ecs.stopped == ["runner-task"] and net.calls[-1][0] == "DELETE"


def test_only_old_runners_are_reaped() -> None:
    now = datetime.now(UTC)
    ages = {"new": 60, "old": 2 * 3600}

    class Old(Ecs):
        def get_paginator(self, _: str) -> Any:
            return self

        def paginate(self, **kwargs: Any) -> Any:
            assert kwargs == {"cluster": "jobs", "family": "aqa-runner"}  # never the proxy
            return [{"taskArns": []}, {"taskArns": list(ages)}]

        def describe_tasks(self, *, cluster: str, tasks: list[str]) -> dict[str, Any]:
            created = {t: now - timedelta(seconds=ages[t]) for t in tasks}
            return {"tasks": [{"taskArn": t, "createdAt": c} for t, c in created.items()]}

    ecs = Old()
    assert reap(SETTINGS, ecs) == 1 and ecs.stopped == ["old"]


# ---- inside the runner ---------------------------------------------------------------------------


def finished(client: TestClient) -> Any:
    for _ in range(200):
        answer = client.get("/job")
        if answer.status_code != 202:
            return answer
        time.sleep(0.02)
    raise AssertionError("the job did not end")


def test_a_runner_takes_one_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ECS_CONTAINER_METADATA_URI_V4", "http://169.254.170.2/x")
    code = (
        "import os,sys,pathlib as p; d=p.Path(sys.argv[1]); "
        "assert not [k for k in os.environ if k.startswith('ECS_')]; "
        "(d/'out.tar.gz').write_bytes((d/'in.tar.gz').read_bytes()[::-1])"
    )
    client = TestClient(serve.create_app(tmp_path, [sys.executable, "-c", code, str(tmp_path)]))
    assert client.get("/job").status_code == 202
    assert client.put("/job", content=b"abc").status_code == 202
    assert finished(client).content == b"cba"
    assert client.put("/job", content=b"abc").status_code == 409


def test_a_runner_says_why_it_failed(tmp_path: Path) -> None:
    for code, said in (("raise SystemExit(3)", "exit code 3"), ("pass", "exit code 0")):
        client = TestClient(serve.create_app(tmp_path, [sys.executable, "-c", code]))
        client.put("/job", content=b"x")
        answer = finished(client)
        assert answer.status_code == 500 and said in answer.json()["detail"]


# ---- the shared proxy ----------------------------------------------------------------------------


def test_each_job_has_only_its_own_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = SharedProxy()
    client = TestClient(control(proxy))
    rules = {"allow": ["https://shop.test"], "seconds": 60}
    assert client.put("/clients/10.0.0.5", json=rules).status_code == 204
    assert client.put("/clients/evil", json=rules).status_code == 422
    assert proxy.policy_of("10.0.0.5").allowed == frozenset({("shop.test", 443)})
    with pytest.raises(Refused, match="no job"):
        proxy.policy_of("10.0.0.6")
    proxy.open["10.0.0.5"] = MAX_CONNECTIONS + 1
    with pytest.raises(Refused, match="too many"):
        proxy.policy_of("10.0.0.5")
    proxy.open.clear()
    client.delete("/clients/10.0.0.5")
    with pytest.raises(Refused):
        proxy.policy_of("10.0.0.5")
    client.put("/clients/10.0.0.5", json=rules)
    later = time.monotonic() + 61
    monkeypatch.setattr(time, "monotonic", lambda: later)
    with pytest.raises(Refused):
        proxy.policy_of("10.0.0.5")


def test_the_calls_are_what_ecs_expects() -> None:
    """Against AWS's own description of its API: the pretended ECS would take anything."""
    import botocore.session
    from botocore.validate import ParamValidator

    model = botocore.session.get_session().get_service_model("ecs")
    ecs, calls = Ecs(), []

    class Checked:
        def __getattr__(self, name: str) -> Any:
            def call(**kwargs: Any) -> Any:
                operation = model.operation_model("".join(p.title() for p in name.split("_")))
                report = ParamValidator().validate(kwargs, operation.input_shape)
                assert not report.has_errors(), report.generate_report()
                calls.append(name)
                return getattr(ecs, name)(**kwargs)

            return call

    job = FargateRunner(SETTINGS, RUN, Checked(), httpx.MockTransport(Net(httpx.Response(202))))
    job._close(job._open(["https://shop.test"], 60, lambda _: b"x")["id"])
    job.cancel()
    assert set(calls) == {"run_task", "list_tasks", "describe_tasks", "stop_task"}
