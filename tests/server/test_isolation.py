"""The job protocol, the egress proxy and the launcher's limits. No Docker needed; the same
rules against real containers: tests/server/test_hostile.py."""

import asyncio
import gc
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentic_qa.config import Settings
from agentic_qa_server.isolation import egress, job
from agentic_qa_server.isolation.egress import Policy, Refused, serve
from agentic_qa_server.isolation.launcher import Launcher, LauncherSettings, create_app
from agentic_qa_server.isolation.protocol import FILES, RESULT, ProtocolError, pack, unpack
from agentic_qa_server.isolation.runner import IsolatedRunner, RunnerError
from tests.engine.test_config import external


def archive(*entries: tuple[str, bytes], link: tuple[str, str] | None = None) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        if link:
            info = tarfile.TarInfo(link[0])
            info.type, info.linkname = tarfile.SYMTYPE, link[1]
            tar.addfile(info)
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def test_a_folder_travels_both_ways(tmp_path: Path) -> None:
    (tmp_path / "a/pages").mkdir(parents=True)
    (tmp_path / "a/pages/x.ts").write_text("x")
    (tmp_path / "a/node_modules").mkdir()
    (tmp_path / "a/node_modules/y").write_text("y")
    (tmp_path / "a/link").symlink_to("/etc/passwd")
    data = pack("job.json", {"k": 1}, tmp_path / "a")
    assert unpack(data, "job.json", tmp_path / "b", limit=1000) == {"k": 1}
    files = [p.relative_to(tmp_path / "b").as_posix() for p in (tmp_path / "b").rglob("*.*")]
    assert files == ["pages/x.ts"]


@pytest.mark.parametrize("name", ["/etc/x", f"{FILES}/../../x", "other/x"])
def test_a_hostile_result_cannot_leave_its_folder(name: str, tmp_path: Path) -> None:
    data = archive((name, b"x"), (RESULT, b"{}"))
    with pytest.raises(ProtocolError):
        unpack(data, RESULT, tmp_path / "r", limit=1000)


def test_a_hostile_result_cannot_write_through_a_link(tmp_path: Path) -> None:
    out = tmp_path / "r"
    out.mkdir()
    (out / "sub").symlink_to(tmp_path)  # as if an earlier step had left one
    with pytest.raises(ProtocolError):
        unpack(archive((f"{FILES}/sub/x", b"x"), (RESULT, b"{}")), RESULT, out, limit=1000)
    data = archive((RESULT, b"{}"), link=(f"{FILES}/evil", "/etc/passwd"))
    unpack(data, RESULT, out, limit=1000)
    assert not (out / "evil").exists()


def test_a_result_has_a_size_limit(tmp_path: Path) -> None:
    data = archive((f"{FILES}/big", b"0" * 2000), (RESULT, b"{}"))
    assert len(data) < 500  # a small archive that grows
    with pytest.raises(ProtocolError, match="larger"):
        unpack(data, RESULT, tmp_path, limit=1000)


# ---- egress --------------------------------------------------------------------------------------


async def test_only_allowed_origins_and_public_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    addresses = {"shop.test": "93.184.215.14", "rebind.test": "169.254.169.254"}

    async def resolve(host: str, *_: Any, **__: Any) -> list[Any]:
        return [(0, 0, 0, "", (addresses.get(host, host), 0))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    policy = Policy.of(["https://shop.test", "https://rebind.test"])
    assert await policy.address("shop.test", 443) == "93.184.215.14"
    for host, port in (
        ("shop.test", 80),
        ("evil.test", 443),
        ("10.0.0.1", 443),
        ("rebind.test", 443),
    ):
        with pytest.raises(Refused):
            await policy.address(host, port)
    anyone = Policy.of(None, ["helpdesk:8200"])
    assert await anyone.address("shop.test", 443)
    for host in ("127.0.0.1", "169.254.169.254", "::1", "0.0.0.0"):  # noqa: S104
        with pytest.raises(Refused):
            await anyone.address(host, 80)


async def test_the_proxy_forwards_one_checked_request(socket_enabled: None) -> None:
    seen: list[bytes] = []

    async def site(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi")
        await writer.drain()
        writer.close()

    target = await asyncio.start_server(site, "127.0.0.1", 0)
    port = target.sockets[0].getsockname()[1]
    policy = Policy.of([f"http://127.0.0.1:{port}"], [f"127.0.0.1:{port}"])
    proxy = await serve(policy, "127.0.0.1", 0)
    at = f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}"
    async with httpx.AsyncClient(proxy=at) as client:
        assert (await client.get(f"http://127.0.0.1:{port}/a?b=1")).text == "hi"
        refused = await client.get("http://169.254.169.254/latest/meta-data/")
        assert refused.status_code == 403 and "blocked" in refused.text
    assert seen[0].startswith(b"GET /a?b=1 HTTP/1.1\r\nHost: 127.0.0.1")
    assert b"proxy" not in seen[0].lower()
    proxy.close()
    target.close()
    assert egress.MAX_HEAD == 64 * 1024


# ---- launcher ------------------------------------------------------------------------------------


class Docker:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.networks_made: list[dict[str, Any]] = []
        self.containers = self.networks = self
        self.name = "net"
        self.labels: dict[str, str] = {}

    def create(self, *args: Any, **kwargs: Any) -> Any:
        if args and str(args[0]).startswith("aqa-job"):
            self.networks_made.append(kwargs)
        else:
            self.created.append({"image": args[0], **kwargs})
        return self

    def list(self, **_: Any) -> list[Any]:
        return []

    def connect(self, *_: Any, **__: Any) -> None: ...
    def start(self) -> None: ...
    def get(self, _: str) -> Any:
        return self

    def put_archive(self, *_: Any) -> None: ...

    def wait(self, **_: Any) -> dict[str, int]:
        return {"StatusCode": 137}

    def logs(self, **_: Any) -> bytes:
        return b""


SETTINGS = LauncherSettings(token=SecretStr("tok"))


def test_every_container_is_hardened() -> None:
    docker = Docker()
    with pytest.raises(Exception, match="out of memory"):
        Launcher(SETTINGS, docker).run("a" * 32, ["https://shop.test"], 60, b"x")
    proxy, runner = docker.created
    for box in (proxy, runner):
        assert box["user"] == "10001:10001" and box["read_only"] and box["cap_drop"] == ["ALL"]
        assert box["security_opt"] == ["no-new-privileges:true"] and box["mem_limit"]
        assert box["pids_limit"] and "privileged" not in box
    assert "environment" not in runner  # nothing of the platform gets in
    assert runner["network"] == "net"
    [net] = docker.networks_made
    assert net["internal"] is True
    assert net["options"]["com.docker.network.bridge.gateway_mode_ipv4"] == "isolated"


def test_the_launcher_needs_its_token_and_takes_no_options() -> None:
    client = TestClient(create_app(SETTINGS, Docker()))
    path = f"/jobs?run={'a' * 32}&timeout=60"
    assert client.post(path, content=b"x").status_code == 401
    good = {"Authorization": "Bearer tok"}
    assert client.post("/jobs?run=../x&timeout=60", content=b"x", headers=good).status_code == 422
    assert client.post(f"/jobs?run={'a' * 32}&timeout=99999", headers=good).status_code == 422


# ---- worker side ---------------------------------------------------------------------------


def test_a_job_carries_no_platform_secret(sandbox_settings: Settings) -> None:
    bodies: list[bytes] = []

    def launcher(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        assert json.loads(request.headers["x-allow"]) == ["https://shop.test"]
        answer = {
            "ok": True,
            "value": {"exit_code": 0, "report": {}, "stderr_tail": "", "duration_ms": 1},
        }
        return httpx.Response(200, content=pack(RESULT, answer, None))

    config = external(
        anthropic_api_key=SecretStr("sk-platform"),
        jira_api_token=SecretStr("jira-token"),
        automation_repo_token=SecretStr("ghs-token"),
        sandbox_dir=sandbox_settings.sandbox_dir,
    )
    folder = sandbox_settings.sandbox_dir / "run"
    folder.mkdir(parents=True)
    (folder / "sc-1.spec.ts").write_text("test")
    runner = IsolatedRunner("http://launcher", "tok", "a" * 32, httpx.MockTransport(launcher))
    assert runner.run(folder, config).exit_code == 0
    job = unpack(bodies[0], "job.json", folder / "x", limit=10_000)
    text = json.dumps(job)
    assert not re.search("sk-platform|jira-token|ghs-token", text)
    assert "pw-admin" in text  # the test user: the tests have to sign in
    assert set(job["hashes"]) == {"sc-1.spec.ts"}


def test_a_broken_runner_is_one_clear_error(sandbox_settings: Settings) -> None:
    folder = sandbox_settings.sandbox_dir / "run"
    folder.mkdir(parents=True)
    for answer in (
        httpx.Response(504, json={"detail": "too long"}),
        httpx.Response(200, content=b"?"),
    ):
        runner = IsolatedRunner(
            "http://l", "t", "a" * 32, httpx.MockTransport(lambda _r, a=answer: a)
        )
        with pytest.raises(RunnerError):
            runner.run(folder, external())


def test_an_exploring_browser_stays_until_the_worker_is_done() -> None:
    """It was deleted as soon as the call ended, with the generator that had made it."""
    docker = Docker()
    launcher = Launcher(SETTINGS, docker)
    removed: list[str] = []
    launcher.remove = removed.append  # type: ignore[assignment,method-assign]
    docker.labels = {"agentic-qa.role": "worker"}
    found = launcher.browser("a" * 32, [], 60, b"x", "worker-1")
    gc.collect()
    assert found["url"] == f"http://aqa-runner-{found['id']}:8931/mcp"
    assert removed == []
    docker.labels = {}
    with pytest.raises(Exception, match="only a worker"):
        launcher.browser("a" * 32, [], 60, b"x", "postgres")
    assert len(removed) == 1


def test_the_browser_waits_a_minute_for_a_busy_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """5 s, its default, ended a run on a busy machine (2026-12-24)."""
    started: list[dict[str, Any]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: started.append(kw))
    monkeypatch.setenv("SOME_SECRET", "x")
    job.browser(external())
    assert started[0]["env"].keys() == {"PATH", "HOME", "PLAYWRIGHT_MCP_PING_TIMEOUT_MS"}
    assert started[0]["env"]["PLAYWRIGHT_MCP_PING_TIMEOUT_MS"] == "60000"
