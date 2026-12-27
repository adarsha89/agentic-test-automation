"""The only service that may use Docker. It starts hardened runner containers and nothing else:
the caller chooses the files, the allowed origins and a time limit, never an image, a command,
a mount or a privilege. On AWS this service is replaced by ECS tasks (Phase 7).

    POST   /jobs              a job archive in, a result archive out
    POST   /browsers          start Playwright MCP for one exploration -> {"id", "url"}
    DELETE /browsers/{id}
    DELETE /runs/{run_id}     cancel: remove everything of a run

Every job gets its own network without a gateway: no host, no other container, no internet.
With allowed origins, the job's own egress proxy is the single other member of that network.
"""

import io
import json
import logging
import secrets
import tarfile
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from typing import Annotated, Any

import docker
from docker.errors import DockerException, NotFound
from docker.models.containers import Container
from docker.types import Mount
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from requests.exceptions import ConnectionError as NoAnswer
from requests.exceptions import ReadTimeout

from agentic_qa_server.isolation.protocol import MAX_IN, MAX_OUT

LABEL = "agentic-qa"
VOLUME = "/app/sandbox"
PORT = 8931
log = logging.getLogger("launcher")


class LauncherSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LAUNCHER_", frozen=True)
    token: SecretStr
    runner_image: str = "agentic-qa-runner:local"
    proxy_image: str = "agentic-qa-server:local"
    egress_network: str = "agentic-qa_egress"  # the proxies' way out
    private_hosts: str = ""  # local stack only: the sample app
    memory: str = "2g"
    cpus: float = 2.0
    pids: int = 512
    max_timeout_s: int = 1800


class Launcher:
    def __init__(self, settings: LauncherSettings, client: Any = None) -> None:
        self.settings = settings
        self.docker = client or docker.from_env(timeout=60)

    # ---- one isolated place --------------------------------------------------------------

    @contextmanager
    def place(self, run: str, origins: list[str], timeout_s: int) -> Iterator[dict[str, Any]]:
        """Everything of this job is gone when the block ends."""
        job = secrets.token_hex(8)
        try:
            yield self._prepare(job, run, origins, timeout_s)
        except DockerException as exc:
            log.error("docker: %s", exc)
            raise HTTPException(503, "a runner could not be started") from exc
        finally:
            self.remove(f"{LABEL}.job={job}")

    def _prepare(self, job: str, run: str, origins: list[str], timeout_s: int) -> dict[str, Any]:
        """A network, and a proxy when there is somewhere to go."""
        labels = {
            LABEL: "job",
            f"{LABEL}.run": run,
            f"{LABEL}.job": job,
            f"{LABEL}.deadline": str(int(time.time()) + timeout_s + 60),
        }
        network = self.docker.networks.create(
            f"aqa-job-{job}",
            driver="bridge",
            internal=True,
            labels=labels,
            # no address for the host on this bridge: its published ports can't be reached
            options={"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
        )
        if origins:
            proxy = self.docker.containers.create(
                self.settings.proxy_image,
                ["python", "-m", "agentic_qa_server.isolation.egress"],
                name=f"aqa-egress-{job}",
                environment={
                    "EGRESS_ALLOW": json.dumps(origins),
                    "EGRESS_PRIVATE": self.settings.private_hosts,
                },
                network=self.settings.egress_network,
                labels=labels,
                **self._hardened("128m", 0.5, 64),
            )
            network.connect(proxy, aliases=["egress"])
            proxy.start()
        return {"job": job, "network": network, "labels": labels}

    @staticmethod
    def _hardened(memory: str, cpus: float, pids: int) -> dict[str, Any]:
        return {
            "user": "10001:10001",
            "read_only": True,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "mem_limit": memory,
            "memswap_limit": memory,  # no swap on top
            "nano_cpus": int(cpus * 1e9),
            "pids_limit": pids,
            "init": True,
            "log_config": {"type": "json-file", "config": {"max-size": "1m", "max-file": "1"}},
        }

    def _runner(self, place: dict[str, Any], data: bytes) -> Container:
        s = self.settings
        box = self.docker.containers.create(
            s.runner_image,
            name=f"aqa-runner-{place['job']}",
            network=place["network"].name,
            labels=place["labels"],
            tmpfs={"/tmp": "size=256m,mode=1777"},  # noqa: S108 (inside the container)
            mounts=[Mount(VOLUME, None, type="volume")],  # anonymous: removed with the container
            shm_size="512m",
            ulimits=[docker.types.Ulimit(name="fsize", soft=2**30, hard=2**30)],
            **self._hardened(s.memory, s.cpus, s.pids),
        )
        outer = io.BytesIO()
        with tarfile.open(fileobj=outer, mode="w") as tar:
            info = tarfile.TarInfo("in.tar.gz")
            info.size, info.uid, info.gid = len(data), 10001, 10001
            tar.addfile(info, io.BytesIO(data))
        box.put_archive(f"{VOLUME}/transfer", outer.getvalue())
        box.start()
        return box

    # ---- jobs ------------------------------------------------------------------------------

    def run(self, run: str, origins: list[str], timeout_s: int, data: bytes) -> bytes:
        with self.place(run, origins, timeout_s) as place:
            box = self._runner(place, data)
            try:
                code = int(box.wait(timeout=timeout_s)["StatusCode"])
            except (ReadTimeout, NoAnswer) as exc:
                raise HTTPException(504, f"the job took longer than {timeout_s} s") from exc
            except NotFound as exc:
                raise HTTPException(410, "the job was cancelled") from exc
            if code != 0:
                tail = box.logs(tail=20).decode(errors="replace")[-800:]
                log.warning("runner exit %s: %s", code, tail)
                reason = "it ran out of memory" if code == 137 else f"exit code {code}"
                raise HTTPException(502, f"the runner stopped: {reason}")
            return self._result(box)

    @staticmethod
    def _result(box: Container) -> bytes:
        stream, stat = box.get_archive(f"{VOLUME}/transfer/out.tar.gz")
        if stat["size"] > MAX_OUT:
            raise HTTPException(502, "the results are too large")
        raw = io.BytesIO()
        for chunk in stream:
            raw.write(chunk)
            if raw.tell() > MAX_OUT + 2**20:
                raise HTTPException(502, "the results are too large")
        raw.seek(0)
        with tarfile.open(fileobj=raw) as tar:
            member = tar.next()
            source = tar.extractfile(member) if member and member.isfile() else None
            if source is None:
                raise HTTPException(502, "the runner returned no result")
            return source.read()

    def browser(
        self, run: str, origins: list[str], timeout_s: int, data: bytes, caller: str
    ) -> dict[str, str]:
        """The container outlives this call: the worker deletes it, else the reaper does."""
        keep = False
        job = secrets.token_hex(8)
        try:
            place = self._prepare(job, run, origins, timeout_s)
            worker = self.docker.containers.get(caller)
            if worker.labels.get(f"{LABEL}.role") != "worker":
                raise HTTPException(403, "only a worker may use a browser")
            place["network"].connect(worker)
            self._runner(place, data)
            keep = True
            return {
                "id": job,
                "url": f"http://aqa-runner-{job}:{PORT}/mcp",
            }
        except DockerException as exc:
            log.error("docker: %s", exc)
            raise HTTPException(503, "a browser could not be started") from exc
        finally:
            if not keep:
                self.remove(f"{LABEL}.job={job}")

    # ---- cleaning up -------------------------------------------------------------------------

    def remove(self, label: str) -> None:
        for box in self.docker.containers.list(all=True, filters={"label": label}):
            with suppress(DockerException):
                box.remove(force=True, v=True)
        for network in self.docker.networks.list(filters={"label": label}):
            with suppress(DockerException):
                network.reload()
                for member in network.containers:  # the worker, after an exploration
                    with suppress(DockerException):
                        network.disconnect(member, force=True)
                network.remove()

    def reap(self) -> None:
        """What a crashed caller left behind."""
        items = [
            *self.docker.containers.list(all=True, filters={"label": f"{LABEL}=job"}),
            *self.docker.networks.list(filters={"label": f"{LABEL}=job"}),
        ]
        for item in items:
            labels = item.labels if isinstance(item, Container) else item.attrs["Labels"]
            if int(labels.get(f"{LABEL}.deadline", "0")) < time.time():
                self.remove(f"{LABEL}.job={labels[f'{LABEL}.job']}")


def create_app(settings: LauncherSettings | None = None, client: Any = None) -> FastAPI:
    config = settings or LauncherSettings()
    launcher = Launcher(config, client)
    stop = threading.Event()

    def reaper() -> None:
        while not stop.wait(30):
            with suppress(Exception):
                launcher.reap()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        threading.Thread(target=reaper, daemon=True).start()
        yield
        stop.set()

    def authorized(authorization: Annotated[str, Header()] = "") -> None:
        expected = f"Bearer {config.token.get_secret_value()}"
        if not secrets.compare_digest(authorization.encode(), expected.encode()):
            raise HTTPException(401, "wrong token")

    app = FastAPI(
        title="runner launcher",
        docs_url=None,
        openapi_url=None,
        lifespan=lifespan,
        dependencies=[Depends(authorized)],
    )
    RunId = Annotated[str, Query(pattern=r"^[0-9a-f-]{32,36}$")]
    Timeout = Annotated[int, Query(alias="timeout", ge=10, le=config.max_timeout_s)]

    def origins_of(text: str) -> list[str]:
        found = json.loads(text)
        if not isinstance(found, list) or not all(isinstance(o, str) for o in found):
            raise HTTPException(422, "X-Allow must be a list of origins")
        return found

    async def body_of(request: Request) -> bytes:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_IN:
                raise HTTPException(413, "the job's files are too large")
        return bytes(data)

    @app.post("/jobs")
    async def jobs(
        request: Request, run: RunId, limit: Timeout, x_allow: Annotated[str, Header()] = "[]"
    ) -> Response:
        data, origins = await body_of(request), origins_of(x_allow)
        result = await run_in_threadpool(launcher.run, run, origins, limit, data)
        return Response(result, media_type="application/gzip")

    @app.post("/browsers")
    async def browsers(
        request: Request,
        run: RunId,
        limit: Timeout,
        caller: Annotated[str, Query(pattern=r"^[0-9a-f]{12,64}$")],
        x_allow: Annotated[str, Header()] = "[]",
    ) -> dict[str, str]:
        data, origins = await body_of(request), origins_of(x_allow)
        return await run_in_threadpool(launcher.browser, run, origins, limit, data, caller)

    @app.delete("/browsers/{job}")
    def close(job: str) -> None:
        if job.isalnum():
            launcher.remove(f"{LABEL}.job={job}")

    @app.delete("/runs/{run}")
    def cancel(run: str) -> None:
        if all(c in "0123456789abcdef-" for c in run) and len(run) >= 32:
            launcher.remove(f"{LABEL}.run={run}")

    return app
