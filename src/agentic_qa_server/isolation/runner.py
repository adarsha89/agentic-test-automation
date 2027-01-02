"""Worker side: the engine's run / gate / browser functions, done in an isolated container.

Same signatures as the local ones (EngineDeps), so the agents can't tell the difference. The
worker never executes generated or customer code (H5)."""

import asyncio
import hashlib
import json
import shutil
import socket
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import ToolCallInterceptor
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import ValidationError

from agentic_qa.automation.gate import GateResult
from agentic_qa.engine.config import SANDBOX_ROOT, EngineConfig
from agentic_qa.execution.runner import HTML_REPORT, RunOutput
from agentic_qa.state import GeneratedScript, RepoSuite
from agentic_qa.tools.playwright_mcp import SERVER_NAME, OneAtATime, guards, select_tools
from agentic_qa_server.isolation.protocol import (
    JOB,
    JOB_SETTINGS,
    MAX_OUT,
    RESULT,
    Kind,
    ProtocolError,
    pack,
    unpack,
)

PROXY = "http://egress:3128"
NPM = ("https://registry.npmjs.org", "https://cdn.playwright.dev")
REPO_KINDS = frozenset({"run_repo", "gate_repo", "list_repo_tests"})
INSTALL_S = 660  # npm ci, and another browser version, on top of the job's own limit


class RunnerError(RuntimeError):
    """The isolated job could not be done. The message is safe to show."""


class IsolatedRunner:
    def __init__(
        self, url: str, token: str, run_id: str, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.run_id = run_id
        self._url = url
        self._headers = {"Authorization": f"Bearer {token}"}
        self._transport = transport

    def _client(self, timeout: float) -> httpx.Client:
        return httpx.Client(
            base_url=self._url,
            headers=self._headers,
            timeout=timeout,
            transport=self._transport,
            trust_env=False,  # the launcher is next door, never behind the customers' proxy
        )

    @staticmethod
    def _origins(kind: Kind, config: EngineConfig) -> list[str]:
        own = () if config.target_throwaway else config.target_origins
        return [*own, *(NPM if kind in REPO_KINDS else ())]

    def _archive(
        self,
        kind: Kind,
        folder: Path | None,
        config: EngineConfig,
        proxy: str = PROXY,
        **job: Any,
    ) -> bytes:
        settings = config.model_dump(mode="json", include=set(JOB_SETTINGS))
        settings["target_users"] = [
            {"name": u.name, "username": u.username, "password": u.password.get_secret_value()}
            for u in config.target_users
        ]
        settings["browser_proxy"] = proxy if self._origins(kind, config) else None
        inside = (
            folder.resolve().relative_to(SANDBOX_ROOT.resolve()).as_posix()
            if folder
            else f"browser-{self.run_id}"
        )
        hashes = {}
        if folder:
            hashes = {
                p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob("*.ts")
                if p.is_file() and "node_modules" not in p.parts and "test-results" not in p.parts
            }
        data = {"kind": kind, "folder": inside, "config": settings, "hashes": hashes, **job}
        return pack(JOB, data, folder, skip=["test-results"])

    def _params(self, timeout_s: int) -> dict[str, str | int]:
        return {"run": self.run_id, "timeout": timeout_s}

    # ---- where jobs run: the launcher's containers here, ECS tasks in isolation/fargate.py ------

    def _submit(self, origins: list[str], timeout_s: int, archive: Callable[[str], bytes]) -> bytes:
        """One job, done: its result archive. archive: makes the job's, given the proxy's URL."""
        try:
            with self._client(timeout_s + 120) as client:
                answer = client.post(
                    "/jobs",
                    params=self._params(timeout_s),
                    headers={"X-Allow": json.dumps(origins)},
                    content=archive(PROXY),
                )
        except httpx.HTTPError as exc:
            raise RunnerError(f"the runner service did not answer ({type(exc).__name__})") from exc
        if answer.status_code != 200:
            raise RunnerError(_detail(answer))
        return answer.content

    def _open(
        self, origins: list[str], timeout_s: int, archive: Callable[[str], bytes]
    ) -> dict[str, str]:
        """A browser that stays until _close(id): {"id", "url"}."""
        with self._client(120) as client:
            answer = client.post(
                "/browsers",
                params={**self._params(timeout_s), "caller": socket.gethostname()},
                headers={"X-Allow": json.dumps(origins)},
                content=archive(PROXY),
            )
        if answer.status_code != 200:
            raise RunnerError(_detail(answer))
        found: dict[str, str] = answer.json()
        return found

    def _close(self, browser: str) -> None:
        self._delete(f"/browsers/{browser}")

    def _do(
        self, kind: Kind, folder: Path, config: EngineConfig, timeout_s: int, **job: Any
    ) -> dict[str, Any]:
        if kind in REPO_KINDS:
            timeout_s += INSTALL_S
        answer = self._submit(
            self._origins(kind, config),
            timeout_s,
            lambda proxy: self._archive(kind, folder, config, proxy, **job),
        )
        results = folder / "test-results"
        results.mkdir(parents=True, exist_ok=True)
        if kind == "run":  # never the report of an earlier run, if this one made none
            shutil.rmtree(results / HTML_REPORT, ignore_errors=True)
        try:
            result = unpack(answer, RESULT, results, limit=MAX_OUT)
        except ProtocolError as exc:
            raise RunnerError(f"the runner's answer is not usable: {exc}") from exc
        if result.get("ok") is not True or not isinstance(result.get("value"), dict):
            raise RunnerError(str(result.get("error", "the job failed"))[:2000])
        value: dict[str, Any] = result["value"]
        return value

    # ---- EngineDeps ---------------------------------------------------------------------------

    @staticmethod
    def _output(value: dict[str, Any]) -> RunOutput:
        try:
            report = value["report"]
            return RunOutput(
                exit_code=int(value["exit_code"]),
                report=report if isinstance(report, dict) else None,
                stderr_tail=str(value["stderr_tail"])[-1500:],
                duration_ms=max(0, int(value["duration_ms"])),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerError("the runner's answer is not usable") from exc

    def run(self, folder: Path, config: EngineConfig) -> RunOutput:
        limit = config.execution_timeout_s + 60
        return self._output(self._do("run", folder, config, limit))

    def run_repo(self, folder: Path, config: EngineConfig, suite: RepoSuite) -> RunOutput:
        data = suite.model_dump(mode="json")
        limit = config.execution_timeout_s + 60
        return self._output(self._do("run_repo", folder, config, limit, suite=data))

    @staticmethod
    def _gate(value: dict[str, Any]) -> GateResult:
        try:
            return GateResult(
                ok=value["ok"] is True,
                stage=str(value["stage"]),  # type: ignore[arg-type]
                errors=str(value.get("errors", ""))[:4000],
            )
        except (KeyError, ValidationError) as exc:
            raise RunnerError("the runner's answer is not usable") from exc

    def gate(
        self, folder: Path, scripts: Sequence[GeneratedScript], config: EngineConfig
    ) -> GateResult:
        data = [s.model_dump(mode="json") for s in scripts]
        limit = config.gate_timeout_s * 3 + 30
        value = self._do("gate", folder, config, limit, scripts=data)
        try:  # the file problems and eslint's fixes: the node repairs and syncs from them
            result = GateResult.from_json(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerError("the runner's answer is not usable") from exc
        # eslint --fix ran in the runner's copy: write the fixes here too, so the folder
        # holds what was gated (the paths come from the runner: specs in this folder only)
        names = {s.path for s in scripts}
        for path, code in result.fixed:
            if path in names:
                (folder / path).write_text(code, encoding="utf-8")
        return result

    def gate_repo(self, folder: Path, files: Sequence[str], config: EngineConfig) -> GateResult:
        limit = config.gate_timeout_s * 2 + 30
        return self._gate(self._do("gate_repo", folder, config, limit, files=list(files)))

    def list_repo_tests(self, folder: Path, config: EngineConfig) -> dict[str, Any]:
        value = self._do("list_repo_tests", folder, config, config.gate_timeout_s + 30)
        report = value.get("report")
        if not isinstance(report, dict):
            raise RunnerError("the runner's answer is not usable")
        return report

    @asynccontextmanager
    async def browser(
        self, config: EngineConfig, plan_text: str = "", *, ollama: bool = False
    ) -> AsyncIterator[list[BaseTool]]:
        """Playwright MCP in a runner, one browser for the whole block, with the same guards as
        on a laptop. The address of the page is checked here AND by the job's proxy."""
        started = await asyncio.to_thread(
            self._open,
            self._origins("browser", config),
            1800,
            lambda proxy: self._archive("browser", None, config, proxy),
        )
        try:
            await _ready(started["url"])
            interceptors: list[ToolCallInterceptor] = [
                *([OneAtATime()] if ollama else []),
                *guards(config, plan_text),
            ]
            client = MultiServerMCPClient(
                {
                    SERVER_NAME: {
                        "transport": "streamable_http",
                        "url": started["url"],
                        "httpx_client_factory": _direct_client,
                    }
                }
            )
            async with client.session(SERVER_NAME) as session:
                tools = await load_mcp_tools(
                    session, server_name=SERVER_NAME, tool_interceptors=interceptors
                )
                yield select_tools(tools)
        finally:
            await asyncio.to_thread(self._close, started["id"])

    def _delete(self, path: str) -> None:
        try:
            with self._client(60) as client:
                client.delete(path)
        except httpx.HTTPError:
            pass  # the launcher removes it at its deadline

    def cancel(self) -> None:
        self._delete(f"/runs/{self.run_id}")


def _direct_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers=headers, timeout=timeout or httpx.Timeout(60), auth=auth, trust_env=False
    )


async def _ready(url: str, limit_s: float = 60) -> None:
    async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
        for _ in range(int(limit_s * 2)):
            try:
                await client.get(url)
            except httpx.TransportError:
                await asyncio.sleep(0.5)
            else:
                return
    raise RunnerError("the browser did not start")


def _detail(answer: httpx.Response) -> str:
    try:
        return str(answer.json()["detail"])[:500]
    except (ValueError, KeyError, TypeError):
        return f"the runner service answered {answer.status_code}"
