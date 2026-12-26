"""Entry point inside a runner container: do ONE job with the engine's own functions.

The container has no platform secret, no route out but the proxy, a read-only system and a
non-root user. What it gets: the files, the target's test users (the tests log in with them)
and the hashes a person approved, which are checked again right before anything runs.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from agentic_qa.automation.gate import run_gate
from agentic_qa.engine.config import SANDBOX_ROOT, EngineConfig
from agentic_qa.execution.repo_runner import list_tests, run_repo_playwright
from agentic_qa.execution.runner import run_playwright
from agentic_qa.execution.shopflow import throwaway_shopflow
from agentic_qa.healing.repo import repo_gate
from agentic_qa.state import GeneratedScript, RepoSuite
from agentic_qa.tools.playwright_mcp import server_connection
from agentic_qa_server.isolation.protocol import JOB, MAX_IN, MAX_OUT, RESULT, pack, unpack

TRANSFER = SANDBOX_ROOT / "transfer"  # on the job's volume
BROWSER_PORT = 8931
# Playwright MCP closes the session when the worker does not answer a ping in time: 5 s unless
# told otherwise. A busy machine was slower, and the run failed (SHOP-15, 2026-12-24).
PING_TIMEOUT_MS = 60_000


def home() -> None:
    """HOME is an empty folder on the job's volume; Playwright looks for its browsers below it.
    One link per installed browser, so a repo with another Playwright version can add its own."""
    cache = Path.home() / ".cache" / "ms-playwright"
    cache.mkdir(parents=True, exist_ok=True)
    for browser in Path("/ms-playwright").glob("[!.]*"):  # .links is written to: never shared
        (cache / browser.name).symlink_to(browser)


def check_hashes(folder: Path, hashes: dict[str, str]) -> None:
    for path, expected in hashes.items():
        if hashlib.sha256((folder / path).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{path} is not the file that was approved")


def install(folder: Path, proxy: str | None) -> None:
    """The repo's locked packages, without running any of their scripts."""
    env = {"PATH": os.environ["PATH"], "HOME": str(Path.home()), "CI": "1"}
    if proxy:
        env |= {"HTTPS_PROXY": proxy, "HTTP_PROXY": proxy}
    commands = [["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"]]
    commands.append([str(folder / "node_modules" / ".bin" / "playwright"), "install", "chromium"])
    for argv in commands:
        done = subprocess.run(  # noqa: S603 (fixed argv)
            argv, cwd=folder, env=env, capture_output=True, text=True, timeout=600, check=False
        )
        if done.returncode != 0:
            tail = (done.stderr or done.stdout)[-1200:]
            raise RuntimeError(f"`{' '.join(Path(a).name for a in argv[:3])}` failed: {tail}")


def do(job: dict[str, Any], config: EngineConfig, folder: Path) -> dict[str, Any]:
    kind = job["kind"]
    check_hashes(folder, job.get("hashes", {}))
    if kind in ("run_repo", "gate_repo", "list_repo_tests"):
        install(folder, config.browser_proxy)
    if kind == "gate":
        scripts = [GeneratedScript.model_validate(s) for s in job["scripts"]]
        return run_gate(folder, scripts, config).to_json()  # problems + eslint's fixes too
    if kind == "gate_repo":
        result = repo_gate(folder, job["files"], config)
        return {"ok": result.ok, "stage": result.stage, "errors": result.errors}
    if kind == "list_repo_tests":
        return {"report": list_tests(folder, config)}
    if kind == "run":
        out = run_playwright(folder, config)
    elif kind == "run_repo":
        out = run_repo_playwright(folder, config, RepoSuite.model_validate(job["suite"]))
    else:
        raise RuntimeError(f"unknown job {kind!r}")
    return {
        "exit_code": out.exit_code,
        "report": out.report,
        "stderr_tail": out.stderr_tail,
        "duration_ms": out.duration_ms,
    }


def browser(config: EngineConfig) -> None:
    """Playwright MCP over HTTP, for the worker to explore with, until the container is
    removed. The worker applies the engine's guards to every call; the proxy is the boundary."""

    def serve(settings: EngineConfig) -> None:
        connection = server_connection(settings)
        extra = ["--host=0.0.0.0", f"--port={BROWSER_PORT}", "--allowed-hosts=*", "--no-sandbox"]
        subprocess.run(  # noqa: S603 (fixed argv)
            [str(connection["command"]), *connection["args"], *extra],
            cwd=connection.get("cwd"),
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(Path.home()),
                "PLAYWRIGHT_MCP_PING_TIMEOUT_MS": str(PING_TIMEOUT_MS),
            },
            check=False,
        )

    if config.target_kind == "external":
        serve(config)
    else:
        with throwaway_shopflow(config, port=config.target_base_url.port or 8000):
            serve(config)


def main() -> None:
    home()
    data = (TRANSFER / "in.tar.gz").read_bytes()
    waiting = TRANSFER / "files"
    waiting.mkdir(parents=True)
    job = unpack(data, JOB, waiting, limit=MAX_IN)
    folder = SANDBOX_ROOT / job["folder"]  # the same place as on the worker: reports name paths
    if not folder.resolve().is_relative_to(SANDBOX_ROOT.resolve()):
        raise RuntimeError("the job's folder must be inside the sandbox")
    folder.parent.mkdir(parents=True, exist_ok=True)
    waiting.rename(folder)
    # required by the type, never used: no model runs here
    config = EngineConfig(llm_provider="ollama", chat_model="none", **job["config"])
    if job["kind"] == "browser":
        browser(config)
        return
    try:
        result = {"ok": True, "value": do(job, config, folder)}
    except Exception as exc:  # every problem is an answer, not a crash
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
    results = folder / "test-results"
    packed = pack(RESULT, result, results if results.is_dir() else None)
    if len(packed) > MAX_OUT:
        packed = pack(RESULT, {"ok": False, "error": "the results are too large"}, None)
    (TRANSFER / "out.tar.gz").write_bytes(packed)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"fatal": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        sys.exit(1)
