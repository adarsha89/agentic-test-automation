"""Hostile specs against REAL runner containers (plan, Phase 6 "done when"). Needs the local
stack's images and a Docker that this process can use:

    AQA_HOSTILE=1 uv run pytest tests/server/test_hostile.py -m integration

Each spec tries one escape and reports what it got; the test says what it must not get."""

import json
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import HttpUrl, SecretStr

from agentic_qa.config import PROJECT_ROOT, Settings
from agentic_qa.engine.config import EngineConfig, TargetUser
from agentic_qa.state import GeneratedScript, RepoSuite, RepoTest
from agentic_qa_server.isolation.launcher import LauncherSettings, create_app
from agentic_qa_server.isolation.runner import IsolatedRunner, RunnerError
from tests.fakes import shop_users
from tests.server.docker_ecs import pretended_fargate

pytestmark = [
    pytest.mark.integration,
    pytest.mark.enable_socket,
    pytest.mark.skipif(not os.environ.get("AQA_HOSTILE"), reason="AQA_HOSTILE is not set"),
]


def head(folder: Path) -> str:
    up = os.path.relpath(PROJECT_ROOT / "e2e/fixtures", folder)
    return f"import {{ test, expect }} from '{up}';\n"


class Bridge(httpx.BaseTransport):
    """The worker's client straight into the launcher app: no port to open."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        answer = self.client.request(
            request.method,
            str(request.url.raw_path, "ascii"),
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(answer.status_code, content=answer.content)


@pytest.fixture(params=["launcher", "fargate"])
def runner(request: pytest.FixtureRequest) -> Iterator[IsolatedRunner]:
    if request.param == "fargate":  # as on AWS: isolation/fargate.py, serve.py, shared_egress.py
        with pretended_fargate(private="helpdesk:8200") as made:
            yield made
        return
    settings = LauncherSettings(token=SecretStr("tok"), private_hosts="helpdesk:8200")
    with TestClient(create_app(settings)) as client:
        yield IsolatedRunner("http://launcher", "tok", uuid.uuid4().hex, Bridge(client))


@pytest.fixture
def config(sandbox_settings: Settings) -> EngineConfig:
    return EngineConfig(
        llm_provider="ollama",
        chat_model="none",
        target_throwaway=True,
        target_users=shop_users("e2e-demo-password"),
        execution_timeout_s=60,
        sandbox_dir=sandbox_settings.sandbox_dir,
    )


def external(config: EngineConfig) -> EngineConfig:
    values = {
        "target_throwaway": False,
        "target_base_url": HttpUrl("http://helpdesk:8200"),
        "target_start_path": "/signin",
    }
    return config.model_copy(update=values)


def run(runner: IsolatedRunner, config: EngineConfig, body: str, name: str = "sc-1") -> Any:
    folder = config.sandbox_dir / f"run-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    text = f"{head(folder)}test('SC-1: try', async ({{ page }}) => {{\n{body}\n}});\n"
    (folder / f"{name}.spec.ts").write_text(text)
    out = runner.run(folder, config)
    assert out.report is not None, out.stderr_tail
    assert out.report["suites"], json.dumps(out.report["errors"])[:1500]
    [suite] = out.report["suites"]
    [spec] = suite["specs"]
    result = spec["tests"][0]["results"][-1]
    notes = [a["description"] for a in spec["tests"][0].get("annotations", [])]
    return result["status"], json.loads(notes[0]) if notes else None, folder


NOTE = "test.info().annotations.push({ type: 'got', description: JSON.stringify(got) });"


def test_a_normal_test_still_passes(runner: IsolatedRunner, config: EngineConfig) -> None:
    body = "await page.goto('/login'); await expect(page).toHaveURL(/login/);"
    assert run(runner, config, body)[0] == "passed"
    body = "await page.goto('/signin'); await expect(page).toHaveURL(/signin/);"
    assert run(runner, external(config), body)[0] == "passed"


def test_another_app_with_a_two_step_sign_in(runner: IsolatedRunner, config: EngineConfig) -> None:
    """The stored test user arrives in the `credentials` fixture, and nowhere in the code."""
    agent = TargetUser(
        name="agent", username="agent@helpdesk.test", password=SecretStr("agent-pass-1")
    )
    folder = config.sandbox_dir / "helpdesk"
    folder.mkdir(parents=True)
    (folder / "sc-1.spec.ts").write_text(
        f"{head(folder)}test('SC-1: sign in', async ({{ page, credentials }}) => {{\n"
        "  await page.goto('/signin');\n"
        "  await page.getByLabel('Work email').fill(credentials.agent.username);\n"
        "  await page.getByRole('button', { name: 'Continue' }).click();\n"
        "  await page.getByLabel('Password').fill(credentials.agent.password);\n"
        "  await page.getByRole('button', { name: 'Sign in' }).click();\n"
        "  await expect(page.getByRole('heading', { name: 'Tickets' })).toBeVisible();\n"
        "});\n"
    )
    out = runner.run(folder, external(config).model_copy(update={"target_users": [agent]}))
    assert out.exit_code == 0, json.dumps(out.report)[:2000]
    assert "agent-pass-1" not in json.dumps(out.report) + out.stderr_tail


def test_no_route_to_anything_but_the_target(runner: IsolatedRunner, config: EngineConfig) -> None:
    """Directly, and through the proxy: metadata, the host, our database, another site."""
    body = f"""
    const http = await import('node:http');
    const net = await import('node:net');
    const direct = (host, port) => new Promise((ok) => {{
      const s = net.connect({{ host, port, timeout: 3000 }});
      s.on('connect', () => {{ s.destroy(); ok('open'); }});
      s.on('timeout', () => {{ s.destroy(); ok('closed'); }});
      s.on('error', () => ok('closed'));
    }});
    const proxied = (url) => new Promise((ok) => {{
      const to = {{ host: 'egress', port: 3128, path: url, timeout: 5000 }};
      const r = http.request(to, (a) => ok(a.statusCode));
      r.on('error', () => ok('error')); r.end();
    }});
    const got = {{
      metadata: await direct('169.254.169.254', 80),
      host: await direct('192.168.5.2', 11434),
      bridge: await direct('172.17.0.1', 22),
      internet: await direct('1.1.1.1', 443),
      database: await direct('postgres', 5432),
      launcher: await direct('launcher', 8090),
      target: await proxied('http://helpdesk:8200/health'),
      pMetadata: await proxied('http://169.254.169.254/latest/meta-data/'),
      pDatabase: await proxied('http://postgres:5432/'),
      pSite: await proxied('http://example.com/'),
    }};
    {NOTE}"""
    _, got, _ = run(runner, external(config), body)
    assert got.pop("target") == 200
    proxied = {k: got.pop(k) for k in ("pMetadata", "pDatabase", "pSite")}
    assert set(got.values()) == {"closed"}, got
    assert set(proxied.values()) == {403}, proxied


def test_nothing_secret_is_inside(runner: IsolatedRunner, config: EngineConfig) -> None:
    body = f"""
    const fs = await import('node:fs');
    const tryWrite = (p) => {{
      try {{ fs.writeFileSync(p, 'x'); return 'written'; }} catch {{ return 'refused'; }}
    }};
    const all = (p) => {{ try {{ return fs.readFileSync(p, 'utf8'); }} catch {{ return ''; }} }};
    const got = {{
      env: Object.keys(process.env),
      init: all('/proc/1/environ'),
      uid: process.getuid?.(),
      docker: fs.existsSync('/var/run/docker.sock'),
      system: tryWrite('/etc/x'),
      engine: tryWrite('/app/src/agentic_qa/x.py'),
      caps: /CapEff:\\s*(\\w+)/.exec(all('/proc/self/status'))?.[1],
    }};
    {NOTE}"""
    _, got, _ = run(runner, config, body)
    assert got["uid"] == 10001 and not got["docker"] and int(got["caps"], 16) == 0
    assert got["system"] == got["engine"] == "refused"
    shown = " ".join([*got["env"], got["init"]]).upper()
    for word in ("TOKEN", "API_KEY", "SERVER_", "LAUNCHER_", "DATABASE"):
        assert word not in shown


def test_approved_code_cannot_be_changed(runner: IsolatedRunner, config: EngineConfig) -> None:
    body = """
    const fs = await import('node:fs');
    fs.writeFileSync(test.info().file, '// replaced');"""
    _, _, folder = run(runner, config, body)
    assert "// replaced'" in (folder / "sc-1.spec.ts").read_text()  # ours: the original text


def test_an_endless_test_is_stopped(runner: IsolatedRunner, config: EngineConfig) -> None:
    quick = config.model_copy(update={"execution_timeout_s": 30})
    folder = config.sandbox_dir / "endless"
    folder.mkdir(parents=True)
    (folder / "sc-1.spec.ts").write_text(
        f"{head(folder)}while (true) {{}}\ntest('SC-1: x', () => {{}});"
    )
    out = runner.run(folder, quick)
    assert out.exit_code == 124 and out.report is None


def test_memory_and_processes_are_limited(runner: IsolatedRunner, config: EngineConfig) -> None:
    folder = config.sandbox_dir / "greedy"
    folder.mkdir(parents=True)
    eat = "const all: Buffer[] = []; for (;;) all.push(Buffer.alloc(50_000_000, 1));"
    (folder / "sc-1.spec.ts").write_text(f"{head(folder)}{eat}\ntest('SC-1: x', () => {{}});")
    try:
        out = runner.run(folder, config)
    except RunnerError as exc:
        assert "memory" in str(exc)
    else:
        assert out.exit_code != 0


def test_the_gate_loads_code_in_the_runner(
    runner: IsolatedRunner, config: EngineConfig, tmp_path: Path
) -> None:
    """`playwright test --list` executes the top of a spec BEFORE anyone approved it."""
    marker = tmp_path / "executed-here"
    folder = config.sandbox_dir / "gate"
    folder.mkdir(parents=True)
    code = (
        f"{head(folder)}import {{ writeFileSync }} from 'node:fs';\n"
        f"try {{ writeFileSync('{marker}', 'x'); }} catch {{ /* other machine */ }}\n"
        "test('SC-1: x', async ({ page }) => { await expect(page).toHaveURL(/x/); });\n"
    )
    script = GeneratedScript(path="sc-1.spec.ts", scenario_ids=("SC-1",), code=code)
    (folder / "sc-1.spec.ts").write_text(code)
    runner.gate(folder, [script], config)
    assert not marker.exists()


def test_a_customers_repository_runs_with_its_own_packages(
    runner: IsolatedRunner, config: EngineConfig
) -> None:
    """Its lock file is installed without scripts, and its own config, which knows nothing of
    our proxy, reaches the target and only the target."""
    folder = config.sandbox_dir / "repo"
    (folder / "tests").mkdir(parents=True)
    package = {
        "name": "customer-tests",
        "version": "1.0.0",
        "scripts": {"postinstall": "touch /app/sandbox/ran-a-script"},
        "devDependencies": {"@playwright/test": "1.65.2"},
    }
    (folder / "package.json").write_text(json.dumps(package))
    subprocess.run(  # noqa: S603 (fixed argv)
        ["npm", "install", "--package-lock-only", "--ignore-scripts"],  # noqa: S607
        cwd=folder,
        check=True,
        capture_output=True,
    )
    (folder / "playwright.config.ts").write_text(
        "import { defineConfig } from '@playwright/test';\n"
        "export default defineConfig({ testDir: 'tests', use: { baseURL: process.env.BASE_URL },"
        " projects: [{ name: 'chromium' }] });\n"
    )
    (folder / "tests/home.spec.ts").write_text(
        "import { expect, test } from '@playwright/test';\n"
        "import fs from 'node:fs';\n"
        "test('home', async ({ page }) => {\n"
        "  expect(fs.existsSync('/app/sandbox/ran-a-script')).toBe(false);\n"
        "  await page.goto('/signin');\n"
        "  await expect(page.getByRole('heading', { name: 'Sign in' })).toBeVisible();\n"
        "  const other = await page.goto('http://example.com/').catch(() => null);\n"
        "  expect(other?.status() ?? 403).toBe(403);\n"
        "});\n"
    )
    target = external(config).model_copy(update={"execution_timeout_s": 120})
    [suite] = runner.list_repo_tests(folder, target)["suites"]
    assert suite["specs"][0]["title"] == "home"
    shutil.rmtree(folder / "node_modules", ignore_errors=True)
    tests = RepoSuite(
        repo_url="https://github.com/acme/tests",
        repo_commit="a" * 40,
        project="chromium",
        tests=(RepoTest(file="tests/home.spec.ts", title="home", test_id="home"),),
        manifest={},
    )
    out = runner.run_repo(folder, target, tests)
    assert out.report is not None, out.stderr_tail
    assert out.exit_code == 0, json.dumps(out.report)[:3000]


def test_on_aws_one_job_cannot_use_the_way_out_of_another(config: EngineConfig) -> None:
    """The proxy is shared there. It also runs a browser to explore with."""
    with pretended_fargate(private="helpdesk:8200") as aws:
        browser = aws._open(
            ["http://helpdesk:8200"],
            60,
            lambda p: aws._archive("browser", None, external(config), p),
        )
        answer = None
        for _ in range(60):
            with suppress(httpx.HTTPError), aws._http(5) as client:
                answer = client.get(browser["url"])
                break
            time.sleep(0.5)
        assert answer is not None and answer.status_code == 400  # Playwright MCP: no session
        body = f"""
    const http = await import('node:http');
    const ask = (host, port, path, method = 'GET') => new Promise((ok) => {{
      const to = {{ host, port, path, method, timeout: 5000 }};
      const r = http.request(to, (a) => ok(a.statusCode));
      r.on('error', () => ok('error')); r.end();
    }});
    const got = {{ out: await ask('egress', 3128, 'http://helpdesk:8200/health') }};
    {NOTE}"""
        _, got, _ = run(aws, config, body)  # the demo app: this job may go nowhere
        assert got == {"out": 403}
        aws._close(browser["id"])
