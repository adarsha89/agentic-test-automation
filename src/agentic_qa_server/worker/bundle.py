"""The approved tests as a ZIP that runs outside this app: for customers without a repository.

Built from the approved state, as a commit is, so an approved repair is in it. Never a user name
or a password: `.env.example` has only the names of the variables."""

import io
import json
import zipfile
from collections.abc import Mapping

from agentic_qa.automation.pages import render_fixtures
from agentic_qa.engine.config import PROJECT_ROOT
from agentic_qa.integrations.git import marked_scripts
from agentic_qa.state import WorkflowState

NEEDED = ("@playwright/test", "@types/node", "typescript")

CONFIG = """import { defineConfig, devices } from '@playwright/test';

try {
  process.loadEnvFile(); // .env next to this file
} catch {
  // no .env: the variables come from your shell or CI
}
if (!process.env.E2E_BASE_URL) throw new Error('Set E2E_BASE_URL: see README.md');

export default defineConfig({
  testDir: './tests',
  workers: 1, // the tests may share test users
  reporter: [['list'], ['html', { open: 'never' }]], // npx playwright show-report
  use: {
    ...devices['Desktop Chrome'],
    baseURL: process.env.E2E_BASE_URL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
});
"""

TSCONFIG = {
    "compilerOptions": {
        "target": "ES2023",
        "module": "preserve",
        "moduleResolution": "bundler",
        "strict": True,
        "noEmit": True,
        "skipLibCheck": True,
        "types": ["node"],
    },
    "include": ["**/*.ts"],
}

ENV = """# Copy this file to .env and fill it in. Never commit .env.
# The address of your test application:
E2E_BASE_URL=
# The password of the demo shop's users, if the tests use demoPassword:
E2E_DEMO_PASSWORD=
# Your test users by name, if the tests use credentials. One line of JSON, in single quotes:
# E2E_CREDENTIALS='{"admin": {"username": "", "password": ""}}'
# Other origins your application needs (a login domain, a CDN), separated by commas:
# E2E_ALLOWED_ORIGINS=
"""

README = """# Playwright tests

You need Node.js 22 or later.

1. `npm install`
2. `npx playwright install chromium`
3. Copy `.env.example` to `.env` and fill it in.
4. `npx playwright test`
5. `npx playwright show-report` opens the report of your run, with a screenshot of each failure.

`tests/` has the tests and their page objects. `e2e/fixtures.ts` has the shared fixtures: it gives
the tests their users and blocks requests to any address you did not allow.
"""


REPORT_README = """
## The report of our run

Open `execution-report/index.html` in a browser: how these tests ran before you downloaded them,
with a screenshot of each failed test. Passwords and other secrets show as [hidden]. The traces are
on the run's page, not here.
"""


def zip_of_tests(state: WorkflowState, report: Mapping[str, bytes] | None = None) -> bytes:
    """report: the last run's HTML report, cleaned (html_report.shareable_report)."""
    versions = json.loads((PROJECT_ROOT / "package.json").read_text("utf-8"))["devDependencies"]
    package = {
        "name": "generated-playwright-tests",
        "private": True,
        "scripts": {"test": "playwright test", "typecheck": "tsc --noEmit"},
        "devDependencies": {name: versions[name] for name in NEEDED},
    }
    files = {
        "README.md": README + (REPORT_README if report else ""),
        ".env.example": ENV,
        ".gitignore": "node_modules/\n.env\ntest-results/\nplaywright-report/\n",
        "package.json": json.dumps(package, indent=2) + "\n",
        "tsconfig.json": json.dumps(TSCONFIG, indent=2) + "\n",
        "playwright.config.ts": CONFIG,
        "e2e/fixtures.ts": (PROJECT_ROOT / "e2e" / "fixtures.ts").read_text("utf-8"),
        "tests/fixtures.ts": render_fixtures([p.model for p in state.pages], "../e2e/fixtures"),
    }
    files |= {f"tests/{path}": code for path, code in marked_scripts(state)}
    files |= {f"tests/{p.path}": p.code for p in state.pages}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, text in files.items():
            bundle.writestr(name, text)
        for name, content in (report or {}).items():
            bundle.writestr(f"execution-report/{name}", content)
    return out.getvalue()
