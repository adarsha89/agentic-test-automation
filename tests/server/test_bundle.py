"""The ZIP of a run's tests: complete, runnable elsewhere, and without secrets."""

import io
import json
import uuid
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest

from agentic_qa.config import Settings
from agentic_qa.state import ApprovalDecision
from agentic_qa_server.db.models import Run
from agentic_qa_server.schemas import NewRun
from agentic_qa_server.settings import ServerSettings
from agentic_qa_server.worker.bundle import zip_of_tests
from agentic_qa_server.worker.runs import RunWorker
from tests.data.generated_specs import PAGES
from tests.integrations.data import GREEN, state


def unzip(data: bytes) -> dict[str, str]:
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        return {n: bundle.read(n).decode() for n in bundle.namelist()}


def test_the_zip_has_everything_the_tests_import() -> None:
    run = state(pages=PAGES)
    files = unzip(zip_of_tests(run))
    assert set(files) == {
        "README.md", ".env.example", ".gitignore", "package.json", "tsconfig.json",
        "playwright.config.ts", "e2e/fixtures.ts", "tests/fixtures.ts",
        *(f"tests/{s.path}" for s in run.scripts),
        *(f"tests/{p.path}" for p in run.pages),
    }  # fmt: skip
    assert "from '../e2e/fixtures'" in files["tests/fixtures.ts"]
    assert files[f"tests/{run.scripts[0].path}"] == run.scripts[0].code
    assert "@playwright/test" in json.loads(files["package.json"])["devDependencies"]


def test_the_report_of_the_run_is_in_its_own_folder() -> None:
    files = unzip(zip_of_tests(state(), {"index.html": b"<html>", "data/a.png": b"png"}))
    assert files["execution-report/index.html"] == "<html>"
    assert files["execution-report/data/a.png"] == "png"
    assert "execution-report/index.html" in files["README.md"]
    assert "execution-report" not in unzip(zip_of_tests(state()))["README.md"]


def test_env_example_has_names_only() -> None:
    lines = unzip(zip_of_tests(state()))[".env.example"].splitlines()
    assert [x for x in lines if not x.startswith("#")] == ["E2E_BASE_URL=", "E2E_DEMO_PASSWORD="]


class Kept:
    """The two ends of `_finish`: what is stored, and what the run page gets."""

    outcome: dict[str, Any]

    async def release(self, *_: Any, **values: Any) -> bool:
        self.outcome = values["outcome"]
        return False

    async def publish(self, folder: Path, files: list[tuple[str, str]]) -> list[dict[str, str]]:
        return [{"label": label, "path": p} for label, p in files if (folder / p).is_file()]

    async def save(self) -> None: ...


REJECTED = ApprovalDecision(approved=False, reviewer="qa")


@pytest.mark.parametrize(
    ("values", "request_", "offered"),
    [
        ({}, {"mode": "create", "story": "s"}, True),
        ({}, {"mode": "create", "story": "s", "use_repository": True}, True),
        ({}, {"mode": "create", "story": "s", "dry_run": True}, False),
        ({"script_approval": REJECTED}, {"mode": "create", "story": "s"}, False),
        ({"scripts": ()}, {"mode": "repo_tests"}, False),
    ],
)
async def test_only_finished_real_tests_are_offered(
    values: dict[str, Any],
    request_: dict[str, Any],
    offered: bool,
    sandbox_settings: Settings,
    settings: ServerSettings,
) -> None:
    kept = Kept()
    worker = RunWorker(settings, cast(Any, kept), cast(Any, None), cast(Any, None))
    run = Run(id=uuid.UUID(int=0), org_id=uuid.uuid4())
    await worker._finish(
        run, NewRun(**request_), sandbox_settings, cast(Any, kept), state(execution=GREEN, **values)
    )
    labels = [f["label"] for f in kept.outcome["files"]]
    assert labels == (
        ["Run report", "Report", "Tests (ZIP)"] if offered else ["Run report", "Report"]
    )
