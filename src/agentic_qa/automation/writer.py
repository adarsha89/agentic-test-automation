"""Sandboxed writer: generated specs go to sandbox/generated_tests/<run_id>/ and nowhere else.

File names come from code (GeneratedScript.path from the scenario id, GeneratedPage.path
from the page name), never from the model. Each run gets its own folder, so a rejected run
never overwrites an approved one.

    <run>/pages.json            page models (data): the source of truth for Step 9
    <run>/pages/<name>.page.ts  page objects, rendered by agentic_qa.automation.pages
    <run>/fixtures.ts           Step 1 fixtures + one fixture per page object
    <run>/tsconfig.json         type-checks this run only
    <run>/sc-N.spec.ts          the specs (model-written, gated)

A run whose specs never pass is discarded; what the model was sent and answered is kept for
diagnosis in _failed/<run_id>/ (data only: .md and .json, never run or linted).
"""

import json
import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_qa.automation.pages import pages_json, render_fixtures
from agentic_qa.engine.config import PROJECT_ROOT, EngineConfig
from agentic_qa.state import GeneratedPage, GeneratedScript

E2E_FIXTURES = PROJECT_ROOT / "e2e" / "fixtures"  # demoPassword + sameOriginOnly (Step 1)
_RUN_ID = re.compile(r"[a-z0-9-]{1,64}")


class SandboxError(ValueError):
    """A path would leave the sandbox."""


def run_dir(settings: EngineConfig, run_id: str) -> Path:
    if not _RUN_ID.fullmatch(run_id):  # the run id becomes a folder name
        raise SandboxError(f"unsafe run id: {run_id!r}")
    root = settings.sandbox_dir.resolve()
    folder = (root / run_id).resolve()
    if folder.parent != root:
        raise SandboxError(f"{folder} is outside {root}")
    return folder


def _support_files(folder: Path, pages: Sequence[GeneratedPage]) -> dict[str, str]:
    """Written by code next to the specs: the only module a spec may import, the page
    models, and a tsconfig that type-checks THIS run only (an old run's files can't fail a
    new run's gate)."""
    fixtures = Path(os.path.relpath(E2E_FIXTURES, folder)).as_posix()
    root_tsconfig = Path(os.path.relpath(PROJECT_ROOT / "tsconfig.json", folder)).as_posix()
    tsconfig = {"extends": root_tsconfig, "include": ["./*.ts", "./pages/*.ts"]}
    models = [p.model for p in pages]
    return {
        "fixtures.ts": render_fixtures(models, fixtures),
        "tsconfig.json": json.dumps(tsconfig, indent=2) + "\n",
        "pages.json": pages_json(models),
    }


def _inside(folder: Path, relative: str) -> Path:
    target = (folder / relative).resolve()
    if not target.is_relative_to(folder) or target == folder:
        raise SandboxError(f"{relative} escapes {folder}")
    return target


def write_scripts(
    folder: Path, scripts: Sequence[GeneratedScript], pages: Sequence[GeneratedPage] = ()
) -> list[Path]:
    """Replace the run folder's specs and page objects. Returns the written spec paths."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.spec.ts"):  # a retry replaces the previous attempt
        old.unlink()
    shutil.rmtree(folder / "pages", ignore_errors=True)
    for name, text in _support_files(folder, pages).items():
        (folder / name).write_text(text, encoding="utf-8")
    for page in pages:
        target = _inside(folder, page.path)
        if target.parent != folder / "pages":  # belt and braces: the path pattern says so
            raise SandboxError(f"{page.path} escapes {folder / 'pages'}")
        target.parent.mkdir(exist_ok=True)
        target.write_text(page.code, encoding="utf-8")
    written: list[Path] = []
    for script in scripts:
        target = (folder / script.path).resolve()
        if target.parent != folder:  # belt and braces: GeneratedScript.path is a bare name
            raise SandboxError(f"{script.path} escapes {folder}")
        target.write_text(script.code, encoding="utf-8")
        written.append(target)
    return written


MAX_SNAPSHOTS = 12  # = analysis.facts.MAX_OLD_PAGES


def write_snapshots(folder: Path, snapshots: Sequence[str]) -> None:
    """<run>/snapshots/NN.md: the pages the specs were written from (D45). Step 8 uses them to
    tell ui_drift (the locator matched then) from locator_issue (it never did); Step 9 uses
    them as the old page. Replaced on every call; never linted or run (.md)."""
    target = folder / "snapshots"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for i, text in enumerate(snapshots[-MAX_SNAPSHOTS:], start=1):
        (target / f"{i:02d}.md").write_text(text, encoding="utf-8")


def discard(folder: Path) -> None:
    """Remove a run folder whose specs never passed the gate: unsafe code stays off disk."""
    shutil.rmtree(folder, ignore_errors=True)


def failed_dir(settings: EngineConfig, run_id: str) -> Path:
    """<sandbox>/_failed/<run_id>: kept for diagnosis after a run's specs never passed."""
    run_dir(settings, run_id)  # same run id rules
    return settings.sandbox_dir.resolve() / "_failed" / run_id


def keep_failed(
    settings: EngineConfig, run_id: str, prompt: str, attempts: Sequence[dict[str, Any]]
) -> Path:
    """Write what the write step was sent (write_prompt.md) and each answer with its error
    (attempt-N.json). The password never appears: the model only ever sees the placeholder."""
    folder = failed_dir(settings, run_id)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / "write_prompt.md").write_text(prompt, encoding="utf-8")
    for i, attempt in enumerate(attempts, start=1):
        (folder / f"attempt-{i}.json").write_text(
            json.dumps(attempt, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
    return folder
